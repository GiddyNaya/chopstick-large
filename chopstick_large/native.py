"""A live conversation in LFM3-Audio's own voice, for when Phonon is not wanted.

Chopstick v1 Large speaks with Phonon, which is English only. LFM3-Audio can also answer in
speech itself, writing text and sound together, and does so in every language it speaks.
This stream uses that: `model.stream(voice="lfm3")`. It talks to the server's realtime
socket and keeps one of its conversation slots for as long as it is open.

Chopstick still decides when the user's turn is over, with its recognizer and turn rules,
and shows what it heard; the model gets the same microphone audio and does its own
listening. The interface is that of `chopstick.stream.Stream`.
"""

from __future__ import annotations

import base64
import collections
import json
import queue
import threading
import time
from typing import Callable

import numpy as np

from chopstick.stream import Event, Stream

RATE_IN = 16_000  # what the audio model listens at
PRE_ROLL = 0.6  # seconds kept from before the recognizer noticed speech
VOICE = "lfm3"  # in conversation the model has one voice of its own
# The system prompt the model was trained to hold a spoken conversation under.
SPEAK = "Respond with interleaved text and audio."
MAX_REPLY_CHARS = 1500


class NativeStream(Stream):
    def __init__(
        self,
        model,
        on_event: Callable[[Event], None] | None = None,
        realtime: bool = True,
        voice: str | None = None,
    ) -> None:
        self._url = model.server.url.replace("http", "ws", 1) + "/v1/realtime"
        # The model holds a spoken conversation under exactly this prompt and no other.
        self._instructions = SPEAK
        self._renew = False  # the conversation was reset: start a new one on the server
        self._ws = None
        self._link = threading.Lock()  # one writer on the socket at a time
        self._inbox: queue.Queue[dict] = queue.Queue()
        self._recent: collections.deque[bytes] = collections.deque()  # audio before speech
        self._recent_samples = 0
        self._forward = False  # the user is talking: their audio goes to the model
        self._busy = False  # the model is replying: audio waits in _held
        self._held: list[bytes] = []
        self._sent = 0  # samples of the turn in progress given to the model
        self._typed = 0  # typed messages on their way through the turn loop
        self.output_sample_rate = 24_000
        self._connect()
        super().__init__(model, on_event=on_event, realtime=realtime, voice=None)

    # ----------------------------------------------------------- the model

    def _connect(self) -> None:
        from websockets.sync.client import connect

        # No keepalive pings: the server does not answer them while it is writing a reply.
        ws = connect(self._url, max_size=None, open_timeout=10, ping_interval=None)
        created = json.loads(ws.recv(timeout=10))
        rate = created.get("session", {}).get("audio", {}).get("output", {}).get("format", {}).get("rate")
        if rate:
            self.output_sample_rate = int(rate)
        session = {
            "instructions": self._instructions,
            "output_modalities": ["text", "audio"],
            "audio": {"input": {"format": {"rate": RATE_IN}}},
        }
        ws.send(json.dumps({"type": "session.update", "session": session}))
        self._ws = ws
        self._inbox = inbox = queue.Queue()

        def read() -> None:
            try:
                for message in ws:
                    inbox.put(json.loads(message))
            except Exception:
                pass
            inbox.put({"type": "closed"})

        threading.Thread(target=read, name="chopstick-audio-model", daemon=True).start()

    def _tell(self, **event) -> None:
        with self._link:
            if self._ws is not None:
                self._ws.send(json.dumps(event))

    def _give(self, pcm16: bytes) -> None:
        """Audio of the user's turn: to the model, or kept while it is replying."""
        if self._busy:
            self._held.append(pcm16)
            return
        self._sent += len(pcm16) // 2
        self._tell(type="input_audio_buffer.append", audio=base64.b64encode(pcm16).decode())

    # ---------------------------------------------------------------- input

    def send(self, pcm: np.ndarray, sample_rate: int = RATE_IN) -> None:
        if sample_rate != RATE_IN and len(pcm):
            at = np.arange(0, len(pcm), sample_rate / RATE_IN)
            heard = np.interp(at, np.arange(len(pcm)), pcm)
        else:
            heard = pcm
        pcm16 = (np.clip(heard, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        if self._forward:
            self._give(pcm16)
        else:
            self._recent.append(pcm16)
            self._recent_samples += len(pcm16) // 2
            while self._recent_samples > PRE_ROLL * RATE_IN and len(self._recent) > 1:
                self._recent_samples -= len(self._recent.popleft()) // 2
        super().send(pcm, sample_rate)

    def _asr_event(self, kind: str, text: str) -> None:
        if kind == "started" and not self._forward:
            # The recognizer notices speech a little late: what led up to it goes first.
            self._forward = True
            while self._recent:
                self._give(self._recent.popleft())
            self._recent_samples = 0
        super()._asr_event(kind, text)

    def send_text(self, text: str) -> None:
        self._typed += 1
        super().send_text(text)

    @property
    def voice(self) -> str | None:
        return VOICE

    @voice.setter
    def voice(self, name: str | None) -> None:
        pass  # there is only the one

    def reset(self) -> None:
        self._renew = True
        super().reset()

    def _reconnect(self) -> None:
        with self._link:
            ws, self._ws = self._ws, None
        if ws is not None:
            ws.close()
        self._held, self._sent = [], 0
        self._connect()

    def close(self) -> None:
        super().close()
        with self._link:
            ws, self._ws = self._ws, None
        if ws is not None:
            ws.close()

    # -------------------------------------------------------------- replies

    def _respond(
        self,
        user_text: str,
        spoke_until: float,
        committed: float,
        cancel: threading.Event,
        say: str = "",
    ) -> None:
        rate, cfg = self.output_sample_rate, self._cfg.tts
        marks: dict[str, float] = {}
        inbox = self._inbox
        typed = not say and self._typed > 0
        if typed:
            self._typed -= 1
        if self._renew:
            self._renew = False
            self._reconnect()
            inbox = self._inbox
        heard_audio, self._sent = self._sent, 0
        self._forward, self._busy = False, True

        try:
            if say:
                # The model speaks only in answer to something, and asked to repeat a line it
                # loops; a hello gets a greeting in its own words.
                line = "Hello!"
            elif typed or heard_audio == 0:
                line = user_text  # typed, or speech the model was not given
            else:
                line = ""
            if line:
                self._tell(
                    type="conversation.item.create",
                    item={"type": "message", "role": "user", "content": [{"type": "input_text", "text": line}]},
                )
            self._tell(type="response.create")
        except Exception as error:
            inbox.put({"type": "error", "error": {"message": str(error)}})

        reply = ""
        waiting: collections.deque[np.ndarray] = collections.deque()  # written, not yet handed over
        samples = 0
        play_end = 0.0
        finished = False
        stop_sent_at: float | None = None
        usage: dict = {}

        def ahead() -> float:
            return play_end - time.perf_counter()

        while True:
            if cancel.is_set() and stop_sent_at is None:
                stop_sent_at = time.perf_counter()
                waiting.clear()
                try:
                    self._tell(type="response.cancel")
                except Exception:
                    finished = True
            try:
                event = inbox.get(timeout=0.02)
            except queue.Empty:
                event = None
            kind = event["type"] if event else ""
            if kind == "response.output_text.delta" and stop_sent_at is None:
                marks.setdefault("first_token", time.perf_counter())
                reply += event["delta"]
                self._emit(Event("text", text=event["delta"]))
                if len(reply) > MAX_REPLY_CHARS:
                    cancel.set()  # it has run away
            elif kind == "response.output_audio.delta" and stop_sent_at is None:
                pcm = np.frombuffer(base64.b64decode(event["delta"]), dtype="<i2").astype(np.float32) / 32768.0
                waiting.append(pcm)
            elif kind == "response.done":
                usage = (event.get("response") or {}).get("usage") or {}
                finished = True
            elif kind in ("error", "closed"):
                if kind == "error":
                    print("audio model:", (event.get("error") or {}).get("message"), flush=True)
                finished = True

            # Hand over audio a little ahead of the speaker, so that an interruption
            # leaves little behind to throw away.
            while waiting and stop_sent_at is None and (not self._realtime or ahead() <= cfg.lookahead):
                pcm = waiting.popleft()
                now = time.perf_counter()
                if "first_audio" not in marks and self._realtime:
                    self._reply_audio_at = now
                marks.setdefault("first_audio", now)
                samples += len(pcm)
                play_end = max(now, play_end) + len(pcm) / rate
                self._emit(Event("audio", audio=pcm))

            if stop_sent_at is not None:
                if finished or time.perf_counter() - stop_sent_at > 3.0:
                    break
            elif finished and not waiting:
                if not self._realtime or not samples or ahead() <= 0:
                    break  # the reply is over when it has been heard

        interrupted = cancel.is_set()
        if interrupted:
            self._emit(Event("interrupted"))
            heard = samples / rate - max(0.0, ahead()) if "first_audio" in marks else float("-inf")
            if heard < self._cfg.turn.min_heard:
                reply = ""
        reply = reply.strip()
        if reply:
            if user_text:
                self.history.append({"role": "user", "content": user_text})
            self.history.append({"role": "assistant", "content": reply})

        # What the user said over the reply is theirs: it opens their next turn.
        self._busy = False
        held, self._held = self._held, []
        try:
            for pcm16 in held:
                self._give(pcm16)
        except Exception:
            pass

        def ms(key: str) -> int | None:
            return round((marks[key] - spoke_until) * 1000) if key in marks else None

        tokens = usage.get("total_tokens")
        self._reply_audio_at = None
        self._responding = False
        self._emit(
            Event(
                "done",
                text=reply,
                data={
                    "interrupted": interrupted,
                    **({"context": {"tokens": tokens, "limit": self._cfg.llm.n_ctx}} if tokens else {}),
                    "timings_ms": {
                        "turn_end": round((committed - spoke_until) * 1000),
                        "first_token": ms("first_token"),
                        "first_audio": ms("first_audio"),
                    },
                },
            )
        )

