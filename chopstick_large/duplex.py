"""The engine of a live, full-duplex conversation: turn-taking, interruption and pacing.

`chopstick_large.stream.LargeStream` builds on it; this part is the same as in Chopstick v1.

Push audio in with `send()` whenever it arrives; the model decides when the
speaker's turn is over, and the reply comes back as events while it is still
being generated. Talking over a reply cancels it. A model can hold any number
of streams at once, each its own conversation.

    with model.stream() as stream:
        stream.send(pcm, 16000)          # from your capture thread
        for event in stream:             # from your playback thread
            if event.kind == "audio":
                play(event.audio)        # mono float32 at model.output_sample_rate
            elif event.kind == "interrupted":
                drop_queued_audio()

Nothing here touches an audio device.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import numpy as np

from .config import INPUT_SAMPLE_RATE
from .tts import SpeechChunker
from .turn import AdaptiveTurnDetector, QuietTracker


@dataclass
class Event:
    """What the model reports. `kind` is one of:

    audio         `.audio`: a chunk of the spoken reply
    speech_start  the user started talking
    partial       `.text`: in-progress transcript, will change
    user          `.text`: final text of the user's turn
    text          `.text`: a piece of the reply's text, as it is written
    interrupted   the reply was cut off: stop playback, drop queued audio
    done          `.text`: the reply as heard; `.data`: interrupted, timings_ms
    """

    kind: str
    audio: np.ndarray | None = None
    text: str = ""
    data: dict[str, Any] = field(default_factory=dict)


class Stream:
    def __init__(
        self,
        model,
        on_event: Callable[[Event], None] | None = None,
        realtime: bool = True,
        voice: str | None = None,
    ) -> None:
        self._model = model
        self._voice = model.tts.check_voice(voice)
        self._cfg = model.config
        # Without a callback, events queue up for receive() / iteration.
        self._out: queue.Queue[Event | None] = queue.Queue()
        self._emit: Callable[[Event], None] = on_event or self._out.put
        # realtime=True assumes audio is played as it arrives. False delivers the
        # reply as fast as it is synthesized (for rendering to a file).
        self._realtime = realtime
        self.history: list[dict] = []

        self._turns = AdaptiveTurnDetector(self._cfg.turn)
        self._quiet = QuietTracker()
        self._events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._carry = ""  # what the user said before a reply nobody heard
        self._reply_audio_at: float | None = None  # when the reply in progress became audible
        self._echo_floor = 0.0
        self._loud_for = 0.0
        self._response: threading.Thread | None = None
        self._cancel = threading.Event()
        self._responding = False
        self._closed = False

        self._asr = model.asr.open(self._asr_event)
        self._brain = threading.Thread(target=self._run, name="chopstick-turns", daemon=True)
        self._brain.start()

    # ------------------------------------------------------------------ input

    def send(self, pcm: np.ndarray, sample_rate: int = INPUT_SAMPLE_RATE) -> None:
        """Push mono float32 audio from the user. Call from one thread."""
        self._quiet.push(pcm, sample_rate)
        if self._cfg.turn.barge_in_level > 0 and len(pcm):
            self._listen_for_sound(pcm, sample_rate)
        self._asr.feed(pcm, sample_rate)

    def _listen_for_sound(self, pcm: np.ndarray, sample_rate: int) -> None:
        """Sound-triggered barge-in (turn.barge_in_level). Runs on the capture thread."""
        started = self._reply_audio_at
        if started is None:
            self._echo_floor, self._loud_for = 0.0, 0.0
            return
        rms = float(np.sqrt(np.mean(np.square(pcm, dtype=np.float64))))
        if time.perf_counter() - started < 0.3:
            # Nobody interrupts this soon: what is heard now is echo the canceller let through.
            self._echo_floor = max(self._echo_floor, rms)
            return
        seconds = len(pcm) / sample_rate
        if rms > max(self._cfg.turn.barge_in_level, self._echo_floor * 4.0):
            self._loud_for += seconds
            if self._loud_for >= 0.07:  # a short word such as "stop" is enough
                self._reply_audio_at = None
                self._events.put(("interrupt", None))
        else:
            # Speech dips between syllables, and a browser sends blocks of a few
            # milliseconds: a quiet block takes a little off the count, it does not reset it.
            self._loud_for = max(0.0, self._loud_for - seconds * 0.5)

    def send_text(self, text: str) -> None:
        """Skip speech recognition and treat `text` as a finished user turn."""
        self._events.put(("text", text))

    def say(self, text: str) -> None:
        """Speak `text` as the model's own turn, without anything from the user
        first: a greeting when a conversation starts, for example. It goes into
        the history as something the model said and can be talked over."""
        self._events.put(("say", text))

    def interrupt(self) -> None:
        """Stop the current reply."""
        self._events.put(("interrupt", None))

    def reset(self) -> None:
        """Stop talking and forget the conversation."""
        self._events.put(("reset", None))

    @property
    def voice(self) -> str | None:
        """The voice replies are spoken in. Setting it takes effect from the next sentence."""
        return self._voice

    @voice.setter
    def voice(self, name: str | None) -> None:
        self._voice = self._model.tts.check_voice(name)

    @property
    def is_responding(self) -> bool:
        """True from the end of the user's turn until the reply has been heard."""
        return self._responding

    # ----------------------------------------------------------------- output

    def receive(self, timeout: float | None = None) -> Event | None:
        """Next event, or None on timeout or once the stream is closed."""
        try:
            return self._out.get(timeout=timeout)
        except queue.Empty:
            return None

    def __iter__(self) -> Iterator[Event]:
        while (event := self._out.get()) is not None:
            yield event

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._asr.close()
        self._events.put(("stop", None))
        self._brain.join()
        self._out.put(None)

    def __enter__(self) -> "Stream":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------ turn-taking loop

    def _asr_event(self, kind: str, text: str) -> None:
        now = time.perf_counter()
        # (text, when the event fired, when the user actually stopped talking)
        self._events.put((kind, (text.strip(), now, now - self._quiet.quiet_for)))

    def _run(self) -> None:
        pending: list[str] = []  # finished segments of the turn in progress
        spoke_until = 0.0
        deadline: float | None = None
        extended = 0.0

        while True:
            timeout = None if deadline is None else max(0.0, deadline - time.perf_counter())
            try:
                kind, payload = self._events.get(timeout=timeout)
            except queue.Empty:
                if self._quiet.quiet_for < 0.1 and extended < 0.6:
                    # The input is loud again, before the VAD has caught up.
                    deadline, extended = time.perf_counter() + 0.15, extended + 0.15
                    continue
                text, pending, deadline = " ".join(pending), [], None
                self._begin_response(text, spoke_until)
                continue

            if kind == "stop":
                self._stop_response()
                return
            if kind == "interrupt":
                self._stop_response()
            elif kind == "reset":
                self._stop_response()
                self.history.clear()
                self._carry, pending, deadline = "", [], None
            elif kind == "text":
                pending, deadline = [], None
                self._begin_response(payload, time.perf_counter())
            elif kind == "say":
                if not self._responding and not pending:  # never over a turn in progress
                    self._begin_response("", time.perf_counter(), say=payload.strip())
            elif kind == "started":
                deadline = None  # the user is talking again: keep the turn open
                self._emit(Event("speech_start"))
            elif kind == "partial":
                text = payload[0]
                self._emit(Event("partial", text=" ".join([*pending, text])))
                if self._responding and len(text) >= self._cfg.turn.barge_in_min_chars:
                    self._stop_response()  # barge-in
            elif kind == "completed":
                text, closed_at, spoke = payload
                if len(text.split()) >= self._cfg.turn.min_words:
                    pending.append(text)
                    spoke_until = spoke
                if pending:
                    hold = self._turns.hold_for(" ".join(pending))
                    deadline, extended = max(closed_at, spoke_until + hold), 0.0

    # --------------------------------------------------------------- replies

    def _stop_response(self) -> None:
        thread, self._response = self._response, None
        if thread is not None and thread.is_alive():
            self._cancel.set()
            thread.join()

    def _begin_response(self, text: str, spoke_until: float, say: str = "") -> None:
        self._stop_response()
        if say:
            text = ""  # the model's own line: there is no user turn
        else:
            if self._carry:
                text, self._carry = f"{self._carry} {text}", ""
            text = text.strip()
            if not text:
                return
            self._emit(Event("user", text=text))
        self._cancel = threading.Event()
        self._responding = True
        self._response = threading.Thread(
            target=self._respond,
            args=(text, spoke_until, time.perf_counter(), self._cancel, say),
            name="chopstick-reply",
            daemon=True,
        )
        self._response.start()

    def _respond(
        self,
        user_text: str,
        spoke_until: float,
        committed: float,
        cancel: threading.Event,
        say: str = "",
    ) -> None:
        llm, tts = self._model.llm, self._model.tts
        cfg, rate = self._cfg.tts, self._model.output_sample_rate
        marks: dict[str, float] = {}
        starts: list[tuple[int, str]] = []  # (first sample, text) of each chunk
        samples = 0
        chunks: queue.Queue[str | None] = queue.Queue()

        # When the speaker will have played everything delivered so far. Audio
        # that arrives after the speaker has run dry starts playing when it
        # arrives, not where the previous audio would have continued: on a slow
        # device there are gaps between sentences, and without this the reply
        # would count as heard while it is still being played.
        play_end = 0.0

        def ahead() -> float:
            """Seconds of delivered audio that have not been played yet."""
            return play_end - time.perf_counter()

        def speak() -> None:
            nonlocal samples, play_end
            while (chunk := chunks.get()) is not None:
                if cancel.is_set():
                    continue  # drain the queue
                starts.append((samples, chunk))
                for pcm in tts.stream(chunk, cancel, self._voice):
                    now = time.perf_counter()
                    if "first_audio" not in marks and self._realtime:
                        self._reply_audio_at = now
                    marks.setdefault("first_audio", now)
                    samples += len(pcm)
                    play_end = max(now, play_end) + len(pcm) / rate
                    self._emit(Event("audio", audio=pcm))
                    while self._realtime and not cancel.is_set() and ahead() > cfg.lookahead:
                        time.sleep(0.02)
            while self._realtime and samples and not cancel.is_set() and ahead() > 0:
                time.sleep(0.02)  # the reply is over when it has been heard

        voice = threading.Thread(target=speak, name="chopstick-tts", daemon=True)
        voice.start()

        chunker = SpeechChunker(cfg.first_chunk_min_chars, cfg.chunk_max_chars)
        reply = ""
        try:
            # A line to say as given skips the language model.
            source = [say] if say else llm.stream(llm.messages(self.history, user_text), cancel)
            for delta in source:
                marks.setdefault("first_token", time.perf_counter())
                reply += delta
                self._emit(Event("text", text=delta))
                for chunk in chunker.push(delta):
                    chunks.put(chunk)
            if not cancel.is_set():
                for chunk in chunker.flush():
                    chunks.put(chunk)
        finally:
            chunks.put(None)
            voice.join()

        interrupted = cancel.is_set()
        if interrupted:
            self._emit(Event("interrupted"))
            # Remember only what the user actually heard.
            # Seconds of the reply that have come out of the speaker.
            heard = samples / rate - max(0.0, ahead()) if "first_audio" in marks else float("-inf")
            if heard < self._cfg.turn.min_heard:
                reply = ""
            else:
                reply = " ".join(text for start, text in starts if start < heard * rate)
        reply = reply.strip()
        if reply:
            if user_text:
                self.history.append({"role": "user", "content": user_text})
            self.history.append({"role": "assistant", "content": reply})
        elif user_text:
            # Cut off before it was heard: the user was still mid-thought, so
            # what they said belongs to their next turn.
            self._carry = user_text

        def ms(key: str) -> int | None:
            return round((marks[key] - spoke_until) * 1000) if key in marks else None

        self._reply_audio_at = None
        self._responding = False
        self._emit(
            Event(
                "done",
                text=reply,
                data={
                    "interrupted": interrupted,
                    # How much of the language model's context window the conversation
                    # fills. Absent for a line spoken as given, which uses none.
                    **({} if say else {"context": {"tokens": llm.context_tokens, "limit": llm.cfg.n_ctx}}),
                    # Milliseconds after the user stopped talking.
                    "timings_ms": {
                        "turn_end": round((committed - spoke_until) * 1000),
                        "first_token": ms("first_token"),
                        "first_audio": ms("first_audio"),
                    },
                },
            )
        )
