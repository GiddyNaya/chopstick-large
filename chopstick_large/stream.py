"""A live, full-duplex conversation with Chopstick v1 Large.

The interface, the events and the turn-taking are those of `chopstick.stream.Stream`.
What differs is who listens: the audio of each turn goes to the audio language model as it
was spoken, and the recognizer's text is used only to tell when the turn is over (and is
what the "user" and "partial" events carry). The reply is written as text and spoken by
Phonon, as in Chopstick v1.
"""

from __future__ import annotations

import collections
import threading
from typing import Callable

import numpy as np
from chopstick.stream import Event, Stream

from .llm import RATE, AudioReasoner, audio_part, pcm16_wav

PRE_ROLL = 0.6  # seconds kept from before the recognizer noticed speech
MAX_TURN = 60.0  # seconds of one turn the model is given; the oldest audio goes first

__all__ = ["Event", "LargeStream"]


class _TurnReasoner:
    """The reasoner as one stream sees it: the turn it is asked about comes with its audio."""

    def __init__(self, reasoner: AudioReasoner, stream: "LargeStream") -> None:
        self._reasoner, self._stream = reasoner, stream

    def messages(self, history: list[dict], user_text: str) -> list[dict]:
        return self._reasoner.messages(history, user_text, self._stream._turn_audio)

    def __getattr__(self, name: str):
        return getattr(self._reasoner, name)


class _View:
    """The model as one stream sees it."""

    def __init__(self, model, stream: "LargeStream") -> None:
        self._model = model
        self.llm = _TurnReasoner(model.llm, stream)

    def __getattr__(self, name: str):
        return getattr(self._model, name)


class LargeStream(Stream):
    def __init__(
        self,
        model,
        on_event: Callable[[Event], None] | None = None,
        realtime: bool = True,
        voice: str | None = None,
    ) -> None:
        self._recent: collections.deque[bytes] = collections.deque()  # audio before speech
        self._recent_samples = 0
        self._heard: collections.deque[bytes] = collections.deque()  # the turn in progress
        self._heard_samples = 0
        self._hearing = False  # the user is talking: their audio is kept for the model
        self._gate = threading.Lock()
        self._typed = 0  # typed messages on their way through the turn loop
        self._turn_audio: bytes | None = None  # the turn being answered, as a WAV file
        self._carried: list[bytes] = []  # audio of a turn whose reply nobody heard
        super().__init__(_View(model, self), on_event=on_event, realtime=realtime, voice=voice)

    # ---------------------------------------------------------------- input

    def send(self, pcm: np.ndarray, sample_rate: int = RATE) -> None:
        if len(pcm):
            if sample_rate != RATE:
                at = np.arange(0, len(pcm), sample_rate / RATE)
                heard = np.interp(at, np.arange(len(pcm)), pcm)
            else:
                heard = pcm
            pcm16 = (np.clip(heard, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
            with self._gate:
                if self._hearing:
                    self._keep(pcm16)
                else:
                    self._recent.append(pcm16)
                    self._recent_samples += len(pcm16) // 2
                    while self._recent_samples > PRE_ROLL * RATE and len(self._recent) > 1:
                        self._recent_samples -= len(self._recent.popleft()) // 2
        super().send(pcm, sample_rate)

    def _keep(self, pcm16: bytes) -> None:
        self._heard.append(pcm16)
        self._heard_samples += len(pcm16) // 2
        while self._heard_samples > MAX_TURN * RATE and len(self._heard) > 1:
            self._heard_samples -= len(self._heard.popleft()) // 2

    def _asr_event(self, kind: str, text: str) -> None:
        if kind == "started":
            with self._gate:
                if not self._hearing:
                    # The recognizer notices speech a little late: what led up to it goes first.
                    self._hearing = True
                    while self._recent:
                        self._keep(self._recent.popleft())
                    self._recent_samples = 0
        super()._asr_event(kind, text)

    def send_text(self, text: str) -> None:
        self._typed += 1
        super().send_text(text)

    def reset(self) -> None:
        with self._gate:
            self._heard.clear()
            self._heard_samples, self._hearing, self._carried = 0, False, []
        super().reset()

    # -------------------------------------------------------------- replies

    def _take_audio(self) -> bytes:
        with self._gate:
            pcm16 = b"".join(self._heard)
            self._heard.clear()
            self._heard_samples, self._hearing = 0, False
        return pcm16

    def _begin_response(self, text: str, spoke_until: float, say: str = "") -> None:
        self._stop_response()  # a reply still being given ends here, as in the base class
        if say:
            self._turn_audio = None
        elif self._typed > 0:
            self._typed -= 1
            self._take_audio()  # typed over whatever was being said
            self._carried, self._turn_audio = [], None
        else:
            pcm16 = self._take_audio()
            parts = [*self._carried, pcm16] if pcm16 else list(self._carried)
            self._carried = parts
            self._turn_audio = pcm16_wav(b"".join(parts)) if parts else None
        super()._begin_response(text, spoke_until, say)

    def _respond(self, user_text, spoke_until, committed, cancel, say="") -> None:
        audio, before = self._turn_audio, len(self.history)
        super()._respond(user_text, spoke_until, committed, cancel, say)
        if say:
            return
        if self._carry:
            return  # cut off before it was heard: the audio waits in _carried for the next turn
        self._carried = []
        # The conversation remembers the turn as it was spoken, not as it was transcribed.
        if audio and len(self.history) >= before + 2 and self.history[-2]["role"] == "user":
            self.history[-2] = {"role": "user", "content": [audio_part(audio)]}
