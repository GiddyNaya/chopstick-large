"""Adaptive turn detection (ATD).

Moonshine's VAD closes a segment as soon as the speaker pauses. A pause is not
always the end of a turn ("I'd like to book a flight to ... um ..."), and
waiting a fixed second after every pause makes the assistant feel slow.

The detector looks at what was said and adapts how long to hold before the
reply starts: almost no wait after something that reads as finished, a long
one after something that is clearly mid-thought. If speech resumes during the
hold, the segments are joined into one turn.
"""

from __future__ import annotations

import re

import numpy as np

from .config import TurnConfig

# Words that almost never end a turn.
_DANGLING = frozenset(
    """
    a an the and but or nor so because although though while if unless until
    when where which who whom whose that than then as since whether
    to of in on at by for with from into onto about over under between through
    during without within is are was were am be been being do does did have
    has had will would can could should shall may might must
    my your his her its our their this these those some any every each
    i we you he she they it not very really just also plus like
    um uh er ah hmm mm erm well
    """.split()
)

# Short utterances that are complete on their own.
_CLOSED = frozenset(
    """
    yes yeah yep yup no nope nah ok okay sure thanks please stop cancel hello hi
    hey bye goodbye right correct exactly maybe definitely absolutely continue
    """.split()
)

_WORD = re.compile(r"[a-z0-9']+")


class AdaptiveTurnDetector:
    def __init__(self, cfg: TurnConfig | None = None) -> None:
        self.cfg = cfg or TurnConfig()

    def classify(self, text: str) -> str:
        """Return "complete", "incomplete" or "neutral" for the turn so far."""
        text = text.strip()
        words = _WORD.findall(text.lower())
        if not words:
            return "incomplete"
        last = words[-1]

        if text.endswith(("...", "…", ",", "-", "—", ":", ";")):
            return "incomplete"
        if last in _DANGLING and not text.endswith("?"):
            # "What is it?" ends on a dangling word but is a finished question.
            return "incomplete"
        if text.endswith(("?", "!")):
            return "complete"
        if len(words) <= 2 and all(w in _CLOSED for w in words):
            return "complete"
        if text.endswith(".") and len(words) >= 3:
            return "complete"
        return "neutral"

    def is_clearly_finished(self, text: str) -> bool:
        """A question or a one-word answer: safe to reply to without waiting."""
        text = text.strip()
        words = _WORD.findall(text.lower())
        if self.classify(text) != "complete":
            return False
        return text.endswith(("?", "!")) or all(w in _CLOSED for w in words)

    def hold_for(self, text: str) -> float:
        """Seconds of silence after which the turn so far counts as over."""
        if self.is_clearly_finished(text):
            return self.cfg.hold_question
        return {
            "complete": self.cfg.hold_complete,
            "neutral": self.cfg.hold_neutral,
            "incomplete": self.cfg.hold_incomplete,
        }[self.classify(text)]


class QuietTracker:
    """How long the microphone has been quiet, from signal energy alone.

    Much faster than a neural VAD (no smoothing window) and much less reliable,
    so it only measures the silence, and Moonshine's VAD decides what is speech.
    """

    def __init__(self, floor: float = 0.003) -> None:
        self._floor = floor  # running estimate of the background noise level
        self._min_floor = floor
        self.quiet_for = 0.0  # seconds since the last loud block

    def push(self, pcm: np.ndarray, sample_rate: int) -> None:
        if not len(pcm):
            return
        rms = float(np.sqrt(np.mean(np.square(pcm, dtype=np.float32))))
        seconds = len(pcm) / sample_rate
        if rms > max(self._floor * 3.0, 0.008):
            self.quiet_for = 0.0
            # Drift up slowly, so steady noise stops counting as speech.
            self._floor += (rms - self._floor) * min(1.0, seconds / 30.0)
        else:
            self.quiet_for += seconds
            self._floor = max(self._min_floor, self._floor + (rms - self._floor) * min(1.0, seconds / 0.5))
