"""Streaming speech synthesis with Gradium Phonon 31m (q8 GGUF)."""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Iterator

import numpy as np

from .config import TtsConfig

_ABBREVIATIONS = ("mr.", "mrs.", "ms.", "dr.", "st.", "vs.", "e.g.", "i.e.", "etc.", "no.")
_SENTENCE_END = re.compile(r"[.!?]+[\"')\]]*\s")
_CLAUSE_END = re.compile(r"[,;:—–]\s")
# Anything a 1B model might emit that should not be read aloud.
_UNSPEAKABLE = re.compile(r"[*_#`~|<>\[\]{}\\]|[\U0001F000-\U0001FAFF☀-➿]")


def clean_for_speech(text: str) -> str:
    return re.sub(r"\s+", " ", _UNSPEAKABLE.sub("", text)).strip()


class SpeechChunker:
    """Cut a token stream into speakable chunks.

    Sentences are the unit, because a synthesizer fed word by word sounds like a
    list. The first chunk may end at a clause so that audio starts sooner.
    """

    def __init__(self, first_min_chars: int = 24, max_chars: int = 220) -> None:
        self._buf = ""
        self._first = True
        self._first_min = first_min_chars
        self._max = max_chars

    def push(self, delta: str) -> list[str]:
        self._buf += delta
        out: list[str] = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            chunk, self._buf = clean_for_speech(self._buf[:cut]), self._buf[cut:]
            if chunk:
                out.append(chunk)
                self._first = False
        return out

    def flush(self) -> list[str]:
        chunk, self._buf = clean_for_speech(self._buf), ""
        return [chunk] if chunk else []

    def _find_cut(self) -> int | None:
        for m in _SENTENCE_END.finditer(self._buf):
            if not self._buf[: m.end()].rstrip().lower().endswith(_ABBREVIATIONS):
                return m.end()
        if self._first:
            for m in _CLAUSE_END.finditer(self._buf):
                if m.end() >= self._first_min:
                    return m.end()
        if len(self._buf) > self._max:
            space = self._buf.rfind(" ", 0, self._max)
            return space + 1 if space > 0 else self._max
        return None


class Speaker:
    def __init__(self, cfg: TtsConfig, model_dir: Path) -> None:
        import ptts

        path = model_dir / cfg.path
        if not path.is_dir():
            raise FileNotFoundError(f"{path} is missing. Run: python scripts/build_model.py")
        ptts.set_num_threads(cfg.n_threads)
        conditions = {"duration_delta": cfg.speed} if cfg.speed else None
        # A local folder never touches the network.
        self._tts = ptts.TTS(
            str(path),
            device=cfg.device,
            quant=cfg.quant,
            voice=cfg.voice,
            lang="en",
            conditions=conditions,
        )
        # The default voice plus every file in the checkpoint's voices/ folder.
        self.voices: list[str] = list(self._tts.voices)
        self.sample_rate: int = self._tts.sample_rate
        self.quant: str = self._tts.quant
        self.device: str = self._tts.device

    def warm_up(self) -> None:
        for _ in self.stream("Hi."):
            pass

    def check_voice(self, voice: str | None) -> str | None:
        if voice is not None and voice not in self.voices:
            raise ValueError(f"unknown voice {voice!r}; choose one of model.voices")
        return voice

    def stream(
        self, text: str, cancel: threading.Event | None = None, voice: str | None = None
    ) -> Iterator[np.ndarray]:
        """Yield float32 PCM chunks as Phonon decodes them, frame by frame."""
        with self._tts.stream(text, voice=voice) as audio:
            for pcm in audio:
                if cancel is not None and cancel.is_set():
                    break
                yield pcm
