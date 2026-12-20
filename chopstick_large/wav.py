"""Minimal 16-bit WAV helpers, so trying the model needs no audio library."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np


def read_wav(source: str | Path | bytes) -> tuple[np.ndarray, int]:
    """Return (mono float32 audio, sample rate) from a file path or WAV bytes."""
    path = "<bytes>" if isinstance(source, bytes) else source
    with wave.open(io.BytesIO(source) if isinstance(source, bytes) else str(source), "rb") as f:
        if f.getsampwidth() != 2:
            raise ValueError(f"{path}: only 16-bit PCM WAV files are supported")
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        if f.getnchannels() > 1:
            pcm = pcm.reshape(-1, f.getnchannels()).mean(axis=1)
        return pcm, f.getframerate()


def wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    return buffer.getvalue()


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int) -> None:
    Path(path).write_bytes(wav_bytes(audio, sample_rate))
