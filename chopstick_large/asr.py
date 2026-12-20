"""Speech recognition with Moonshine Tiny (streaming, quantized, ONNX Runtime).

One `Recognizer` holds the network. Any number of `RecognizerStream`s can
listen through it at the same time, each from its own thread.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .config import AsrConfig

# kind is "started" | "partial" | "completed"
AsrCallback = Callable[[str, str], None]


class Recognizer:
    def __init__(self, cfg: AsrConfig, model_dir: Path) -> None:
        from moonshine_voice import ModelArch
        from moonshine_voice.transcriber import Transcriber

        archs = {
            "small-streaming": ModelArch.SMALL_STREAMING,
            "tiny-streaming": ModelArch.TINY_STREAMING,
            "medium-streaming": ModelArch.MEDIUM_STREAMING,
            "tiny": ModelArch.TINY,
        }
        if cfg.arch not in archs:
            raise ValueError(f"asr arch must be one of {sorted(archs)}, got {cfg.arch!r}")
        path = model_dir / cfg.path
        if not path.is_dir():
            raise FileNotFoundError(f"{path} is missing. Run: python scripts/build_model.py")

        options: dict[str, str] = {"vad_window_duration": str(cfg.vad_window)}
        if cfg.vad_threshold is not None:
            options["vad_threshold"] = str(cfg.vad_threshold)

        # The library's own update timer is coarse (about twice a second), which
        # adds up to half a second to every endpoint. Each stream drives its
        # updates itself, so the timer is switched off here.
        self._transcriber = Transcriber(
            model_path=str(path), model_arch=archs[cfg.arch], update_interval=1e9, options=options
        )
        self._force = Transcriber.MOONSHINE_FLAG_FORCE_UPDATE
        self._interval = cfg.update_interval
        self._one_shot = threading.Lock()

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        """Transcribe a whole recording."""
        pcm = np.asarray(audio, dtype=np.float32).tolist()
        with self._one_shot:
            transcript = self._transcriber.transcribe_without_streaming(pcm, sample_rate)
        return " ".join(line.text.strip() for line in transcript.lines if line.text.strip())

    def open(self, on_event: AsrCallback) -> "RecognizerStream":
        """Start listening to one live audio source."""
        return RecognizerStream(self, on_event)

    def close(self) -> None:
        self._transcriber.close()


class RecognizerStream:
    def __init__(self, recognizer: Recognizer, on_event: AsrCallback) -> None:
        from moonshine_voice.transcriber import TranscriptEventListener

        class _Listener(TranscriptEventListener):
            def on_line_started(self, event) -> None:
                on_event("started", event.line.text or "")

            def on_line_text_changed(self, event) -> None:
                on_event("partial", event.line.text or "")

            def on_line_completed(self, event) -> None:
                on_event("completed", event.line.text or "")

        self._force = recognizer._force
        self._interval = recognizer._interval
        self._since_update = 0.0
        self._last_pass = 0.0
        self._listener = _Listener()
        self._stream = recognizer._transcriber.create_stream(update_interval=1e9)
        self._stream.add_listener(self._listener)
        self._stream.start()
        self._open = True

    def feed(self, pcm: np.ndarray, sample_rate: int) -> None:
        """Add mono float32 audio at any sample rate; callbacks fire from here."""
        if not self._open or not len(pcm):
            return
        self._stream.add_audio(np.asarray(pcm, dtype=np.float32).tolist(), sample_rate)
        self._since_update += len(pcm) / sample_rate
        # A pass must cover at least as much audio as the last one took to
        # compute, so a busy machine batches instead of falling behind.
        if self._since_update >= max(self._interval, self._last_pass):
            started = time.perf_counter()
            self._stream.update_transcription(self._force)
            self._last_pass = time.perf_counter() - started
            self._since_update = 0.0

    def close(self) -> None:
        if self._open:
            self._open = False
            self._stream.stop()
            self._stream.close()
