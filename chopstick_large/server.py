"""llama.cpp's server, started beside Chopstick v1 Large to run LFM3-Audio.

LFM3-Audio needs llama.cpp's audio support (its audio encoder and codec are loaded from a
second file), which the server has and the Python binding of llama.cpp does not yet. So the
model runs in `llama-server` as a child process on a local port, and is stopped with us.

The program is looked for in this order: the environment variable CHOPSTICK_LLAMA_SERVER,
`llm.server` in config.json, `bin/llama-server` in the model folder or beside this package,
and `llama-server` on the PATH. It needs llama.cpp b11960 or later.
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from .config import AudioLlmConfig

HELP = (
    "llama.cpp's server was not found. Install llama.cpp b11960 or later (for example "
    "`brew install llama.cpp`), or set CHOPSTICK_LLAMA_SERVER to the path of `llama-server`."
)


def find_server(cfg: AudioLlmConfig, model_dir: Path) -> str:
    here = Path(__file__).resolve().parent.parent
    for candidate in (
        os.environ.get("CHOPSTICK_LLAMA_SERVER"),
        cfg.server,
        model_dir / "bin" / "llama-server",
        here / "bin" / "llama-server",
        shutil.which("llama-server"),
    ):
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise FileNotFoundError(HELP)


class LlamaServer:
    """A running llama-server with the model loaded. `url` is its address."""

    def __init__(self, cfg: AudioLlmConfig, model_dir: Path) -> None:
        self._process: subprocess.Popen | None = None
        self.log: Path | None = None
        if cfg.url:
            self.url = cfg.url.rstrip("/")
            self._wait(5.0)
            return
        model, projector = model_dir / cfg.path, model_dir / cfg.projector
        for path in (model, projector):
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing. Run: python scripts/build_model.py")
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        slots = max(1, cfg.slots)
        command = [
            find_server(cfg, model_dir),
            "-m", str(model),
            "--mmproj", str(projector),
            "--host", "127.0.0.1",
            "--port", str(port),
            "-c", str(cfg.n_ctx * slots),  # the server divides it among the slots
            "-np", str(slots),
            "-t", str(cfg.n_threads),
            "-ngl", str(999 if cfg.n_gpu_layers < 0 else cfg.n_gpu_layers),
            "--no-ui",
        ]  # fmt: skip
        log = tempfile.NamedTemporaryFile(prefix="chopstick-large-", suffix=".log", delete=False)
        self.log = Path(log.name)
        self._process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        atexit.register(self.close)
        self._wait(180.0)

    def _wait(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if self._process is not None and self._process.poll() is not None:
                tail = self.log.read_text(errors="replace")[-1500:] if self.log else ""
                raise RuntimeError(f"llama-server stopped while loading the model:\n{tail}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as reply:
                    if json.loads(reply.read()).get("status") == "ok":
                        return
            except (urllib.error.URLError, OSError, ValueError):
                pass
            time.sleep(0.1)
        raise TimeoutError(f"llama-server at {self.url} did not become ready in {seconds:.0f} s")

    def close(self) -> None:
        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
