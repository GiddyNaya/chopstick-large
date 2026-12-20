"""Check the web server's audio path without a browser.

Streams a WAV file to /ws at real-time pace, the way the page streams the
microphone, and prints what comes back. The server must be running.

    python -m chopstick_large.web.test_client samples/question.wav        one conversation
    python -m chopstick_large.web.test_client samples/question.wav 8      eight, all finishing speaking together
    python -m chopstick_large.web.test_client samples/question.wav 8 0.5  eight, starting half a second apart
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import websockets

from .. import read_wav

URL = "ws://127.0.0.1:8010/ws"
RATE = 16_000
BLOCK = 640  # 40 ms


async def converse(audio: np.ndarray, start_after: float) -> dict:
    """Hold one conversation: say the recording once, wait for the whole reply."""
    await asyncio.sleep(start_after)
    result = {"heard": None, "said": None, "audio_s": 0.0, "timings_ms": {}}
    async with websockets.connect(URL, max_size=None) as ws:
        ready = json.loads(await ws.recv())
        out_rate = ready["output_sample_rate"]
        done = asyncio.Event()
        samples = 0

        async def listen() -> None:
            nonlocal samples
            async for message in ws:
                if isinstance(message, bytes):
                    samples += len(message) // 4
                    continue
                event = json.loads(message)
                if event["type"] == "user":
                    result["heard"] = event["text"]
                elif event["type"] == "done":
                    result["said"] = event["text"]
                    result["timings_ms"] = event["timings_ms"]
                    done.set()

        listener = asyncio.create_task(listen())
        silence = np.zeros(BLOCK, dtype="<f4").tobytes()
        position = 0
        while not done.is_set():
            block = audio[position : position + BLOCK]
            await ws.send(block.tobytes() if len(block) else silence)
            position += BLOCK
            await asyncio.sleep(BLOCK / RATE)
        listener.cancel()
        result["audio_s"] = round(samples / out_rate, 1)
    return result


async def main(path: str, count: int, spacing: float) -> None:
    audio, rate = read_wav(path)
    # Linear resampling to 16 kHz is plenty for a test.
    audio = np.interp(np.arange(0, len(audio), rate / RATE), np.arange(len(audio)), audio).astype("<f4")

    # With the default spacing everyone stops talking at almost the same moment,
    # which is the worst case: every reply wants the language model at once.
    results = await asyncio.gather(*(converse(audio, i * spacing) for i in range(count)))
    for i, r in enumerate(results, 1):
        t = r["timings_ms"]
        print(
            f"{i:3d}  heard {r['heard']!r}\n     said  {r['said']!r}\n"
            f"     first audio {t.get('first_audio')} ms after speech ended "
            f"(first token {t.get('first_token')} ms), {r['audio_s']} s of audio"
        )
    firsts = sorted(r["timings_ms"].get("first_audio") or 0 for r in results)
    complete = sum(1 for r in results if r["said"])
    print(
        f"\n{complete}/{count} conversations got a reply; first audio: "
        f"median {firsts[len(firsts) // 2]} ms, slowest {firsts[-1]} ms"
    )


if __name__ == "__main__":
    asyncio.run(
        main(
            sys.argv[1] if len(sys.argv) > 1 else "samples/question.wav",
            int(sys.argv[2]) if len(sys.argv) > 2 else 1,
            float(sys.argv[3]) if len(sys.argv) > 3 else 0.07,
        )
    )
