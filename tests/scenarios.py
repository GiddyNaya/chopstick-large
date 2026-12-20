"""End-to-end check with real audio and all three models, no audio device.

Phonon speaks the user's lines, the audio is streamed into the engine in real
time exactly as a microphone would deliver it, and the timeline is printed.

    python tests/scenarios.py [--cpu] [--record demo.wav] [--user-voice Harper]

--cpu keeps the LLM off the GPU, which is closer to what a phone does.
--record writes the conversation as a stereo WAV: user left, assistant right.
--user-voice picks the Phonon voice that plays the user (the model keeps its own).
"""

from __future__ import annotations

import argparse
import resource
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chopstick_large import ChopstickLarge as Chopstick  # noqa: E402
from chopstick_large import Event  # noqa: E402

REPO = Path(__file__).resolve().parent.parent

BLOCK = 0.032  # seconds per "microphone" block

# Each scenario is a list of steps: a string is spoken by the user, a number is
# a pause in seconds, "wait" waits for the reply to finish, "interrupt:<text>"
# waits until the assistant is audibly talking and then talks over it.
SCENARIOS = {
    "question": ["What is the capital of France?", "wait"],
    "follow-up uses memory": ["And what language do they speak there?", "wait"],
    "statement then question is one turn": [
        "I've been feeling tired all week. Do you have any advice?",
        "wait",
    ],
    "mid-thought pause is joined": [
        "I'd like to know the distance between the earth and",
        0.5,
        "the moon.",
        "wait",
    ],
    "barge-in": [
        "Tell me about the history of the Roman Empire.",
        "interrupt:Stop. What is two plus two?",
        "wait",
    ],
    "reasoning": ["If a shirt costs twenty dollars and is half price, what do I pay?", "wait"],
}


def trim(pcm: np.ndarray, sr: int) -> np.ndarray:
    """Drop the synthesizer's leading and trailing silence so pauses are exact."""
    loud = np.flatnonzero(np.abs(pcm) > 0.02)
    return pcm[max(0, loud[0] - sr // 50) : loud[-1] + sr // 50]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--record")
    parser.add_argument("--user-voice")
    args = parser.parse_args()
    overrides = {"llm__n_gpu_layers": 0} if args.cpu else {}

    user_track: list[np.ndarray] = []
    replies: list[list] = []  # [start time, [pcm, ...], cut-off time or None]
    t0 = time.perf_counter()
    stamp = lambda: f"{time.perf_counter() - t0:6.2f}s"  # noqa: E731
    done = threading.Event()
    audio_started = threading.Event()
    results: list[dict] = []
    state = {"audio": 0, "user": ""}

    def on_audio(pcm: np.ndarray) -> None:
        if not audio_started.is_set():
            replies.append([time.perf_counter(), [], None])
        replies[-1][1].append(pcm.copy())
        state["audio"] += len(pcm)
        audio_started.set()

    def on_event(event: Event) -> None:
        kind, data = event.kind, {"text": event.text, **event.data}
        if kind == "audio":
            on_audio(event.audio)
        elif kind == "user":
            done.clear()
            audio_started.clear()
            state["audio"] = 0
            state["user"] = data["text"]
            print(f"  {stamp()}  USER       {data['text']}")
        elif kind == "interrupted":
            if audio_started.is_set():
                replies[-1][2] = time.perf_counter()
            print(f"  {stamp()}  (reply cut off)")
        elif kind == "done":
            m = data["timings_ms"]
            secs = state["audio"] / model.output_sample_rate
            print(f"  {stamp()}  ASSISTANT  {data['text'] or '(nothing heard)'}")
            print(
                f"           after end of speech: turn ended {m['turn_end']} ms, first token "
                f"{m['first_token']} ms, FIRST AUDIO {m['first_audio']} ms; "
                f"{secs:.1f}s of audio{' (cut off)' if data['interrupted'] else ''}"
            )
            results.append({"user": state["user"], **data})
            done.set()

    model = Chopstick.from_pretrained(REPO, **overrides)
    print("load:", {k: round(v, 2) for k, v in model.load_times.items()})
    tts, sr = model.tts, model.output_sample_rate
    engine = model.stream(on_event=on_event)

    recording_from = time.perf_counter()

    def feed(pcm: np.ndarray) -> None:
        # Keep the recording on the wall clock (synthesizing the user's lines takes time).
        behind = int((time.perf_counter() - recording_from) * sr) - sum(map(len, user_track))
        user_track.extend([np.zeros(max(0, behind), dtype=np.float32), pcm])
        step = int(sr * BLOCK)
        for i in range(0, len(pcm), step):
            started = time.perf_counter()
            engine.send(pcm[i : i + step], sr)
            time.sleep(max(0.0, BLOCK - (time.perf_counter() - started)))

    def silence(seconds: float) -> None:
        feed(np.zeros(int(sr * seconds), dtype=np.float32))

    def speak(text: str) -> None:
        pcm = trim(np.concatenate(list(tts.stream(text, voice=args.user_voice))), sr)
        print(f"  {stamp()}  (user says {text!r}, {len(pcm) / sr:.1f}s)")
        feed(pcm)
        print(f"  {stamp()}  (user stops)")

    silence(0.5)
    for name, steps in SCENARIOS.items():
        print(f"\n== {name}")
        done.clear()
        for step in steps:
            if isinstance(step, (int, float)):
                silence(step)
            elif step == "wait":
                # Wait for a reply that is not followed by another one.
                while True:
                    while not done.is_set():
                        silence(0.1)
                    silence(1.5)
                    if done.is_set() and not engine.is_responding:
                        break
            elif step.startswith("interrupt:"):
                audio_started.clear()
                while not audio_started.is_set():
                    silence(0.05)
                silence(1.5)
                speak(step.split(":", 1)[1])
            else:
                speak(step)
    engine.close()

    if args.record:
        left = np.concatenate(user_track)
        right = np.zeros(len(left) + sr * 10, dtype=np.float32)
        for start, parts, cut in replies:
            pcm = np.concatenate(parts)
            if cut is not None:
                pcm = pcm[: int((cut - start) * sr)]
            at = int((start - recording_from) * sr)
            right[at : at + len(pcm)] = pcm[: len(right) - at]
        right = right[: len(left)]
        stereo = (np.clip(np.stack([left, right], axis=1), -1, 1) * 32767).astype(np.int16)
        with wave.open(args.record, "wb") as f:
            f.setnchannels(2)
            f.setsampwidth(2)
            f.setframerate(sr)
            f.writeframes(stereo.tobytes())
        print(f"\nrecorded {args.record} ({len(left) / sr:.0f}s)")

    firsts = [r["timings_ms"]["first_audio"] for r in results if r["timings_ms"]["first_audio"]]
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024 if sys.platform == "darwin" else 1024)
    print(f"peak memory {peak:.0f} MB (all three models loaded)")
    print(f"{len(results)} replies; first audio after end of speech: "
          f"median {sorted(firsts)[len(firsts) // 2]} ms, worst {max(firsts)} ms")


if __name__ == "__main__":
    main()
