"""Every feature of Chopstick v1 Large, once, with the real networks. No audio device.

    python tests/features.py [--cpu]

Prints what each call returned and how long it took, and exits with an error if one of
them gave nothing or the wrong thing.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chopstick_large import ChopstickLarge, read_wav  # noqa: E402

failures: list[str] = []


def check(name: str, ok: bool, shown: str, started: float) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name} ({(time.perf_counter() - started) * 1000:.0f} ms): {shown}")
    if not ok:
        failures.append(name)


def main() -> None:
    overrides = {"llm__n_gpu_layers": 0} if "--cpu" in sys.argv else {}
    t = time.perf_counter()
    model = ChopstickLarge.from_pretrained(ROOT, **overrides)
    print("loaded in", {k: round(v, 2) for k, v in model.load_times.items()}, f"total {time.perf_counter() - t:.1f} s")
    question, rate = read_wav(ROOT / "samples" / "question.wav")  # "What is the tallest mountain in the world?"

    t = time.perf_counter()
    out = model.generate(question, rate)
    check("spoken question, spoken reply", "everest" in out.text.lower() and len(out.audio) > rate, f"{out.text!r} {out.timings_ms}", t)

    t = time.perf_counter()
    more = model.generate(*model.speak("How tall is it, in feet?"), history=out.history)
    check("follow-up uses the conversation", "29" in more.text, f"{more.text!r} {more.timings_ms}", t)

    t = time.perf_counter()
    heard = model.transcribe(question, rate, "en")
    check("speech recognition", "tallest mountain" in heard.lower(), repr(heard), t)

    t = time.perf_counter()
    french, french_rate = model.speak("Bonjour, où se trouve la gare la plus proche ?", voice="male", language="fr")
    check("speech in its own voice, French", len(french) > french_rate, f"{len(french) / french_rate:.1f} s at {french_rate} Hz", t)

    t = time.perf_counter()
    heard = model.transcribe(french, french_rate)
    check("recognition finds the language", "gare" in heard.lower(), repr(heard), t)

    t = time.perf_counter()
    english = model.translate(french, french_rate, "fr", "en")
    check("speech translation", "station" in english.lower(), repr(english), t)

    t = time.perf_counter()
    answer = model.ask(question, rate, "Is the speaker asking a question or giving an order? One word.")
    check("question about a recording", "question" in answer.lower(), repr(answer), t)

    t = time.perf_counter()
    answer = model.chat("What is twelve plus nineteen?")
    check("written question", "31" in answer or "thirty-one" in answer.lower(), repr(answer), t)

    t = time.perf_counter()
    thoughts: list[str] = []
    answer = "".join(model.llm.stream(model.llm.messages([], "What is twelve plus nineteen?"), thinking=True, on_thought=thoughts.append, max_tokens=600))
    check("reasoning first", bool(thoughts) and "31" in answer, f"{len(thoughts)} pieces of reasoning, then {answer.strip()!r}", t)

    asked: list[str] = []

    def get_weather(city: str) -> dict:
        """The weather in a city right now."""
        asked.append(city)
        return {"temperature_c": 31, "sky": "sunny"}

    model.add_tool(get_weather)
    t = time.perf_counter()
    out = model.generate(*model.speak("What's the weather like in Lagos right now?"))
    check("tool call from a spoken question", asked == ["Lagos"] and "31" in out.text, f"called with {asked}, said {out.text!r}", t)
    model.llm.tools.clear()

    model.close()
    if failures:
        sys.exit(f"failed: {failures}")
    print("all features ok")


if __name__ == "__main__":
    main()
