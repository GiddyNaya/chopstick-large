"""Model-free checks. Run: python tests/test_logic.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chopstick_large.tts import SpeechChunker, clean_for_speech  # noqa: E402
from chopstick_large.turn import AdaptiveTurnDetector  # noqa: E402


def test_turn_detector() -> None:
    atd = AdaptiveTurnDetector()
    cases = {
        "What's the weather like today?": "complete",
        "What is it?": "complete",
        "Tell me a joke.": "complete",
        "Yes.": "complete",
        "Okay": "complete",
        "I want to book a flight to": "incomplete",
        "I was thinking that, um": "incomplete",
        "So I went to the store and": "incomplete",
        "Well,": "incomplete",
        "Let me think...": "incomplete",
        "": "incomplete",
        "the red one": "neutral",
        "Paris": "neutral",
    }
    for text, want in cases.items():
        got = atd.classify(text)
        assert got == want, f"{text!r}: expected {want}, got {got}"
    assert (
        atd.hold_for("What time is it?")
        < atd.hold_for("Tell me a joke.")
        < atd.hold_for("Paris")
        < atd.hold_for("I want to")
    )
    # Only questions and one-word answers are answered without any extra wait.
    assert atd.is_clearly_finished("What time is it?")
    assert atd.is_clearly_finished("Yes.")
    assert not atd.is_clearly_finished("I've been feeling tired all week.")
    assert not atd.is_clearly_finished("Is it because of the")


def test_chunker() -> None:
    def run(text: str) -> list[str]:
        c = SpeechChunker(first_min_chars=24, max_chars=220)
        out: list[str] = []
        for i in range(0, len(text), 3):  # token-ish deltas
            out += c.push(text[i : i + 3])
        return out + c.flush()

    assert run("Hello there. How are you?") == ["Hello there.", "How are you?"]
    # Decimals and abbreviations do not end a sentence.
    assert run("Pi is 3.14 roughly. Dr. Smith agrees.") == ["Pi is 3.14 roughly.", "Dr. Smith agrees."]
    # The first chunk is cut at a clause so audio can start early; later ones are not.
    assert run("The sky looks blue during the day, because air scatters light, mostly blue. Yes.") == [
        "The sky looks blue during the day,",
        "because air scatters light, mostly blue.",
        "Yes.",
    ]
    # Nothing is lost or reordered.
    text = "One. Two! Three? Four, five and six"
    assert " ".join(run(text)) == text
    long = "word " * 100
    assert all(len(c) <= 220 for c in run(long))
    assert clean_for_speech("**Sure!** Here's a `list`:\n# One 😀") == "Sure! Here's a list: One"


if __name__ == "__main__":
    test_turn_detector()
    test_chunker()
    print("ok")
