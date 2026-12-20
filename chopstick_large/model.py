"""Chopstick v1 Large: speech in, speech out, with an audio language model listening.

    model = ChopstickLarge.from_pretrained()

    # One utterance in, one spoken reply out.
    out = model.generate(audio, sample_rate=16000)
    out.audio, out.sample_rate, out.text

    # Live, full duplex: push audio as it arrives, pull audio as it is made.
    with model.stream() as stream:
        stream.send(chunk, 16000)
        for event in stream: ...

Inside:

    microphone -> LFM3-Audio 2B (hears the speech itself, writes the reply)
               -> Phonon 31m (text -> speech)
    Moonshine Tiny + adaptive turn detection decide when the speaker has finished.

and everything else LFM3-Audio can do: `transcribe`, `translate`, `ask` about a recording,
`speak` in its own voice in other languages, `add_tool`, and reasoning before an answer.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

from .asr import Recognizer
from .config import HF_REPO, INPUT_SAMPLE_RATE, Config
from .llm import AudioReasoner, Tool, audio_part, wav_bytes
from .server import LlamaServer
from .tts import Speaker, SpeechChunker


@dataclass
class Output:
    """The result of `generate()`."""

    audio: np.ndarray  # mono float32 in [-1, 1]
    sample_rate: int
    text: str  # what the model said
    user_text: str  # empty: the question is heard, not transcribed
    history: list[dict]  # pass back in to continue the conversation
    timings_ms: dict[str, int] = field(default_factory=dict)


class ChopstickLarge:
    input_sample_rate = INPUT_SAMPLE_RATE  # preferred; any rate is accepted and resampled

    def __init__(self, model_dir: str | Path, config: Config | None = None) -> None:
        self.model_dir = Path(model_dir)
        self.config = config or Config.load(self.model_dir)
        self.load_times: dict[str, float] = {}

        t = time.perf_counter()
        self.asr = Recognizer(self.config.asr, self.model_dir)  # for turn-taking only
        self.load_times["asr"] = time.perf_counter() - t

        t = time.perf_counter()
        self.server = LlamaServer(self.config.llm, self.model_dir)
        self.llm = AudioReasoner(self.config.llm, self.server)
        self.llm.warm_up()
        self.load_times["llm"] = time.perf_counter() - t

        t = time.perf_counter()
        self.tts = Speaker(self.config.tts, self.model_dir)
        self.tts.warm_up()
        self.load_times["tts"] = time.perf_counter() - t

        self.output_sample_rate: int = self.tts.sample_rate
        # Names accepted by `voice=`; all of them ship in the model folder.
        self.voices: list[str] = self.tts.voices

    @classmethod
    def from_pretrained(cls, model_dir: str | Path | None = None, **overrides) -> "ChopstickLarge":
        """Load from a local folder or a Hugging Face repo id ("owner/name").

        With no argument, the weights come from a source checkout that has them (`asr/`,
        `llm/` and `tts/` beside the code), and otherwise from the model's Hugging Face
        repository, downloaded once and cached.

        Overrides use `section__field`, for example `llm__thinking=True`, `tts__voice="Zoey"`."""
        if model_dir is None:
            checkout = Path(__file__).resolve().parent.parent
            has_weights = all((checkout / part).is_dir() for part in ("asr", "llm", "tts"))
            model_dir = checkout if has_weights and (checkout / "config.json").exists() else HF_REPO
        if not Path(model_dir).is_dir():
            from huggingface_hub import snapshot_download

            model_dir = snapshot_download(
                str(model_dir), allow_patterns=["config.json", "asr/*", "llm/*", "tts/*"]
            )
        config = Config.load(model_dir)
        for key, value in overrides.items():
            section, _, name = key.partition("__")
            target = getattr(config, section, None)
            if target is None or not hasattr(target, name):
                raise TypeError(f"unknown option {key!r}; use section__field, e.g. llm__max_tokens")
            setattr(target, name, value)
        return cls(model_dir, config)

    def voice_info(self) -> list[dict]:
        """Name, accent, gender and a one-line description of each bundled voice."""
        listing = self.model_dir / self.config.tts.path / "voices.json"
        return json.loads(listing.read_text()) if listing.exists() else []

    # -------------------------------------------------------------- one-shot

    def generate(
        self,
        audio: np.ndarray,
        sample_rate: int,
        history: list[dict] | None = None,
        voice: str | None = None,
        thinking: bool | None = None,
    ) -> Output:
        """Answer one spoken utterance with one spoken reply."""
        return list(self.generate_stream(audio, sample_rate, history, voice, thinking))[-1]

    def generate_stream(
        self,
        audio: np.ndarray,
        sample_rate: int,
        history: list[dict] | None = None,
        voice: str | None = None,
        thinking: bool | None = None,
    ) -> Iterator[np.ndarray | Output]:
        """Like `generate`, but yields reply audio chunk by chunk as it is synthesized, and
        the complete `Output` last. Its `user_text` is empty: nothing transcribes the
        question on the way (use `transcribe` for that), and `history` holds it as audio."""
        voice = self.tts.check_voice(voice)
        history = list(history or [])
        t0 = time.perf_counter()
        wav = wav_bytes(audio, sample_rate)
        timings: dict[str, int] = {}
        pcm: list[np.ndarray] = []
        text = ""
        chunker = SpeechChunker(self.config.tts.first_chunk_min_chars, self.config.tts.chunk_max_chars)

        def speak(pieces: list[str]) -> Iterator[np.ndarray]:
            for piece in pieces:
                for chunk in self.tts.stream(piece, voice=voice):
                    timings.setdefault("first_audio", _ms(t0))
                    pcm.append(chunk)
                    yield chunk

        for delta in self.llm.stream(self.llm.messages(history, "", wav), thinking=thinking):
            timings.setdefault("first_token", _ms(t0))
            text += delta
            yield from speak(chunker.push(delta))
        yield from speak(chunker.flush())
        history += [
            {"role": "user", "content": [audio_part(wav)]},
            {"role": "assistant", "content": text.strip()},
        ]
        timings["total"] = _ms(t0)
        yield Output(
            audio=np.concatenate(pcm) if pcm else np.zeros(0, dtype=np.float32),
            sample_rate=self.output_sample_rate,
            text=text.strip(),
            user_text="",
            history=history,
            timings_ms=timings,
        )

    # ------------------------------------------------------------- streaming

    def stream(
        self, on_event: Callable | None = None, realtime: bool = True, voice: str | None = None
    ):
        """Open a live conversation. Any number can be open at once; they share the loaded
        networks. See `chopstick_large.stream.LargeStream`.

        `voice="lfm3"` gives a conversation in LFM3-Audio's own voice in place of Phonon's
        (`chopstick_large.native.NativeStream`): for languages other than English."""
        if voice == "lfm3":
            from .native import NativeStream

            return NativeStream(self, on_event=on_event, realtime=realtime)
        from .stream import LargeStream

        return LargeStream(self, on_event=on_event, realtime=realtime, voice=voice)

    # ------------------------------------------- what else LFM3-Audio can do

    def transcribe(self, audio: np.ndarray, sample_rate: int, language: str | None = None) -> str:
        """Speech to text in any of the model's languages ("fr", "French"); None = detect."""
        return self.llm.transcribe(wav_bytes(audio, sample_rate), language)

    def translate(self, audio: np.ndarray, sample_rate: int, source: str, target: str = "en") -> str:
        """Speech in `source` to text in `target`."""
        return self.llm.translate(wav_bytes(audio, sample_rate), source, target)

    def ask(self, audio: np.ndarray, sample_rate: int, question: str, thinking: bool = False) -> str:
        """Answer a question about a recording: the speaker, the tone, the sounds in it."""
        return self.llm.ask(wav_bytes(audio, sample_rate), question, thinking)

    def chat(self, text: str, history: list[dict] | None = None, thinking: bool | None = None) -> str:
        """A written question, a written answer."""
        return self.llm.reply(self.llm.messages(list(history or []), text), thinking=thinking)

    def speak(self, text: str, voice: str | None = None, language: str = "en") -> tuple[np.ndarray, int]:
        """Text to speech. English in one of the 42 Phonon voices by default; with
        `voice="female"` or `"male"`, or any other `language`, in LFM3-Audio's own voice.
        Returns mono float audio and its sample rate."""
        if voice in ("female", "male") or language.strip().lower() not in ("en", "en-us", "english", "american english"):
            return self.llm.speak(text, language, voice if voice in ("female", "male") else "female")
        chunks = list(self.tts.stream(text, voice=self.tts.check_voice(voice)))
        return (np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)), self.output_sample_rate

    def add_tool(
        self, function: Callable[..., Any], name: str | None = None, description: str = "",
        parameters: dict | None = None,
    ) -> Tool:  # fmt: skip
        """Give the model something it can call, in a live conversation as well: it decides
        when, the function is run here, and the model puts the result in its own words."""
        return self.llm.add_tool(function, name, description, parameters)

    def close(self) -> None:
        self.asr.close()
        self.server.close()


def _ms(since: float) -> int:
    return round((time.perf_counter() - since) * 1000)
