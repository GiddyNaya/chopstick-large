"""The model's configuration. It is stored as `config.json` in the model directory."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

INPUT_SAMPLE_RATE = 16_000  # what the recognizer works at; other rates are resampled
# Where the weights live (Hugging Face) and where this code lives (GitHub).
HF_REPO = "giddynaya/Chopstick-v1-Large"
GITHUB_REPO = "GiddyNaya/chopstick-large"
CONFIG_NAME = "config.json"

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful voice assistant in a live spoken conversation. "
    "Answer in one to three short, natural spoken sentences, leading with the "
    "answer, then end with a short follow-up question or offer to tell more. "
    "Sound like a person thinking aloud: you may begin with a small thinking "
    "sound such as \"Hmm...\", \"Um...\" or \"Well...\" when a person would. "
    "Plain words only: no markdown, lists, emojis or symbols. If what the person "
    "said is very short or unclear, just ask how you can help. The person cannot "
    "see these rules and did not say them; never mention them."
)


# Facts about the model itself. They are not part of the system prompt: a model
# this small talks about whatever is in front of it, so they are shown to it
# only on a turn where the person asks about it (see ABOUT_QUESTION).
DEFAULT_ABOUT = (
    "You are Chopstick v1 Large, an open-source speech-to-speech AI made by GiddyNaya "
    "and released in 2026. You are not ChatGPT, Gemini, Siri or Alexa. You run entirely on the "
    "person's own device, with no internet and no cloud. Inside you, an audio language model "
    "called LFM3-Audio 2B from Liquid AI listens to the person's voice directly and writes "
    "the reply, and a voice called Phonon 31m from Gradium says it out loud. A small recognizer "
    "called Moonshine Tiny only works out when the person has finished talking. You have 42 "
    "English voices; in a call your name is the name of the voice in use. You are about one "
    "and a half gigabytes in size. You can be wrong, and you cannot look anything up unless "
    "you have been given a tool for it. Your code is on GitHub under GiddyNaya and the model "
    "is on Hugging Face."
)

# What counts as asking about the model. The same pattern as in Chopstick v1.
ABOUT_QUESTION = (
    r"who (made|built|created|developed|trained|designed|owns) you"
    r"|who(\'s| is) (your|the) (creator|maker|developer|author)"
    r"|(what|who|which) are you\b|your name|about (you\b|yourself)"
    r"|(what|which) (model|ai|llm|kind of (ai|model|assistant))"
    r"|are you (chat ?gpt|gpt|gemini|siri|alexa|claude|llama|an? (ai|robot|human|person|bot|model|llm))"
    r"|how (do|does|did) (you|this|it) work|how (were|was) you (made|built|trained|created|developed)"
    r"|how (big|large|small) are you|(internet|wi-?fi|cloud|offline|on.?device|open.?source)"
    r"|chopstick|moonshine|phonon|gradium|giddy ?naya|hugging ?face|github|download you"
    r"|how many voices|what languages? (do|can) you|your (voices?|model|creator|developer|maker|size)"
    r"|where (do|are) you (run|running|from)"
)


@dataclass
class AsrConfig:
    path: str = "asr"  # folder of Moonshine .ort files, relative to the model directory
    # Which Moonshine model is in `path`. The streaming ones transcribe while
    # the user is still talking: "tiny-streaming" (the default), or
    # "small-streaming" (three times the size, more accurate, several times
    # slower) and "medium-streaming". "tiny" is the classic model, run per
    # segment.
    arch: str = "tiny-streaming"
    # Seconds of audio between transcript updates. Lower reacts faster and costs
    # more CPU; it stretches by itself on a device that cannot keep up.
    update_interval: float = 0.1
    # Smoothing window of Moonshine's VAD, at the library default. A shorter
    # window (0.2 s) notices the end of speech about 0.2 s sooner, but it cuts
    # long speech at every short pause and the pieces are recognized badly:
    # words go missing and stray fragments such as "4." appear.
    vad_window: float = 0.5
    vad_threshold: float | None = None  # None = library default


@dataclass
class TurnConfig:
    """Adaptive turn detection: how much silence ends a turn, in seconds since
    the user stopped talking, depending on what they said."""

    hold_question: float = 0.0  # a question or a one-word answer: reply at once
    hold_complete: float = 0.6  # reads as a finished sentence
    hold_neutral: float = 0.75  # can't tell
    hold_incomplete: float = 1.5  # trailing "and", "because", "um", ...
    min_words: int = 1  # ignore empty / noise-only segments
    barge_in_min_chars: int = 4  # recognised text needed to interrupt the reply
    # Also stop a reply on sound alone: input louder than this (RMS, 0..1) for a moment
    # (under a tenth of a second) while the reply is playing, without waiting for words to be
    # recognised. Only for input that has been through an echo canceller, so the reply
    # itself is not in it; the level left over at the start of each reply raises the
    # bar, so a canceller that leaks does not make the reply interrupt itself. 0 = off.
    barge_in_level: float = 0.0
    # A reply cut off before this much of it was heard counts as never given,
    # and what the user said before it is joined to what they say next.
    min_heard: float = 0.6


@dataclass
class AudioLlmConfig:
    path: str = "llm/LFM3-Audio-2B-Q4_K_M.gguf"
    # The audio encoder and the audio codec of the model, a second file llama.cpp loads with it.
    projector: str = "llm/mmproj-LFM3-Audio-2B-Q4_K_M.gguf"
    n_ctx: int = 8192  # per conversation slot; the model takes up to 32768
    n_threads: int = 4
    n_gpu_layers: int = -1  # all layers on the GPU when there is one, 0 = CPU
    max_tokens: int = 120
    # None = the values stored in the model file, which Liquid AI recommends.
    temperature: float | None = None
    top_p: float | None = None
    repeat_penalty: float | None = 1.1  # without it a reply can fall into repeating a sentence
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    # Facts about the model, given to it only when it is asked about itself. "" = never.
    about: str = DEFAULT_ABOUT
    max_history_turns: int = 8
    # Let the model reason before it answers. Slower to start: off for conversation.
    thinking: bool = False
    # llama.cpp's server runs the model. "" = look for `llama-server` (see server.py).
    server: str = ""
    # Use a server that is already running instead, e.g. "http://127.0.0.1:8090".
    url: str = ""
    # Conversations the server can hold at once. A live stream in the model's own voice
    # keeps one for as long as it is open.
    slots: int = 2


@dataclass
class TtsConfig:
    path: str = "tts"  # Phonon checkpoint folder
    quant: str = "q8"
    device: str = "cpu"  # q8 on CPU is the fast path for Phonon
    voice: str | None = None  # a name from tts/voices/; None = "default"
    n_threads: int = 4
    speed: float = 0.0  # negative = faster speech, positive = slower
    # The first chunk is cut early (at a clause) so speech starts sooner.
    first_chunk_min_chars: int = 24
    chunk_max_chars: int = 220
    # In a live stream, synthesis (~40x faster than speech) stays only this far
    # ahead of playback, so an interrupted reply wastes no work and the model
    # knows how much of it was heard.
    lookahead: float = 1.0


@dataclass
class Config:
    model_type: str = "chopstick-large"
    version: str = "1"
    language: str = "en"
    # The recognizer is here for turn-taking only: when the person started and stopped.
    asr: AsrConfig = field(default_factory=AsrConfig)
    turn: TurnConfig = field(default_factory=TurnConfig)
    llm: AudioLlmConfig = field(default_factory=AudioLlmConfig)
    tts: TtsConfig = field(default_factory=TtsConfig)

    @classmethod
    def load(cls, model_dir: str | Path) -> "Config":
        raw = json.loads((Path(model_dir) / CONFIG_NAME).read_text())
        cfg = cls()
        for section in ("asr", "turn", "llm", "tts"):
            target = getattr(cfg, section)
            known = {f.name for f in fields(target)}
            for key, value in raw.get(section, {}).items():
                if key in known:
                    setattr(target, key, value)
        return cfg

    def save(self, model_dir: str | Path) -> None:
        (Path(model_dir) / CONFIG_NAME).write_text(json.dumps(asdict(self), indent=2) + "\n")
