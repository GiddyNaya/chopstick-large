"""Settings of Chopstick v1 Large. Stored as config.json beside the weights."""

from __future__ import annotations

from dataclasses import dataclass, field

from chopstick.config import ABOUT_QUESTION, CONFIG_NAME, DEFAULT_SYSTEM_PROMPT, AsrConfig, TtsConfig, TurnConfig
from chopstick.config import Config as BaseConfig

HF_REPO = "giddynaya/Chopstick-v1-Large"

__all__ = ["ABOUT_QUESTION", "CONFIG_NAME", "HF_REPO", "AudioLlmConfig", "Config"]

# Facts about the model itself, shown to it only on a turn where the person asks about it.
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
class Config(BaseConfig):
    model_type: str = "chopstick-large"
    version: str = "1"
    # The recognizer is here for turn-taking only: when the person started and stopped.
    asr: AsrConfig = field(default_factory=AsrConfig)
    turn: TurnConfig = field(default_factory=TurnConfig)
    llm: AudioLlmConfig = field(default_factory=AudioLlmConfig)
    tts: TtsConfig = field(default_factory=TtsConfig)
