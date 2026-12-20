"""Listening and reasoning with LFM3-Audio 2B (Q4_K_M GGUF), run by llama.cpp's server.

The model takes the person's voice itself, with no speech recognizer in front of it, and
writes its reply as text for Phonon to speak. Everything else the model can do is here too:
speech recognition and translation, questions about a recording, speech in its own voice
in many languages, reasoning before it answers, and calling tools.
"""

from __future__ import annotations

import base64
import http.client
import io
import json
import re
import threading
import urllib.parse
import wave
from dataclasses import dataclass
from typing import Any, Callable, Iterator

import numpy as np

from .config import ABOUT_QUESTION, AudioLlmConfig
from .server import LlamaServer

RATE = 16_000  # what the model listens at
# Left to itself the model answers a spoken question in speech of its own. A reply that
# Phonon is to speak must stay text, so the tokens that switch to speech are ruled out.
SPEECH_TOKENS = ("<|audio_start|>", "<|text_start|>", "<|text_end|>", "<|mixed_start|>", "<|mixed_end|>")
THINK_TOKENS = ("<think>",)
TOOL_TOKENS = ("<tool_call>", "<|tool_call_start|>")
MAX_TOOL_ROUNDS = 4
# The model's own voices speak these languages (Phonon speaks English only).
LANGUAGES = {
    "ar": "Arabic", "da": "Danish", "de": "German", "el": "Greek", "en": "American English",
    "en-gb": "British English", "en-us": "American English", "fi": "Finnish", "fr": "French",
    "he": "Hebrew", "it": "Italian", "ja": "Japanese", "ko": "Korean", "nl": "Dutch",
    "pl": "Polish", "pt": "Portuguese", "es": "Spanish", "sv": "Swedish", "tr": "Turkish",
    "zh": "Chinese",
}  # fmt: skip


def language_name(language: str) -> str:
    """"fr" or "French" -> "French"."""
    return LANGUAGES.get(language.strip().lower(), language.strip())


def wav_bytes(pcm: np.ndarray, sample_rate: int) -> bytes:
    """Mono float audio as a 16 kHz, 16-bit WAV file, which is what the model is given."""
    pcm = np.asarray(pcm, dtype=np.float32)
    if pcm.ndim == 2:
        pcm = pcm.mean(axis=1)
    if sample_rate != RATE and len(pcm):
        at = np.arange(0, len(pcm), sample_rate / RATE)
        pcm = np.interp(at, np.arange(len(pcm)), pcm)
    return pcm16_wav((np.clip(pcm, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())


def pcm16_wav(pcm16: bytes, sample_rate: int = RATE) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16)
    return out.getvalue()


def audio_part(wav: bytes) -> dict:
    """A recording as a piece of a chat message."""
    return {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav).decode(), "format": "wav"}}


@dataclass
class Tool:
    """Something the model may call: `function(**arguments)` returns what it is told back."""

    name: str
    description: str
    parameters: dict
    function: Callable[..., Any]

    def spec(self) -> dict:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


class AudioReasoner:
    def __init__(self, cfg: AudioLlmConfig, server: LlamaServer) -> None:
        self.cfg = cfg
        self.context_tokens = 0  # tokens in the context window after the last reply
        self.tools: dict[str, Tool] = {}
        self._url = urllib.parse.urlparse(server.url)
        self._ids = {
            token: self._post("/tokenize", {"content": token, "parse_special": True})["tokens"]
            for token in SPEECH_TOKENS + THINK_TOKENS + TOOL_TOKENS
        }

    # ------------------------------------------------------------------ http

    def _connection(self, timeout: float = 300.0) -> http.client.HTTPConnection:
        return http.client.HTTPConnection(self._url.hostname, self._url.port, timeout=timeout)

    def _post(self, path: str, body: dict) -> Any:
        connection = self._connection()
        try:
            connection.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            reply = connection.getresponse()
            data = reply.read()
            if reply.status != 200:
                raise RuntimeError(f"llama-server {path}: {reply.status} {data[:300]!r}")
            return json.loads(data) if reply.getheader("Content-Type", "").startswith("application/json") else data
        finally:
            connection.close()

    def _ban(self, *groups: tuple[str, ...]) -> list:
        return [[token_id, False] for group in groups for token in group for token_id in self._ids[token]]

    def _request(self, messages: list[dict], max_tokens: int | None, thinking: bool, tools: bool) -> dict:
        banned = [SPEECH_TOKENS]
        if not thinking:
            banned.append(THINK_TOKENS)
        if not tools:
            banned.append(TOOL_TOKENS)  # with none on offer it would make one up
        body: dict = {
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens or self.cfg.max_tokens,
            "logit_bias": self._ban(*banned),
            "cache_prompt": True,
        }
        if tools:
            body["tools"] = [tool.spec() for tool in self.tools.values()]
        for key in ("temperature", "top_p", "repeat_penalty"):
            if getattr(self.cfg, key) is not None:
                body[key] = getattr(self.cfg, key)
        return body

    def _events(self, body: dict, cancel: threading.Event | None) -> Iterator[dict]:
        """The server's stream of pieces for one request. Closing the connection, which
        happens when the caller stops reading, makes the server stop writing."""
        connection = self._connection()
        try:
            connection.request(
                "POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"}
            )
            reply = connection.getresponse()
            if reply.status != 200:
                raise RuntimeError(f"llama-server: {reply.status} {reply.read()[:300]!r}")
            for line in reply:
                if cancel is not None and cancel.is_set():
                    return
                if line.startswith(b"data: ") and not line.startswith(b"data: [DONE]"):
                    yield json.loads(line[6:])
        finally:
            connection.close()

    # ---------------------------------------------------------- conversation

    def add_tool(
        self, function: Callable[..., Any], name: str | None = None, description: str = "",
        parameters: dict | None = None,
    ) -> Tool:  # fmt: skip
        """Offer `function` to the model. `parameters` is a JSON schema of its arguments;
        without one, each argument of the function is taken to be a string."""
        import inspect

        name = name or function.__name__
        if parameters is None:
            arguments = list(inspect.signature(function).parameters)
            parameters = {
                "type": "object",
                "properties": {argument: {"type": "string"} for argument in arguments},
                "required": arguments,
            }
        tool = Tool(name, description or (function.__doc__ or "").strip(), parameters, function)
        self.tools[name] = tool
        return tool

    def messages(self, history: list[dict], user_text: str, audio: bytes | None = None) -> list[dict]:
        """The prompt for one turn. With `audio` (a WAV file) the model hears the turn
        itself; `user_text` is then only looked at to see what the turn is about."""
        keep = self.cfg.max_history_turns * 2
        system = self.cfg.system_prompt
        # Asked about itself, the model is handed the facts for this turn only.
        if self.cfg.about and re.search(ABOUT_QUESTION, user_text, re.IGNORECASE):
            system = f"{system} Facts about you, for this answer: {self.cfg.about}"
        return [
            {"role": "system", "content": system},
            *history[-keep:],
            {"role": "user", "content": [audio_part(audio)] if audio else user_text},
        ]

    def warm_up(self) -> None:
        """Read the system prompt once, so the first real turn finds it in the server's cache."""
        for _ in self.stream(self.messages([], "Hello"), max_tokens=1):
            pass

    def stream(
        self,
        messages: list[dict],
        cancel: threading.Event | None = None,
        max_tokens: int | None = None,
        thinking: bool | None = None,
        on_thought: Callable[[str], None] | None = None,
    ) -> Iterator[str]:
        """Yield the reply's text as it is written. A tool the model calls is run and its
        result handed back, until the model answers in words. The server keeps the
        conversation so far in its cache, so each turn only reads what is new."""
        thinking = self.cfg.thinking if thinking is None else thinking
        messages = list(messages)
        for _ in range(MAX_TOOL_ROUNDS):
            calls: dict[int, dict] = {}
            wrote = False
            for event in self._events(self._request(messages, max_tokens, thinking, bool(self.tools)), cancel):
                timings = event.get("timings")
                if timings:
                    self.context_tokens = sum(int(timings.get(k, 0)) for k in ("cache_n", "prompt_n", "predicted_n"))
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {})
                    if delta.get("reasoning_content") and on_thought is not None:
                        on_thought(delta["reasoning_content"])
                    for call in delta.get("tool_calls") or []:
                        slot = calls.setdefault(call.get("index", 0), {"id": "", "name": "", "arguments": ""})
                        slot["id"] = call.get("id") or slot["id"]
                        function = call.get("function", {})
                        slot["name"] = function.get("name") or slot["name"]
                        slot["arguments"] += function.get("arguments") or ""
                    if delta.get("content"):
                        wrote = True
                        yield delta["content"]
            if not calls or wrote or (cancel is not None and cancel.is_set()):
                return
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                        for c in calls.values()
                    ],
                }
            )
            for call in calls.values():
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": self._run_tool(call)})

    def _run_tool(self, call: dict) -> str:
        tool = self.tools.get(call["name"])
        if tool is None:
            return json.dumps({"error": f"there is no tool called {call['name']}"})
        try:
            result = tool.function(**json.loads(call["arguments"] or "{}"))
        except Exception as error:  # the model is told, and can say so
            return json.dumps({"error": str(error)})
        return result if isinstance(result, str) else json.dumps(result)

    def reply(self, messages: list[dict], **options) -> str:
        return "".join(self.stream(messages, **options)).strip()

    # ------------------------------------------------- the model's other uses

    def transcribe(self, wav: bytes, language: str | None = None) -> str:
        """Speech to text. Without `language` the model works out which one it is."""
        task = f"Perform ASR in {language_name(language)}." if language else "Perform ASR."
        return self._task(task, [audio_part(wav)], 1024)

    def translate(self, wav: bytes, source: str, target: str) -> str:
        """Speech in one language to text in another."""
        task = f"Convert the speech in {language_name(source)} to written {language_name(target)}."
        return self._task(task, [audio_part(wav)], 1024)

    def ask(self, wav: bytes, question: str, thinking: bool = False) -> str:
        """A question about a recording: who is speaking, how, what else can be heard."""
        content = [audio_part(wav), {"type": "text", "text": question}]
        return self.reply([{"role": "user", "content": content}], max_tokens=512, thinking=thinking)

    def _task(self, task: str, content: list[dict], max_tokens: int) -> str:
        messages = [{"role": "system", "content": task}, {"role": "user", "content": content}]
        body = self._request(messages, max_tokens, thinking=False, tools=False)
        text = ""
        for event in self._events(body, None):
            for choice in event.get("choices", []):
                text += choice.get("delta", {}).get("content") or ""
        return text.strip()

    def speak(self, text: str, language: str = "en", voice: str = "female") -> tuple[np.ndarray, int]:
        """Speech in the model's own voice ("female" or "male"), in any of its languages.
        Returns mono float audio and its sample rate."""
        if voice not in ("female", "male"):
            raise ValueError('the model\'s own voices are "female" and "male"')
        task = f"Perform TTS in {language_name(language)} using a {voice} voice."
        data = self._post("/v1/audio/speech", {"input": text, "voice": voice, "instructions": task, "response_format": "wav"})
        with wave.open(io.BytesIO(data)) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
            return pcm, w.getframerate()
