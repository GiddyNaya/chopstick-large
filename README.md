# Chopstick v1 Large

Chopstick v1 Large is a real-time speech-to-speech model: you talk, it talks back. It is the
larger sibling of [Chopstick v1](https://github.com/GiddyNaya/chopstick). Where v1 turns
speech into text before a language model reads it, here an audio language model listens to
your voice directly, and the reply is spoken in the same Phonon voices as v1.

## The Chopstick models

| | Chopstick v1 | Chopstick v1 Large |
|---|---|---|
| How it listens | Moonshine Tiny turns speech into text | LFM3-Audio 2B hears the speech directly |
| What writes the reply | LFM2.5 1.2B | LFM3-Audio 2B |
| What speaks it | Phonon 31m, 42 English voices | Phonon 31m, 42 English voices |
| Size | 852 MB | 1.4 GB |
| Runs on | Python, iOS, Android, and in the browser | Python on a computer |
| Languages | English | English conversation; recognition, translation and its own voice in 19 languages |
| Also does | | Tool calling, questions about a recording, reasoning before an answer |
| First audio after a question, Apple M1 Max | 560–830 ms | about 840 ms |
| Code | [GiddyNaya/chopstick](https://github.com/GiddyNaya/chopstick) | [GiddyNaya/chopstick-large](https://github.com/GiddyNaya/chopstick-large) |
| Weights | [giddynaya/Chopstick-v1](https://huggingface.co/giddynaya/Chopstick-v1) | [giddynaya/Chopstick-v1-Large](https://huggingface.co/giddynaya/Chopstick-v1-Large) |

| Stage | Network | Size |
|---|---|---|
| Listening and reasoning | Liquid AI LFM3-Audio 2B, Q4_K_M, with its audio encoder and codec | 1272 MB |
| Text → speech | Gradium Phonon 31m, q8, with 42 English voices | 75 MB |
| Turn-taking | Moonshine Tiny (streaming), 8-bit, and Chopstick's adaptive turn rules | 45 MB |

About 1.4 GB in all. Moonshine is not in the path of the reply: it only tells when you have
started and stopped talking, and its text is what the demo shows as "what was heard".

**Status: experimental.** It runs from Python on a computer. There is no phone port yet,
and it has been tested on one machine, an Apple M1 Max.

## Run it

It needs llama.cpp's server (`llama-server`, b11960 or later) to run LFM3-Audio. Build it
from [llama.cpp](https://github.com/ggml-org/llama.cpp), or install a package of it:

```bash
brew install llama.cpp
```

It was tested with a build from source; a packaged one has to be recent enough to know
LFM3-Audio.

```bash
pip install "chopstick-large[web] @ git+https://github.com/GiddyNaya/chopstick-large"
```

```bash
chopstick-large-web
```

Open http://127.0.0.1:8010 and press "Start call". The first start downloads the weights
(1.4 GB) from
[huggingface.co/giddynaya/Chopstick-v1-Large](https://huggingface.co/giddynaya/Chopstick-v1-Large).
From a checkout, `python scripts/build_model.py` fetches them into the folder instead. If `llama-server` is
somewhere else, set `CHOPSTICK_LLAMA_SERVER` to its path.

## Use from Python

```python
from chopstick_large import ChopstickLarge, read_wav

model = ChopstickLarge.from_pretrained()

# One spoken question in, one spoken reply out.
audio, rate = read_wav("question.wav")
out = model.generate(audio, rate)
out.audio, out.sample_rate, out.text

# Live, full duplex, with interruption: the same interface as Chopstick v1.
with model.stream(voice="Brooklyn") as stream:
    stream.send(chunk, 16000)          # from your capture thread
    for event in stream:               # "audio", "text", "user", "interrupted", "done"
        ...
```

## Everything LFM3-Audio can do

| | Call |
|---|---|
| Spoken conversation, Phonon voice | `model.generate(...)`, `model.stream(voice="Zoey")` |
| Spoken conversation, the model's own voice | `model.stream(voice="lfm3")` |
| Speech recognition, 19 languages | `model.transcribe(audio, rate, "fr")`; no language = detect |
| Speech translation | `model.translate(audio, rate, "fr", "en")` |
| Questions about a recording | `model.ask(audio, rate, "Is the speaker calm or upset?")` |
| Text to speech, English, 42 voices | `model.speak("Hello", voice="Harper")` |
| Text to speech, other languages | `model.speak("Bonjour", voice="male", language="fr")` |
| Written chat | `model.chat("What is twelve plus nineteen?")` |
| Reasoning before the answer | `thinking=True` on `generate`, `chat` and `ask`, or `llm.thinking` in `config.json` |
| Tool calling | `model.add_tool(get_weather)`, then just talk; see below |

A tool is a Python function. The model decides when to call it, in a live conversation too,
and puts the result in its own words:

```python
def get_weather(city: str) -> dict:
    """The weather in a city right now."""
    return {"temperature_c": 31, "sky": "sunny"}

model.add_tool(get_weather)
```

The languages are Arabic, Chinese, Danish, Dutch, English (American and British), Finnish,
French, German, Greek, Hebrew, Italian, Japanese, Korean, Polish, Portuguese, Spanish,
Swedish and Turkish.

## How it works

LFM3-Audio answers a spoken question in speech of its own by default. Chopstick v1 Large
asks it for text instead, by ruling out the tokens with which it switches to speech (and, in
conversation, the one that starts a round of reasoning), and gives that text to Phonon
sentence by sentence as it is written. Each turn is kept in the conversation as audio, not
as a transcript, so nothing a recognizer misheard is carried forward.

llama.cpp's server runs the model as a child process on a local port, because LFM3-Audio
needs llama.cpp's audio support, which its Python binding does not have yet. The server
keeps the conversation in its cache, so each turn only reads the new audio. It is started
and stopped with the model.

The package stands on its own. Its turn-taking, streaming engine and web demo are the same
code as in Chopstick v1, copied here so that neither repository depends on the other.

## Speed

Apple M1 Max. "First audio" is measured from the moment the user stops talking, in the live
scenario test (`python tests/scenarios.py`).

| | Model on GPU (Metal) | Model on CPU, 4 threads |
|---|---|---|
| Live stream, first audio, median | 840 ms | 1140 ms |
| Live stream, first audio, worst | 1170 ms | 2340 ms |
| `generate()` on a recorded question, first audio | 315–760 ms | 640–1005 ms |
| Recognition of a 2.6 s question | 270 ms | 640 ms |
| Writing speed | about 125 tokens/s | not measured |

About 250–600 ms of the live wait is the turn detector making sure speech has stopped.

On a phone the picture is different. On a realme C75 (MediaTek MT6769) LFM3-Audio produced
speech of its own at 0.21 times real time. Writing text for Phonon is lighter work than
that, but it has not been measured on a phone.

## Tests

```bash
python tests/test_logic.py    # turn rules and speech chunking, no networks needed
```

```bash
python tests/features.py      # every feature once, with the real networks
```

```bash
python tests/scenarios.py     # a live conversation with pauses and an interruption
```

Both take `--cpu`.

## Limitations

- Turn-taking uses an English recognizer. Speech in other languages is still heard by the
  model, but the pauses are judged less well and the on-screen text of what you said is wrong.
- Phonon speaks English. A conversation in another language needs `voice="lfm3"`.
- Replies can run longer than Chopstick v1's, and sums are sometimes written with symbols.
- No phone port, no in-browser build.

## Licenses

The code in this repository is under the [MIT License](LICENSE).

The model weights are separate and each bundled network keeps its own license; see
[NOTICE](NOTICE). LFM3-Audio: LFM Open License v1.0, which allows commercial use only to
those with annual revenue under 10 million US dollars; above that a commercial license from
Liquid AI is needed. Phonon 31m and its voices: Apache 2.0. Moonshine: MIT.
