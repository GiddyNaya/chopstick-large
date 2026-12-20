"""Chopstick v1 Large web demo: talk to the model from a browser.

    pip install "chopstick-large[web] @ git+https://github.com/GiddyNaya/chopstick-large"
    chopstick-large-web             # or: python -m chopstick_large.web
    # then open http://127.0.0.1:8010

The browser streams microphone audio to /ws and plays what comes back.

  browser -> server   binary: float32 mono PCM at 16 kHz
                      text:   {"type": "text", "text": "..."} | {"type": "interrupt"} | {"type": "reset"}
                              | {"type": "greet"}  (the model opens the conversation)
                              | {"type": "voice", "name": "Zoey"}
  server -> browser   binary: float32 mono PCM at the model's output rate (reply audio)
                      text:   {"type": "ready" | "speech_start" | "partial" | "user" | "text"
                                       | "interrupted" | "done" | "closed", ...}

Every connection is its own conversation. They all share one loaded model, so
there is no fixed limit: the recognizer and the voice run in parallel, and the
language model writes one reply at a time, so replies that start in the same
instant queue for a fraction of a second.

By default the server listens on localhost only and has no limits; it has no
authentication. For a shared, public deployment, set these in the environment:

    CHOPSTICK_HOST=0.0.0.0        listen on all interfaces
    CHOPSTICK_PORT=7860
    CHOPSTICK_MAX_SESSIONS=4      refuse further conversations beyond this many at once
    CHOPSTICK_SESSION_SECONDS=300 end each conversation after this long
    CHOPSTICK_THREADS=2           CPU threads for the language model and the voice
    CHOPSTICK_NOTICE="..."        a line shown on the page, e.g. about shared hardware
    CHOPSTICK_VOICE=Brooklyn      the voice a conversation starts in ("" = the model's own)
    CHOPSTICK_PATIENCE=1.0        seconds added to every wait before replying (0 = the
                                  model's own timing, which answers a question at once)
    CHOPSTICK_BARGE_LEVEL=0.03    stop a reply on sound alone, at this microphone level (0 = only
                                  on recognized words); needs the browser's echo canceller
    CHOPSTICK_PROMPT="..."        instructions for the model, in place of its own
    CHOPSTICK_RECORD=folder       save each conversation's reply audio and events there, with
                                  times (for making demo recordings)
    CHOPSTICK_GREETING="..."      what the model says when a call starts ("" = nothing;
                                  unset = one of several at random); {name} becomes
                                  the speaker's name
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import queue
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .. import ChopstickLarge as Chopstick
from .. import Event

REPO = Path(__file__).resolve().parent.parent.parent  # the source checkout, when run from one
STATIC = Path(__file__).resolve().parent / "static"

INPUT_RATE = 16_000
HOST = os.environ.get("CHOPSTICK_HOST", "127.0.0.1")
PORT = int(os.environ.get("CHOPSTICK_PORT", "8010"))
MAX_SESSIONS = int(os.environ.get("CHOPSTICK_MAX_SESSIONS", "0"))  # 0 = no limit
SESSION_SECONDS = float(os.environ.get("CHOPSTICK_SESSION_SECONDS", "0"))  # 0 = no limit
THREADS = int(os.environ.get("CHOPSTICK_THREADS", "0"))  # 0 = the model's own setting
NOTICE = os.environ.get("CHOPSTICK_NOTICE", "")
VOICE = os.environ.get("CHOPSTICK_VOICE", "Brooklyn")
RECORD = os.environ.get("CHOPSTICK_RECORD", "")
BARGE_LEVEL = float(os.environ.get("CHOPSTICK_BARGE_LEVEL", "0"))
PROMPT = os.environ.get("CHOPSTICK_PROMPT", "")
PATIENCE = float(os.environ.get("CHOPSTICK_PATIENCE", "1.0"))  # seconds
# {name} is the speaker in use ("Chopstick" for the model's unnamed voice).
GREETINGS = [
    "Hi, I'm {name}. What would you like to talk about?",
    "Hello, {name} here. What's on your mind?",
    "Hey there, this is {name}. How can I help you today?",
    "Hi, it's {name}. What can I do for you?",
    "Hello! I'm {name}. What are we talking about today?",
    "Hey, {name} speaking. What would you like to know?",
    "Hi there, I'm {name}. Ask me anything.",
    "Good to hear from you. I'm {name}. What's up?",
]
GREETING = os.environ.get("CHOPSTICK_GREETING")  # unset = one of GREETINGS at random
MAX_TEXT = 500  # characters accepted from the typed box
state: dict = {"model": None, "sessions": 0}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading Chopstick v1 Large…", flush=True)
    overrides = {"llm__n_threads": THREADS, "tts__n_threads": THREADS} if THREADS else {}
    if PROMPT:
        # A role for the model to play; its own facts stay out of it.
        overrides |= {"llm__system_prompt": PROMPT, "llm__about": ""}
    state["model"] = model = await asyncio.to_thread(lambda: Chopstick.from_pretrained(**overrides))
    # In a call people pause between sentences, and after a question that was not their last
    # word. The model's own timing answers a question at once and a finished sentence after
    # 0.6 s of silence, which on a fast computer cuts in on those pauses. The demo waits
    # longer in every case; phones are slow enough to keep the model's timing.
    turn = model.config.turn
    turn.barge_in_level = BARGE_LEVEL
    turn.hold_question += PATIENCE * 0.7
    turn.hold_complete += PATIENCE
    turn.hold_neutral += PATIENCE
    turn.hold_incomplete += PATIENCE * 0.7
    print(
        f"waits before replying: question {turn.hold_question:.2f} s, sentence {turn.hold_complete:.2f} s, "
        f"unclear {turn.hold_neutral:.2f} s, unfinished {turn.hold_incomplete:.2f} s",
        flush=True,
    )
    print("Ready:", {k: round(v, 2) for k, v in state["model"].load_times.items()}, flush=True)
    yield
    state["model"].close()


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
# A page of every voice with a sample clip (made by scripts/make_voice_samples.py).
VOICE_SAMPLES = REPO / "samples" / "voices"
if VOICE_SAMPLES.is_dir():
    app.mount("/voices", StaticFiles(directory=VOICE_SAMPLES, html=True), name="voices")


@app.get("/")
async def index() -> FileResponse:
    # Always revalidated, so an updated demo is not hidden behind a cached page.
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


@app.websocket("/ws")
async def conversation(ws: WebSocket) -> None:
    await ws.accept()
    if MAX_SESSIONS and state["sessions"] >= MAX_SESSIONS:
        await ws.send_json(
            {"type": "closed", "text": "All demo slots are in use right now. Try again in a minute."}
        )
        await ws.close()
        return
    state["sessions"] += 1
    print(f"conversation opened ({state['sessions']} active)", flush=True)
    model: Chopstick = state["model"]
    loop = asyncio.get_running_loop()
    outbox: asyncio.Queue[Event] = asyncio.Queue()
    voice = VOICE if VOICE in model.voices else None  # None = the model's own default
    stream = model.stream(
        on_event=lambda e: loop.call_soon_threadsafe(outbox.put_nowait, e), voice=voice
    )

    # Speech recognition runs inside send(), so it gets its own thread.
    mic: queue.Queue[np.ndarray | None] = queue.Queue()

    def listen() -> None:
        while (pcm := mic.get()) is not None:
            stream.send(pcm, INPUT_RATE)

    listener = threading.Thread(target=listen, name="web-mic", daemon=True)
    listener.start()

    tape = None
    if RECORD:
        # What was sent and when: audio as raw float32 with an index of (time, samples), and
        # every other event as a line of JSON. Enough to rebuild what the browser played.
        os.makedirs(RECORD, exist_ok=True)
        stamp = time.strftime("%H%M%S")
        tape = (
            open(os.path.join(RECORD, f"web-{stamp}.f32"), "wb"),
            open(os.path.join(RECORD, f"web-{stamp}.jsonl"), "w"),
        )

    async def deliver() -> None:
        while True:
            event = await outbox.get()
            if tape:
                note = {"t": time.time(), "kind": event.kind}
                if event.kind == "audio":
                    tape[0].write(event.audio.astype("<f4").tobytes())
                    note["samples"] = len(event.audio)
                else:
                    note |= {"text": event.text, **event.data}
                tape[1].write(json.dumps(note) + "\n")
                tape[1].flush()
            if event.kind == "audio":
                await ws.send_bytes(event.audio.astype("<f4").tobytes())
            else:
                if event.kind == "user":
                    print(f"heard: {event.text!r}", flush=True)  # for tuning the waits
                elif event.kind == "done":
                    print(f"  replied after {event.data.get('timings_ms')}", flush=True)
                await ws.send_json({"type": event.kind, "text": event.text, **event.data})

    sender = asyncio.create_task(deliver())
    try:
        await ws.send_json(
            {
                "type": "ready",
                "input_sample_rate": INPUT_RATE,
                "output_sample_rate": model.output_sample_rate,
                "voices": model.voice_info(),
                "voice": voice or "",
                "notice": NOTICE,
                "voices_page": VOICE_SAMPLES.is_dir(),
            }
        )
        started = loop.time()
        while True:
            if SESSION_SECONDS:
                left = SESSION_SECONDS - (loop.time() - started)
                try:
                    message = await asyncio.wait_for(ws.receive(), timeout=max(left, 0.01))
                except asyncio.TimeoutError:
                    limit = (
                        f"{round(SESSION_SECONDS / 60)} minutes"
                        if SESSION_SECONDS >= 120
                        else f"{round(SESSION_SECONDS)} seconds"
                    )
                    await ws.send_json(
                        {
                            "type": "closed",
                            "text": f"This shared demo ends each conversation after {limit}. "
                            "Reload the page to start another.",
                        }
                    )
                    break
            else:
                message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("bytes") is not None:
                block = np.frombuffer(message["bytes"], dtype="<f4")
                if tape and len(block):
                    # the microphone's level, for setting CHOPSTICK_BARGE_LEVEL
                    level = float(np.sqrt(np.mean(np.square(block, dtype=np.float64))))
                    tape[1].write(json.dumps({"t": time.time(), "kind": "mic", "rms": round(level, 5), "n": len(block)}) + "\n")
                mic.put(block)
            elif message.get("text"):
                command = json.loads(message["text"])
                if command.get("type") == "text" and command.get("text", "").strip():
                    stream.send_text(command["text"].strip()[:MAX_TEXT])
                elif command.get("type") == "greet":
                    greeting = random.choice(GREETINGS) if GREETING is None else GREETING
                    if greeting:
                        stream.say(greeting.replace("{name}", stream.voice or "Chopstick"))
                elif command.get("type") == "interrupt":
                    stream.interrupt()
                elif command.get("type") == "reset":
                    stream.reset()
                elif command.get("type") == "voice":
                    name = command.get("name") or None
                    if name is None or name in model.voices:
                        stream.voice = name
    except (WebSocketDisconnect, RuntimeError):
        pass  # the tab went away
    finally:
        sender.cancel()
        if tape:
            tape[0].close()
            tape[1].close()
        mic.put(None)
        await asyncio.to_thread(listener.join)
        await asyncio.to_thread(stream.close)
        state["sessions"] -= 1
        print(f"conversation closed ({state['sessions']} active)", flush=True)


def main() -> None:
    print(f"Chopstick v1 Large web demo: http://{'127.0.0.1' if HOST == '0.0.0.0' else HOST}:{PORT}", flush=True)
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
