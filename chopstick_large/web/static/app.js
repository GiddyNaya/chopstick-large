// Chopstick v1 Large web demo: microphone -> WebSocket -> model -> WebSocket -> speakers.

const $ = (id) => document.getElementById(id);

// A browser can pair this script with a page it cached from an older version of the
// demo. That page lacks elements this script needs: fetch the current one and reload.
if (!$("mode") || !$("hangup") || !$("context")) {
  fetch(location.href, { cache: "reload" }).finally(() => location.reload());
  throw new Error("Reloading: the cached page was out of date.");
}
const el = {
  status: $("status"),
  mic: $("mic"),
  hint: $("hint"),
  caption: $("caption"),
  log: $("log"),
  compose: $("compose"),
  text: $("text"),
  send: $("send"),
  bargein: $("bargein"),
  voice: $("voice"),
  stop: $("stop"),
  reset: $("reset"),
  mode: $("mode"),
  said: $("said"),
  timer: $("timer"),
  call: $("call"),
  mute: $("mute"),
  hangup: $("hangup"),
  context: $("context"),
};

// How much of the language model's context window the conversation fills.
function showContext(used) {
  const percent = used ? Math.max(1, Math.min(100, Math.round((used.tokens / used.limit) * 100))) : 0;
  el.context.textContent = `Context ${percent}%`;
  el.context.dataset.full = String(percent >= 80);
}

// Two screens over one conversation. "live" is hands-free, like a call: a large
// orb that shows who is talking and the last thing said. "chat" adds the written
// conversation and the text box. The choice is remembered.
let mode = "live";
try {
  mode = localStorage.getItem("chopstick-large-mode") || "live";
} catch {}

function setMode(next) {
  mode = next === "chat" ? "chat" : "live";
  document.body.classList.toggle("live", mode === "live");
  el.mode.textContent = mode === "live" ? "Chat" : "Live";
  el.mode.title = mode === "live" ? "Show the written conversation" : "Back to the hands-free screen";
  try {
    localStorage.setItem("chopstick-large-mode", mode);
  } catch {}
  if (mode === "chat") scrollDown();
}

const LABELS = {
  connecting: "Connecting",
  ready: "Ready",
  listening: "Listening",
  hearing: "Hearing you",
  thinking: "Thinking",
  speaking: "Speaking",
  error: "Disconnected",
};

let socket = null;
let outputRate = 24000;
let micOn = false;
let replying = false; // between the end of your turn and the end of the reply
let hearing = false;
let reply = null; // the model's bubble in progress
let endedBy = ""; // why the server closed the conversation, if it said

// The model's bubble shows typing dots for this long before its text appears.
const TYPING_MS = 1500;

// ------------------------------------------------------------- playback

let player = null; // AudioContext for the reply
let playhead = 0;
const scheduled = new Set();

function ensurePlayer() {
  if (!player) player = new AudioContext();
  if (player.state === "suspended") player.resume();
}

function playChunk(samples) {
  ensurePlayer();
  const buffer = player.createBuffer(1, samples.length, outputRate);
  buffer.copyToChannel(samples, 0);
  const source = player.createBufferSource();
  source.buffer = buffer;
  source.connect(player.destination);
  const at = Math.max(player.currentTime + 0.03, playhead);
  source.start(at);
  playhead = at + buffer.duration;
  scheduled.add(source);
  source.onended = () => {
    scheduled.delete(source);
    render();
  };
  render();
}

function dropAudio() {
  for (const source of scheduled) {
    source.onended = null;
    try {
      source.stop();
    } catch {}
  }
  scheduled.clear();
  playhead = 0;
  render();
}

const isSpeaking = () => scheduled.size > 0;

// ----------------------------------------------------------- microphone

let capture = null; // { context, media }

async function startMic() {
  const media = await navigator.mediaDevices.getUserMedia({
    // The browser's echo canceller removes the model's own voice from the
    // microphone, which is what makes interrupting it on speakers possible.
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  const context = new AudioContext({ sampleRate: 16000 });
  await context.audioWorklet.addModule("/static/capture.js");
  const node = new AudioWorkletNode(context, "capture");
  node.port.onmessage = (message) => onMicBlock(message.data);
  context.createMediaStreamSource(media).connect(node);
  const mute = context.createGain(); // keeps the graph running without playing the mic back
  mute.gain.value = 0;
  node.connect(mute).connect(context.destination);
  capture = { context, media };
}

function stopMic() {
  if (!capture) return;
  capture.media.getTracks().forEach((track) => track.stop());
  capture.context.close();
  capture = null;
  document.documentElement.style.setProperty("--level", 0);
}

function onMicBlock(block) {
  let sum = 0;
  for (let i = 0; i < block.length; i++) sum += block[i] * block[i];
  const level = Math.min(1, Math.sqrt(sum / block.length) * 8);
  document.documentElement.style.setProperty("--level", level.toFixed(2));

  if (!socket || socket.readyState !== WebSocket.OPEN) return;
  // With interrupting switched off, the model hears silence while it talks.
  const deaf = muted || (!el.bargein.checked && (replying || isSpeaking()));
  socket.send(deaf ? new Float32Array(block.length) : block);
}

// --------------------------------------------------------------- socket

function connect() {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  socket = new WebSocket(`${scheme}://${location.host}/ws`);
  socket.binaryType = "arraybuffer";
  socket.onmessage = (message) => {
    if (message.data instanceof ArrayBuffer) playChunk(new Float32Array(message.data));
    else onEvent(JSON.parse(message.data));
  };
  socket.onclose = () => {
    setEnabled(false);
    stopMic();
    dropAudio();
    micOn = false;
    clearInterval(ticker);
    document.body.dataset.call = "off";
    el.mic.setAttribute("aria-pressed", "false");
    el.status.dataset.state = "error";
    el.status.textContent = LABELS.error;
    el.hint.textContent = endedBy || "Connection lost. Reload the page to reconnect.";
  };
}

function onEvent(event) {
  switch (event.type) {
    case "ready":
      outputRate = event.output_sample_rate;
      listVoices(event.voices || [], event.voice || "");
      $("voices-link").hidden = !event.voices_page; // sample clips exist only in a source checkout
      setEnabled(true);
      el.hint.textContent = "Start a call and just talk.";
      if (event.notice) el.hint.textContent += " " + event.notice;
      break;
    case "closed":
      // The server ended the conversation (demo slots full, or a time limit).
      endedBy = event.text;
      break;
    case "speech_start":
      hearing = true;
      break;
    case "partial":
      el.caption.textContent = event.text;
      el.said.textContent = "";
      break;
    case "user":
      hearing = false;
      replying = true;
      el.caption.textContent = "";
      el.said.textContent = "";
      addTurn("user", event.text);
      reply = startReply();
      break;
    case "text":
      if (!reply) reply = startReply();
      reply.text += event.text;
      paint(reply);
      break;
    case "interrupted":
      dropAudio();
      break;
    case "done": {
      if (event.context) showContext(event.context);
      replying = false;
      hearing = false;
      if (!event.text) {
        // Cut off before anything was heard: your words carry into your next turn.
        if (reply) discard(reply);
      } else if (reply) {
        reply.text = event.text; // what was actually heard
        const first = event.timings_ms?.first_audio;
        const parts = [];
        if (first != null) parts.push(`first audio ${first} ms after you stopped`);
        if (event.interrupted) parts.push("interrupted");
        reply.meta = parts.join(" · ");
        paint(reply);
      }
      reply = null;
      break;
    }
  }
  render();
}

// ------------------------------------------------------------------- UI

function addTurn(who, text) {
  const turn = document.createElement("div");
  turn.className = `turn ${who}`;
  turn.append(document.createTextNode(text));
  if (who === "model") {
    const meta = document.createElement("span");
    meta.className = "meta";
    turn.append(meta);
  }
  el.log.append(turn);
  scrollDown();
  return turn;
}

// A model bubble that shows typing dots first. Text that arrives in the
// meantime is held back and appears all at once when the dots go.
function startReply() {
  const turn = addTurn("model", "");
  const dots = document.createElement("span");
  dots.className = "typing";
  dots.setAttribute("role", "img");
  dots.setAttribute("aria-label", "Typing");
  dots.append(document.createElement("i"), document.createElement("i"), document.createElement("i"));
  turn.prepend(dots);
  const bubble = { turn, text: "", meta: "", revealed: false };
  bubble.timer = setTimeout(() => {
    dots.remove();
    bubble.revealed = true;
    paint(bubble);
  }, TYPING_MS);
  return bubble;
}

function paint(bubble) {
  if (!bubble.revealed) return;
  bubble.turn.firstChild.textContent = bubble.text;
  bubble.turn.lastChild.textContent = bubble.meta;
  if (bubble === reply) el.said.textContent = bubble.text.trim(); // the live screen's caption
  if (mode === "chat") scrollDown();
}

function discard(bubble) {
  clearTimeout(bubble.timer);
  bubble.turn.remove();
}

function scrollDown() {
  window.scrollTo({ top: document.body.scrollHeight });
}

function setEnabled(on) {
  for (const control of [el.mic, el.call, el.text, el.send, el.reset, el.voice]) control.disabled = !on;
}

const GROUPS = {
  "en-us": "American",
  "en-gb": "British",
  characters: "Characters",
};

function listVoices(voices, current) {
  const groups = new Map();
  for (const voice of voices) {
    const label = GROUPS[voice.locale] || voice.locale;
    if (!groups.has(label)) {
      const group = document.createElement("optgroup");
      group.label = label;
      groups.set(label, group);
    }
    const option = document.createElement("option");
    option.value = voice.name;
    option.textContent = voice.gender ? `${voice.name} (${voice.gender})` : voice.name;
    option.title = voice.description || "";
    groups.get(label).append(option);
  }
  // "Default" is the model's unnamed voice: offered only when the demo starts in it.
  const named = voices.some((voice) => voice.name === current);
  el.voice.replaceChildren(...(named ? [] : [el.voice.firstElementChild]), ...groups.values());
  el.voice.value = named ? current : "";

  // The speaker chosen last time, if this model still has it.
  let saved = null;
  try {
    saved = localStorage.getItem("chopstick-large-voice");
  } catch {}
  if (saved && saved !== el.voice.value && voices.some((voice) => voice.name === saved)) {
    el.voice.value = saved;
    socket.send(JSON.stringify({ type: "voice", name: saved }));
  }
}

el.voice.addEventListener("change", () => {
  socket.send(JSON.stringify({ type: "voice", name: el.voice.value }));
  try {
    localStorage.setItem("chopstick-large-voice", el.voice.value);
  } catch {}
});

function render() {
  if (!socket || socket.readyState !== WebSocket.OPEN) return;
  let state = "ready";
  if (isSpeaking()) state = "speaking";
  else if (replying) state = "thinking";
  else if (hearing && micOn) state = "hearing";
  else if (micOn) state = "listening";
  el.status.dataset.state = state;
  el.status.textContent = LABELS[state];
  document.body.dataset.state = state; // drives the orb on the live screen
  document.body.dataset.call = micOn ? "on" : "off";
  document.body.dataset.muted = String(muted);
  el.mute.textContent = muted ? "Unmute" : "Mute";
  el.mute.setAttribute("aria-pressed", String(muted));
  el.stop.disabled = !(replying || isSpeaking());
}

// ----------------------------------------------------------------- calls
//
// A call is the microphone being open. Starting one opens it and you just talk;
// ending one closes it, stops the reply and forgets the conversation. On the live
// screen this is all there is; on the chat screen the microphone button starts a
// call or pauses listening without ending the conversation.

let muted = false;
let callStarted = 0;
let ticker = null;

const clock = (ms) => {
  const s = Math.floor(ms / 1000);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
};

async function startCall() {
  ensurePlayer(); // browsers only allow audio to start from a click
  try {
    await startMic();
  } catch (error) {
    el.hint.textContent =
      error.name === "NotAllowedError"
        ? "Microphone access was blocked. Allow it for this page, or switch to Chat and type."
        : `Could not open the microphone (${error.message}). Switch to Chat to type.`;
    return;
  }
  micOn = true;
  muted = false;
  callStarted = Date.now();
  el.timer.textContent = "0:00";
  clearInterval(ticker);
  ticker = setInterval(() => (el.timer.textContent = clock(Date.now() - callStarted)), 1000);
  el.hint.textContent = "You're in a call. Just talk; it answers when you pause, and you can talk over it.";
  el.mic.setAttribute("aria-pressed", "true");
  // A new conversation: the model speaks first.
  if (!el.log.childElementCount) socket.send(JSON.stringify({ type: "greet" }));
  render();
}

function closeMic() {
  stopMic();
  micOn = false;
  muted = false;
  clearInterval(ticker);
  el.mic.setAttribute("aria-pressed", "false");
}

function forget() {
  dropAudio();
  socket.send(JSON.stringify({ type: "reset" }));
  if (reply) discard(reply);
  el.log.replaceChildren();
  el.caption.textContent = "";
  el.said.textContent = "";
  showContext(null);
  replying = false;
  hearing = false;
  reply = null;
}

// Hang up: stop listening, stop talking, forget the conversation.
function endCall() {
  const lasted = callStarted ? clock(Date.now() - callStarted) : "";
  closeMic();
  forget();
  el.timer.textContent = "";
  el.hint.textContent = lasted ? `Call ended after ${lasted}. Start another whenever you like.` : "Call ended.";
  render();
}

el.call.addEventListener("click", startCall);
el.hangup.addEventListener("click", endCall);
el.mute.addEventListener("click", () => {
  muted = !muted;
  el.hint.textContent = muted ? "You're muted. It can't hear you." : "You're in a call. Just talk.";
  render();
});

// The circle: starts a call, then mutes and unmutes. On the chat screen it is the
// microphone button: it pauses listening and keeps the conversation.
el.mic.addEventListener("click", async () => {
  if (!micOn) return startCall();
  if (mode === "live") return el.mute.click();
  closeMic();
  el.timer.textContent = "";
  el.hint.textContent = "Microphone off. Click to talk again.";
  render();
});

el.compose.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = el.text.value.trim();
  if (!text) return;
  ensurePlayer();
  dropAudio();
  socket.send(JSON.stringify({ type: "text", text }));
  el.text.value = "";
});

el.stop.addEventListener("click", () => {
  dropAudio();
  socket.send(JSON.stringify({ type: "interrupt" }));
});

el.reset.addEventListener("click", () => {
  forget();
  render();
});

el.mode.addEventListener("click", () => setMode(mode === "live" ? "chat" : "live"));
setMode(mode);

connect();
