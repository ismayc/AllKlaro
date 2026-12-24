const feed = document.getElementById("feed");
const hint = document.getElementById("hint");
const latestBtn = document.getElementById("latestBtn");

// The feed follows the newest text only while the reader is already there.
// Every token used to force it to the bottom, so scrolling up to reread a
// card was undone a moment later. Now a reader who has scrolled away stays
// put, and a button offers the way back.
const FOLLOW_SLACK_PX = 80;
let following = true;
function atLatest() {
  return feed.scrollHeight - feed.scrollTop - feed.clientHeight < FOLLOW_SLACK_PX;
}
function followFeed() {
  if (following) feed.scrollTop = feed.scrollHeight;
  else latestBtn.classList.remove("hidden");
}
feed.addEventListener("scroll", () => {
  following = atLatest();
  if (following) latestBtn.classList.add("hidden");
});
latestBtn.onclick = () => {
  following = true;
  latestBtn.classList.add("hidden");
  feed.scrollTop = feed.scrollHeight;
};
const micBtn = document.getElementById("micBtn");
const micLabel = document.getElementById("micLabel");
const modeSel = document.getElementById("mode");
const flavorSel = document.getElementById("deFlavor");
const esFlavorSel = document.getElementById("esFlavor");
const addressSel = document.getElementById("address");
const deviceSel = document.getElementById("device");
const modelSel = document.getElementById("model");
const draftSel = document.getElementById("draftModel");
const secondSel = document.getElementById("secondPass");
const cardsSel = document.getElementById("cards");
const claudeSlow = document.getElementById("claudeSlow");
const claudeSlowChk = document.getElementById("claudeSlowChk");
const engineChip = document.getElementById("engine");
const fontSize = document.getElementById("fontSize");
const speakChk = document.getElementById("speakChk");
const focusChk = document.getElementById("focusChk");
const statsChk = document.getElementById("statsChk");
const gistChk = document.getElementById("gistChk");
const speakersChk = document.getElementById("speakersChk");
const namesChk = document.getElementById("namesChk");
const gistPanel = document.getElementById("gist");
const gistText = document.getElementById("gistText");
const gistToggle = document.getElementById("gistToggle");
const recapBtn = document.getElementById("recapBtn");
const recapPanel = document.getElementById("recap");
const recapHeard = document.getElementById("recapHeard");
const recapText = document.getElementById("recapText");
const recapClose = document.getElementById("recapClose");
const pipeline = document.getElementById("pipeline");
const pauseSlider = document.getElementById("pause");
const pauseVal = document.getElementById("pauseVal");
let pauseChosen = false;   // true once the user has picked a pause value
const exportBtn = document.getElementById("exportBtn");
const ankiBtn = document.getElementById("ankiBtn");
const clearBtn = document.getElementById("clearBtn");
const summarizeBtn = document.getElementById("summarizeBtn");
const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
const meterFill = document.getElementById("meterFill");
const partialBar = document.getElementById("partialBar");
const partialText = document.getElementById("partialText");
const partialTr = document.getElementById("partialTr");
const earlySel = document.getElementById("early");
const bigText = document.getElementById("bigText");
const controls = document.getElementById("controls");
const controlsBtn = document.getElementById("controlsBtn");
const aboutBtn = document.getElementById("aboutBtn");
const aboutBox = document.getElementById("about");
const aboutClose = document.getElementById("aboutClose");
const lookupBox = document.getElementById("lookup");
const lookupWord = document.getElementById("lookupWord");
const lookupBody = document.getElementById("lookupBody");
const lookupSpeak = document.getElementById("lookupSpeak");
const lookupClose = document.getElementById("lookupClose");
const pinBtn = document.getElementById("pinBtn");

let ws = null, audioCtx = null;
let streams = [], workletNodes = [];
let running = false, callMode = false, muted = false;
let wakeLock = null, reconnectDelay = 500;
let lastSummary = "";
const cards = new Map(); // utterance id -> card state
// es-MX: Chester's Spanish-speaking contacts are Latin American.
const TTS_LANG = { de: "de-DE", en: "en-US", es: "es-MX" };
const LANG_NAMES = { de: "German", en: "English", es: "Spanish" };
// Matches server.py's UNSURE_BELOW: under this the detector was close to a
// coin flip, and the chip says so rather than looking decided.
const UNSURE_BELOW = 0.75;
let pinnedSource = ""; // "" = detect the typed language; else force it

// ------------------------------------------------------------------- settings

const CFG_KEY = "translator-settings";
function loadSettings() {
  try { return JSON.parse(localStorage.getItem(CFG_KEY)) || {}; }
  catch { return {}; }
}
function saveSettings() {
  localStorage.setItem(CFG_KEY, JSON.stringify({
    mode: modeSel.value,
    deFlavor: flavorSel.value,
    esFlavor: esFlavorSel.value,
    address: addressSel.value,
    model: modelSel.value,
    draft: draftSel.value,
    secondPass: secondSel.value,
    cards: cardsSel.value,
    early: earlySel.value,
    claudeSlow: claudeSlowChk.checked,
    deviceLabel: deviceSel.selectedOptions[0]?.textContent || "",
    fontSize: fontSize.value,
    speak: speakChk.checked,
    focus: focusChk.checked,
    stats: statsChk.checked,
    gist: gistChk.checked,
    speakers: speakersChk.checked,
    names: namesChk.checked,
    gistCollapsed: gistPanel.classList.contains("collapsed"),
    pause: pauseSlider.value,
    pauseSet: pauseChosen,
    pinnedSource,
    controlsHidden: controls.classList.contains("hidden"),
  }));
}
const saved = loadSettings();
if (saved.fontSize) fontSize.value = saved.fontSize;
if (saved.speak) speakChk.checked = true;
if (saved.focus) { focusChk.checked = true; feed.classList.add("focus"); }
if (saved.stats) { statsChk.checked = true; pipeline.classList.remove("hidden"); }
// Defaults on, so an absent key is not "off" the way it is for the others.
if (saved.gist === false) gistChk.checked = false;
if (saved.claudeSlow === false) claudeSlowChk.checked = false;
if (saved.secondPass === "off") secondSel.value = "off";
if (saved.cards === "paragraph") cardsSel.value = "paragraph";
if (saved.early === "local") earlySel.value = "local";
if (saved.speakers) speakersChk.checked = true;
if (saved.names) namesChk.checked = speakersChk.checked = true;
if (saved.gistCollapsed) {
  gistPanel.classList.add("collapsed");
  gistToggle.setAttribute("aria-expanded", "false");
}
if (saved.mode && [...modeSel.options].some((o) => o.value === saved.mode)) {
  modeSel.value = saved.mode;
}
if (saved.deFlavor &&
    [...flavorSel.options].some((o) => o.value === saved.deFlavor)) {
  flavorSel.value = saved.deFlavor;
}
if (saved.esFlavor &&
    [...esFlavorSel.options].some((o) => o.value === saved.esFlavor)) {
  esFlavorSel.value = saved.esFlavor;
}
if (saved.address &&
    [...addressSel.options].some((o) => o.value === saved.address)) {
  addressSel.value = saved.address;
}
// The default pause went from 700 to 400 ms (2026-12-16: on the real hour
// recording, cards came about 0.3 s sooner with no judged quality loss). Old
// saves stored the slider on every save, touched or not, so a saved "700"
// says nothing about a choice; keep only a value the user actually picked.
const OLD_PAUSE_DEFAULT = "700";
function savedPause(s) {
  if (!s.pause || s.pauseSet === false) return null;   // untouched: follow the default
  if (s.pauseSet) return s.pause;
  return s.pause !== OLD_PAUSE_DEFAULT ? s.pause : null; // a save from before the flag
}
const keptPause = savedPause(saved);
if (keptPause) { pauseSlider.value = keptPause; pauseChosen = true; }
pauseVal.textContent = pauseSlider.value;
pauseSlider.oninput = () => { pauseVal.textContent = pauseSlider.value; };
pauseSlider.onchange = () => { pauseChosen = true; sendConfig(); saveSettings(); };

// Collapsible settings: hidden by default on phone-sized screens so the
// conversation gets the whole viewport; the gear button toggles.
function setControlsHidden(hidden) {
  controls.classList.toggle("hidden", hidden);
  controlsBtn.setAttribute("aria-expanded", String(!hidden));
}
setControlsHidden(saved.controlsHidden ??
                  window.matchMedia("(max-width: 640px)").matches);
controlsBtn.onclick = () => {
  setControlsHidden(!controls.classList.contains("hidden"));
  saveSettings();
};

// The About panel shows which deployed build this page is actually running,
// so a stale phone cache is diagnosable at a glance.
const buildV = new URL(document.querySelector('script[src*="app.js"]').src)
  .searchParams.get("v");
document.getElementById("buildStamp").textContent =
  /^\d+$/.test(buildV) ? new Date(buildV * 1000).toLocaleString() : "unversioned";

aboutBtn.onclick = () => aboutBox.classList.remove("hidden");
aboutClose.onclick = () => aboutBox.classList.add("hidden");
aboutBox.onclick = (e) => { // tap the backdrop (not the card) to dismiss
  if (e.target === aboutBox) aboutBox.classList.add("hidden");
};

function setStatus(cls, text) {
  statusDot.className = "dot" + (cls ? " " + cls : "");
  statusText.textContent = text;
}

fontSize.oninput = () => { feed.style.fontSize = fontSize.value + "px"; saveSettings(); };
feed.style.fontSize = fontSize.value + "px";
speakChk.onchange = saveSettings;
focusChk.onchange = () => {
  feed.classList.toggle("focus", focusChk.checked);
  clearPartial();
  saveSettings();
  feed.scrollTop = feed.scrollHeight;
};
statsChk.onchange = () => {
  pipeline.classList.toggle("hidden", !statsChk.checked);
  sendConfig();   // the server only pushes stats while the overlay is open
  saveSettings();
};
// The overlay floats over the feed and sometimes sits on the very card being
// read. A tap on the box dismisses it in place — no trip to settings — and
// goes through statsChk so the checkbox stays true to what is on screen, the
// server stops pushing stats, and the choice persists like any other setting.
pipeline.onclick = () => {
  statsChk.checked = false;
  statsChk.onchange();
};

// ------------------------------------------------------- pipeline overlay
//
// "It falls behind when nobody pauses" has several possible causes that feel
// identical from the outside: audio still buffering because no pause has come
// yet, a backlog of utterances, a Whisper thread with a queue on it, or
// partials being starved so the screen sits empty. Each gets its own number.
const pipeSpeech = document.getElementById("pipeSpeech");
const pipeFlight = document.getElementById("pipeFlight");
const pipeQueue = document.getElementById("pipeQueue");
const pipeSkipped = document.getElementById("pipeSkipped");
const pipeChunk = document.getElementById("pipeChunk");
const pipeLag = document.getElementById("pipeLag");

function showStats(s) {
  pipeSpeech.textContent = s.speech_sec.toFixed(1) + "s";
  // Buffering past the soft-max split means continuous speech: the words
  // already spoken cannot reach the screen until a micro-pause shows up.
  pipeSpeech.className = s.speech_sec >= 8 ? "hot" : s.speech_sec >= 4 ? "warm" : "";
  pipeFlight.textContent = s.in_flight;
  pipeFlight.className = s.in_flight > 1 ? "warm" : "";
  pipeQueue.textContent = s.whisper_queue;
  pipeQueue.className = s.whisper_queue > 1 ? "hot" : "";
  pipeSkipped.textContent = s.partials_skipped;
  pipeSkipped.className = s.partials_skipped > 2 ? "warm" : "";
  const last = s.last;
  if (!last) return;
  pipeChunk.textContent = `${last.chunk_sec}s ${last.split || "?"}`;
  pipeChunk.className = last.split === "soft_max" || last.split === "hard_max"
    ? "hot" : "";
  // The felt delay: the age of the chunk's FIRST word when its card landed.
  const felt = (last.first_word_lag_ms / 1000).toFixed(1);
  pipeLag.textContent = `${felt}s`;
  pipeLag.className = last.first_word_lag_ms >= 8000 ? "hot"
    : last.first_word_lag_ms >= 4000 ? "warm" : "";
}

// ----------------------------------------------------------- models & devices

// Models under ~4 GB (≈3B params) translate fast but paraphrase too freely
// to trust even as drafts; prefer the smallest model above this line.
const MIN_DRAFT_BYTES = 4e9;

function modelLabel(name, sizes) {
  const gb = (sizes?.[name] || 0) / 1e9;
  return gb ? `${name} · ${gb.toFixed(1).replace(/\.0$/, "")} GB` : name;
}

// Which (main, draft) pair to actually use, given what's saved and what's
// installed. Pure so it can be tested without a browser.
//
// The draft pass only helps if the draft is faster than the model it drafts
// for; a pairing where it isn't puts the big model on the critical path and
// leaves the small one cold. Saved settings can be inverted like that — hand
// picked, or from before the size-aware default below existed — and it is the
// most expensive mistake available here. Measured over a real 54-minute
// conversation: main qwen2.5:7b (4.7 GB) with a 19 GB draft gave a first-word
// lag p50 of 57 s, against 15 s for main gemma3:12b (8.1 GB) with a 4.7 GB
// draft. So an inverted pair is discarded rather than restored, main included
// — keeping the saved main would just re-pick a draft for the wrong model.
function resolvePair(saved, models, sizes, def) {
  const size = (m) => (sizes?.[m] || 0);
  const savedMain = models.includes(saved.model) ? saved.model : "";
  // "" is a real saved draft: it means the user turned the draft pass off.
  const savedDraft = saved.draft === "" || models.includes(saved.draft)
    ? saved.draft : undefined;
  const inverted = !!savedMain && !!savedDraft
    && size(savedDraft) >= size(savedMain);
  const model = !inverted && savedMain
    ? savedMain
    : (models.includes(def) ? def : models[0] ?? "");
  if (!inverted && savedDraft !== undefined) return { model, draft: savedDraft };
  // Default draft: smallest model that's still trustworthy (see
  // MIN_DRAFT_BYTES) and smaller than the main model; if only tiny models
  // exist, the largest of those is the least-bad choice.
  const smaller = models
    .filter((m) => m !== model && size(m) < size(model))
    .sort((a, b) => size(a) - size(b));
  const draft = smaller.find((m) => size(m) >= MIN_DRAFT_BYTES)
    ?? smaller[smaller.length - 1] ?? "";
  return { model, draft };
}

// The first load after the second pass arrived (2026-12-22) starts on the
// server's preferred model alone. Old saves stored the model on every save,
// chosen or not, so they cannot say it was a choice; and one model doing both
// passes made fewer errors than a small draft did. After that, saved wins.
const SECOND_PASS_MODEL = "gemma4:26b";
function startingPair(saved, models, sizes, def) {
  if (saved.secondPass === undefined && def === SECOND_PASS_MODEL) {
    return { model: def, draft: "" };
  }
  return resolvePair(saved, models, sizes, def);
}

// Claude is offered only when the server says its owner turned it on.
function offerClaude(ready) {
  claudeSlow.classList.toggle("hidden", !ready);
  if (!ready) return;
  secondSel.add(new Option("☁️ Claude Sonnet 5.6", "claude"));
  if (saved.secondPass === "claude") secondSel.value = "claude";
  earlySel.add(new Option("☁️ Claude Sonnet 5.6", "claude"));
  if (saved.early === "claude") earlySel.value = "claude";
}

// Link to the owner's tailnet page index. The URL is served from a local file
// outside the repo; with none configured the link stays hidden.
async function loadHubLink() {
  try {
    const { url } = await (await fetch("/api/hub")).json();
    if (typeof url !== "string" || !/^https?:\/\//i.test(url)) return;
    const link = document.getElementById("hubLink");
    link.href = url;
    link.hidden = false;
  } catch { /* the link is optional */ }
}

async function loadModels() {
  try {
    const r = await fetch("/api/models");
    const { models, default: def, sizes, error, claude } = await r.json();
    offerClaude(claude);
    if (error) showError(error);
    modelSel.innerHTML = "";
    for (const m of models) {
      modelSel.add(new Option(modelLabel(m, sizes), m, m === def, m === def));
    }
    draftSel.innerHTML = "";
    draftSel.add(new Option("Off", ""));
    for (const m of models) draftSel.add(new Option(modelLabel(m, sizes), m));

    const pair = startingPair(saved, models, sizes, def);
    modelSel.value = pair.model;
    draftSel.value = pair.draft;
    // Deliberately not saved back here: loadDevices() is still in flight, and
    // saveSettings() would write an empty deviceLabel over the saved one. Every
    // load re-resolves, so a repaired pair is what runs either way, and the
    // next settings change persists it.
  } catch {
    showError("Could not list Ollama models — is `ollama serve` running?");
  }
}

// Loopback devices carry the meeting audio; browser echo-cancellation and
// noise suppression would mangle or cancel it, so use them raw.
const isLoopback = (label) => /blackhole|aggregate/i.test(label);

async function loadDevices() {
  const prev = deviceSel.value || null;
  const devices = await navigator.mediaDevices.enumerateDevices();
  const inputs = devices.filter((d) => d.kind === "audioinput");
  deviceSel.innerHTML = "";
  deviceSel.add(new Option("Default microphone", ""));
  let haveBlackhole = false;
  for (const d of inputs) {
    if (d.deviceId === "default" || !d.label) continue;
    if (/blackhole/i.test(d.label)) haveBlackhole = true;
    deviceSel.add(new Option(d.label, d.deviceId));
  }
  if (haveBlackhole) {
    deviceSel.add(new Option("You + Them (mic + BlackHole)", "__call__"));
  }
  const wanted = prev !== null ? null : saved.deviceLabel; // restore only on first load
  const byLabel = wanted &&
    [...deviceSel.options].find((o) => o.textContent === wanted);
  if (byLabel) deviceSel.value = byLabel.value;
  else if (prev && [...deviceSel.options].some((o) => o.value === prev)) {
    deviceSel.value = prev;
  } else if (prev === null && !saved.deviceLabel && haveBlackhole) {
    deviceSel.value = "__call__"; // calls are the primary use case
  }
}
navigator.mediaDevices.addEventListener?.("devicechange", loadDevices);

function sendConfig() {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "config", mode: modeSel.value,
                             de_flavor: flavorSel.value,
                             es_flavor: esFlavorSel.value,
                             address: addressSel.value,
                             model: modelSel.value, draft_model: draftSel.value,
                             second_pass: secondSel.value,
                             cards: cardsSel.value,
                             early: earlySel.value,
                             // The server ignores this when Claude is off.
                             claude_when_slow: claudeSlowChk.checked,
                             stats: statsChk.checked,
                             gist: gistChk.checked,
                             speakers: speakersChk.checked,
                             names: namesChk.checked,
                             // The gist lives in the WebSocket session, so a
                             // reconnect would restart the summary from nothing
                             // while the old text sat on screen. The client is
                             // the only thing that survives the reconnect, so
                             // it hands the current gist back and the next fold
                             // continues the conversation instead of the fold
                             // history being silently truncated.
                             gist_text: gistCurrent,
                             pause_ms: +pauseSlider.value }));
  }
}
// ------------------------------------------------------------ language pin
// Detection is good but not perfect, and a wrong guess on typed text is
// silent. This pins the language of what you type so it never runs.

function autoPair() {
  const parts = modeSel.value.split("-");
  return parts[0] === "auto" && parts.length === 3 ? [parts[1], parts[2]] : null;
}

function renderPin() {
  const pair = autoPair();
  // A forced direction ("German → English") already decides the source.
  pinBtn.classList.toggle("gone", !pair);
  if (!pair) return;
  if (pinnedSource && !pair.includes(pinnedSource)) pinnedSource = "";
  pinBtn.textContent = pinnedSource ? pinnedSource.toUpperCase() : "Auto";
  pinBtn.classList.toggle("pinned", !!pinnedSource);
  pinBtn.title = pinnedSource
    ? `Typing in ${LANG_NAMES[pinnedSource]} — tap to change`
    : "Typed language is detected — tap to pin it instead";
}

pinBtn.onclick = () => {
  const pair = autoPair();
  if (!pair) return;
  const cycle = ["", pair[0], pair[1]];
  pinnedSource = cycle[(cycle.indexOf(pinnedSource) + 1) % cycle.length];
  renderPin();
  saveSettings();
};

if (saved.pinnedSource) pinnedSource = saved.pinnedSource;
renderPin();

modeSel.onchange = () => { renderPin(); sendConfig(); saveSettings(); };
flavorSel.onchange = () => { sendConfig(); saveSettings(); };
esFlavorSel.onchange = () => { sendConfig(); saveSettings(); };
addressSel.onchange = () => { sendConfig(); saveSettings(); };
modelSel.onchange = () => { sendConfig(); saveSettings(); };
draftSel.onchange = () => { sendConfig(); saveSettings(); };
cardsSel.onchange = () => { sendConfig(); saveSettings(); };
earlySel.onchange = () => { sendConfig(); saveSettings(); };
secondSel.onchange = () => { sendConfig(); saveSettings(); };
claudeSlowChk.onchange = () => { sendConfig(); saveSettings(); };
deviceSel.onchange = async () => {
  saveSettings();
  if (running) { stop(); await start(); } // re-open capture on the new device
};

// ------------------------------------------------------------------- feed UI

function showError(msg) {
  const div = document.createElement("div");
  div.className = "error-banner";
  div.textContent = msg;
  feed.appendChild(div);
  followFeed();
}

function langChip(code) {
  return `<span class="lang ${code}">${code.toUpperCase()}</span>`;
}

// The source chip doubles as the fix when the language was guessed wrong:
// in an auto mode it is a button that re-runs the card the other way round.
// Only auto modes get one — a forced direction has nothing to flip.
function sourceChip(msg) {
  const other = msg.targets[0];
  if (!msg.auto || !other || other === msg.source) {
    const span = document.createElement("span");
    span.className = "lang " + msg.source;
    span.textContent = msg.source.toUpperCase();
    return span;
  }
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "lang flip " + msg.source;
  btn.textContent = msg.source.toUpperCase();
  // conf is absent for speech (Whisper reports a language, not a margin).
  const unsure = msg.conf != null && msg.conf < UNSURE_BELOW;
  if (unsure) btn.classList.add("unsure");
  btn.title = (msg.chosen
    ? `Set to ${LANG_NAMES[msg.source]}`
    : `Detected ${LANG_NAMES[msg.source]}${unsure ? ", but it was a close call" : ""}`)
    + ` — tap to redo this as ${LANG_NAMES[other]}`;
  btn.onclick = (e) => { e.stopPropagation(); flipCard(msg.id); };
  return btn;
}

// Ask the server to redo this utterance with the languages swapped. It comes
// back as a fresh card that replaces this one, so the old (wrong) reading
// also drops out of the conversation context.
function flipCard(id) {
  const c = cards.get(id);
  if (!c) return;
  if (!ws || ws.readyState !== WebSocket.OPEN) {
    return showError("Not connected — cannot redo that translation.");
  }
  c.card.classList.add("flipping");
  ws.send(JSON.stringify({ type: "retranslate", id,
                           text: c.text, source: c.targets[0] }));
}

// ------------------------------------------------ a place for every utterance
//
// Heard text used to be visible twice with a gap between: in the rolling live
// line while it was spoken, then 10 s or more later inside a card. In the gap
// it was nowhere, and a merged card was removed and re-added at the end of the
// feed, so text already read moved. Now a chunk takes its place in the feed
// the moment it is cut, shows what was heard straight away, and everything
// that follows (Whisper's transcript, the translation, a merge) lands in that
// same place.
const held = new Map();   // utterance id -> placeholder card waiting for it
let lastSegment = 0;      // id of the newest cut utterance

// Where a new element joins the feed: the end, but above the live line.
function addToFeed(el) {
  if (partialCard?.isConnected) feed.insertBefore(el, partialCard);
  else feed.appendChild(el);
}

// Which element an incoming card takes over. A card it replaces wins (a
// merge or a redo: the reader's eyes are already there), then the place held
// since its chunk was cut. Pure, so the choice can be tested without a DOM.
function placeFor(msg, cardEls, heldEls) {
  const replaced = msg.replaces != null ? cardEls.get(msg.replaces) : null;
  const own = heldEls.get(msg.id) ?? null;
  return { anchor: replaced ?? own, spare: replaced ? own : null };
}

function holdPlace(id) {
  hint?.remove();
  const el = document.createElement("div");
  el.className = "card pending";
  const orig = document.createElement("div");
  orig.className = "orig";
  // The live line already shows the end of this chunk; keep those words on
  // screen until the fuller preview (or the transcript) replaces them.
  orig.textContent = partialCard?.isConnected ? partialCard.textContent
    : (partialBar.classList.contains("hidden") ? "" : partialText.textContent);
  el.append(orig);
  el.insertAdjacentHTML("beforeend",
    '<div class="trans"><span class="cursor">▍</span></div>');
  held.set(id, el);
  addToFeed(el);
  followFeed();
}

function showHeard(id, text) {
  const el = held.get(id);
  if (el) el.querySelector(".orig").textContent = text;
}

function releasePlace(id) {
  held.get(id)?.remove();
  held.delete(id);
}

// The socket is gone, so nothing held will ever be filled in. Words already
// shown stay as a heard-only card; an empty place is removed.
function settlePlaces() {
  for (const [id, el] of held) {
    el.querySelector(".trans")?.remove();
    if (el.querySelector(".orig").textContent) el.classList.add("unfinished");
    else el.remove();
  }
  held.clear();
}

function newCard(msg) {
  hint?.remove();
  const cardEls = new Map();
  if (msg.replaces != null && cards.has(msg.replaces)) {
    cardEls.set(msg.replaces, cards.get(msg.replaces).card);
  }
  const { anchor, spare } = placeFor(msg, cardEls, held);
  held.delete(msg.id);
  spare?.remove();
  cards.delete(msg.replaces);
  // A break, not a name. One mic cannot tell you *who* is talking, and the
  // channel tag ("you"/"them") only knows which input stream the audio came
  // in on — with everyone on one mic that is "you" for the whole room. This
  // says the voice changed and claims nothing further.
  if (msg.voice_change) {
    const sep = document.createElement("div");
    sep.className = "voice-break";
    sep.innerHTML = "<span>new voice</span>";
    if (anchor) anchor.before(sep); else addToFeed(sep);
  }
  const card = document.createElement("div");
  card.className = "card " + msg.source;
  const orig = document.createElement("div");
  orig.className = "orig";
  const speakerChip = callMode
    ? `<span class="speaker">${msg.speaker === "them" ? "Them" : "You"}</span>` : "";
  orig.innerHTML = speakerChip;
  // Whose voice this is (Names on): a saved voice's name, or "?" when the
  // app could not tell. Either way a tap says who it really is, and the app
  // learns that voice from this card.
  if (msg.voice || namesChk.checked) orig.append(voiceChip(msg.id, msg.voice));
  orig.append(sourceChip(msg),
              wordSpans(msg.text, msg.source,
                        new Set(msg.dialect || [])));
  orig.title = "Tap to hear it spoken";
  // Tapping a phrase speaks it aloud in that phrase's own language.
  orig.onclick = (e) => { e.stopPropagation(); speakText(msg.text, msg.source, true); };
  card.append(orig);

  const rows = {};
  for (const t of msg.targets) {
    const row = document.createElement("div");
    row.className = "trans";
    row.innerHTML = langChip(t) + '<span class="cursor">▍</span>';
    row.title = "Tap to hear it spoken";
    row.onclick = (e) => {
      e.stopPropagation();
      speakText(cards.get(msg.id)?.rows[t].text, t, true);
    };
    card.append(row);
    rows[t] = { el: row, text: "" };
  }
  card.onclick = () => showBig(msg.id); // card background still opens big-text
  if (anchor) anchor.replaceWith(card); else addToFeed(card);
  followFeed();
  cards.set(msg.id, {
    id: msg.id, card, rows, source: msg.source, targets: msg.targets,
    text: msg.text, speaker: msg.speaker, voice: msg.voice,
    time: new Date().toLocaleTimeString(),
    // When the card ARRIVED, which is what the recap window is measured in.
    // Under lag this is not when the words were spoken, and that is the point:
    // the listener asks "what did they just say?" about what they just read.
    t: Date.now(),
  });
}

function renderRow(c, target) {
  const row = c.rows[target];
  row.el.innerHTML = langChip(target);
  row.el.append(document.createTextNode(row.text));
  row.el.insertAdjacentHTML("beforeend", '<span class="cursor">▍</span>');
}

// -------------------------------------------------------- editing corrections

async function copyText(text, btn) {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
    } else {
      // Plain-http on the LAN has no async clipboard; fall back to execCommand.
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.append(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    btn.textContent = "✓";
    btn.classList.add("copied");
    setTimeout(() => {
      btn.textContent = "📋";
      btn.classList.remove("copied");
    }, 1200);
  } catch {
    showError("Could not copy to the clipboard.");
  }
}

function renderFinalRow(c, target) {
  const row = c.rows[target];
  row.el.innerHTML = langChip(target);
  row.el.append(wordSpans(row.text, target));
  const copyBtn = document.createElement("button");
  copyBtn.className = "copy-btn";
  copyBtn.title = "Copy this translation";
  copyBtn.textContent = "📋";
  copyBtn.onclick = (e) => { e.stopPropagation(); copyText(row.text, copyBtn); };
  row.el.append(copyBtn);
  const btn = document.createElement("button");
  btn.className = "edit-btn";
  btn.title = "Edit this translation";
  btn.textContent = "✏️";
  btn.onclick = (e) => { e.stopPropagation(); startEdit(c, target); };
  row.el.append(btn);
  // The refine pass is this same idea under a deadline, and the deadline is
  // what makes it lose: behind a backlog it is skipped, and when it runs it
  // competes with the card nobody has read yet. Asking on purpose removes
  // both — which is the condition under which the big model's advantage was
  // actually measured.
  const imp = document.createElement("button");
  imp.className = "improve-btn";
  imp.textContent = "✨";
  // The row is re-rendered on every state change, so the button is rebuilt
  // from scratch each time — its disabled state has to come from the row,
  // never from whatever the previous element happened to be set to.
  imp.disabled = !!(row.improving || row.improved);
  imp.title = row.improved
    ? "Already re-translated with the main model"
    : "Re-translate this card with the main model";
  imp.onclick = (e) => { e.stopPropagation(); improveCard(c, target); };
  row.el.append(imp);
  if (row.improving) {
    row.el.insertAdjacentHTML("beforeend",
      '<span class="improving">improving…</span>');
  }
  if (row.improved) {
    row.el.insertAdjacentHTML("beforeend",
      '<span class="edited improved-tag">improved</span>');
  }
  if (row.edited) {
    row.el.insertAdjacentHTML("beforeend", '<span class="edited">edited</span>');
  }
}

// Ask for the main model's answer to a card that is already on screen. The
// heard text goes back with the request, exactly as the language-chip flip
// does, so this still works on cards older than the server's context window.
function improveCard(c, target) {
  if (!ws || ws.readyState !== WebSocket.OPEN) {
    return showError("Not connected — cannot improve that translation.");
  }
  const row = c.rows[target];
  if (row.improving || row.improved) return;
  row.improving = true;
  renderFinalRow(c, target);
  ws.send(JSON.stringify({ type: "improve", id: c.id, target,
                           text: c.text, source: c.source }));
}

function startEdit(c, target) {
  const row = c.rows[target];
  if (row.el.querySelector(".edit-box")) return; // already editing this row
  const original = row.text;
  row.el.innerHTML = langChip(target);
  const box = document.createElement("textarea");
  box.className = "edit-box";
  box.rows = 2;
  box.value = original;
  box.onclick = (e) => e.stopPropagation(); // don't speak / open big-text
  const finish = (save) => {
    box.onblur = null;
    const value = box.value.trim();
    if (save && value && value !== original) {
      row.text = value;
      row.edited = true;
      sendCorrection(c, target, original, value);
    }
    renderFinalRow(c, target);
  };
  box.onblur = () => finish(true); // tapping elsewhere (or mobile Done) saves
  box.onkeydown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); finish(true); }
    else if (e.key === "Escape") finish(false);
  };
  row.el.append(box);
  box.focus();
  box.setSelectionRange(original.length, original.length);
}

async function sendCorrection(c, target, was, corrected) {
  // Fix the live conversation context too, so follow-up translations
  // build on the corrected phrasing.
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "correction", id: c.id, target, corrected }));
  }
  try {
    const r = await fetch("/api/correction", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source: c.source, target, text: c.text,
                             model_translation: was, corrected }),
    });
    const { error } = await r.json();
    if (error) showError(error);
  } catch {
    showError("Could not save the correction.");
  }
}

function showBig(id) {
  const c = cards.get(id);
  if (!c) return;
  bigText.innerHTML = "";
  for (const t of c.targets) {
    const p = document.createElement("p");
    p.textContent = c.rows[t].text;
    bigText.appendChild(p);
  }
  bigText.classList.remove("hidden");
}
bigText.onclick = () => bigText.classList.add("hidden");

function speakText(text, lang, interrupt = false) {
  if (!text || !window.speechSynthesis) return;
  if (interrupt) speechSynthesis.cancel(); // a tap always wins over the queue
  const u = new SpeechSynthesisUtterance(text);
  u.lang = TTS_LANG[lang] || "en-US";
  // Mute capture while speaking so the app doesn't translate its own voice.
  u.onstart = () => { muted = true; };
  u.onend = u.onerror = () => { muted = false; };
  speechSynthesis.speak(u);
}

// ------------------------------------------------------------- word lookup

// Long-press a word for its dictionary entry (Wiktionary lexicons built by
// build_wiktionary_lexicon.py). A long-press must not also fire the tap
// actions (speak / big-text), so the click that follows it is swallowed.
const LONG_PRESS_MS = 500;
let suppressClick = false;
document.addEventListener("click", (e) => {
  if (suppressClick) {
    suppressClick = false;
    e.stopPropagation();
    e.preventDefault();
  }
}, true);
// iOS often skips the click after a long-press entirely; the flag must not
// stay armed and swallow the next genuine tap (📋, ✏️, tap-to-speak).
document.addEventListener("pointerdown", () => { suppressClick = false; }, true);

function attachLongPress(el, fn) {
  let timer = null;
  el.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return; // right-click has its own menu
    clearTimeout(timer);
    timer = setTimeout(() => { suppressClick = true; fn(); }, LONG_PRESS_MS);
  });
  for (const ev of ["pointerup", "pointerleave", "pointercancel"]) {
    el.addEventListener(ev, () => clearTimeout(timer));
  }
}

// Text -> fragment with each word in a long-pressable span.
// `marked` is the set of dialect words to colour. Only ever passed for the
// heard text: the translation is standard German by design, so there is
// nothing there to point at.
function wordSpans(text, lang, marked) {
  const frag = document.createDocumentFragment();
  let last = 0;
  for (const m of text.matchAll(/\p{L}[\p{L}\p{M}'’-]*/gu)) {
    if (m.index > last) frag.append(text.slice(last, m.index));
    const span = document.createElement("span");
    span.className = marked?.has(m[0].toLowerCase()) ? "w dialect" : "w";
    span.textContent = m[0];
    attachLongPress(span, () => openLookup(m[0], lang));
    frag.append(span);
    last = m.index + m[0].length;
  }
  if (last < text.length) frag.append(text.slice(last));
  return frag;
}

const ARTICLES = { de: { m: "der", f: "die", n: "das" },
                   es: { m: "el", f: "la" } };
let lookupCurrent = null;

async function openLookup(word, lang) {
  lookupCurrent = { word, lang };
  lookupWord.textContent = word;
  lookupBody.textContent = "Looking up…";
  lookupBox.classList.remove("hidden");
  let data;
  try {
    const r = await fetch(`/api/lookup?${new URLSearchParams({ word, lang })}`);
    data = await r.json();
  } catch {
    data = { error: "Lookup failed — is the server running?" };
  }
  if (lookupCurrent?.word !== word) return; // superseded by a newer press
  renderLookup(data, lang);
}

function renderLookup(data, lang) {
  lookupBody.innerHTML = "";
  if (data.error || !data.entries?.length) {
    const p = document.createElement("p");
    p.className = "lookup-miss";
    p.textContent = data.error || "No dictionary entry found.";
    lookupBody.append(p);
    return;
  }
  for (const e of data.entries) {
    const div = document.createElement("div");
    div.className = "lookup-entry";
    const head = document.createElement("div");
    head.className = "lookup-headline";
    head.textContent =
      [ARTICLES[lang]?.[e.gender], e.word].filter(Boolean).join(" ");
    div.append(head);
    const meta = [e.pos, e.gender, e.ipa, e.plural && `pl. ${e.plural}`]
      .filter(Boolean).join(" · ");
    if (meta) {
      const m = document.createElement("div");
      m.className = "lookup-meta";
      m.textContent = meta;
      div.append(m);
    }
    const ol = document.createElement("ol");
    for (const s of e.senses) {
      const li = document.createElement("li");
      li.textContent = s;
      ol.append(li);
    }
    div.append(ol);
    lookupBody.append(div);
  }
}

lookupClose.onclick = () => lookupBox.classList.add("hidden");
lookupBox.onclick = (e) => { // tap the backdrop (not the sheet) to dismiss
  if (e.target === lookupBox) lookupBox.classList.add("hidden");
};
lookupSpeak.onclick = () =>
  lookupCurrent && speakText(lookupCurrent.word, lookupCurrent.lang, true);

// Live partial text: bottom bar normally; in focus mode an in-feed card so
// the incoming speech sits near mid-screen with the translations.
let partialCard = null;
let earlyText = "";  // the early translation now on the live line

function showPartial(text) {
  if (focusChk.checked) {
    partialBar.classList.add("hidden");
    hint?.remove();
    if (!partialCard) {
      partialCard = document.createElement("div");
      partialCard.className = "card partial";
      const tr = document.createElement("div");
      tr.className = "early hidden";
      partialCard.append(document.createElement("span"), tr);
    }
    partialCard.firstChild.textContent = text;
    feed.appendChild(partialCard); // re-append keeps it below the newest card
    followFeed();
  } else {
    partialText.textContent = text;
    partialBar.classList.remove("hidden");
  }
}

function clearPartial() {
  partialBar.classList.add("hidden");
  partialCard?.remove();
  earlyText = "";
  for (const el of [partialTr, partialCard?.lastChild]) {
    el?.replaceChildren();
    el?.classList.add("hidden");
  }
}

// Early translation of the live line. "___" is drawn as a gap; when a later
// version has fewer gaps, a verb arrived, and the line blinks.
const countBlanks = (t) => (t.match(/_{3,}/g) || []).length;

function showEarly(text) {
  const el = focusChk.checked ? partialCard?.lastChild : partialTr;
  if (!el) return;
  const filled = countBlanks(earlyText) > countBlanks(text);
  earlyText = text;
  el.replaceChildren();
  for (const part of text.split(/(_{3,})/)) {
    if (/^_{3,}$/.test(part)) {
      const gap = document.createElement("span");
      gap.className = "blank";
      gap.textContent = "___";
      el.appendChild(gap);
    } else if (part) {
      el.appendChild(document.createTextNode(part));
    }
  }
  el.classList.remove("hidden");
  if (filled) {
    el.classList.remove("filled");
    void el.offsetWidth; // restart the animation
    el.classList.add("filled");
  }
}

function handleMessage(msg) {
  if (msg.type === "partial") {
    // Decoded before its utterance was cut: those words hold a card already.
    if (msg.after != null && msg.after < lastSegment) return;
    showPartial(msg.text);
  } else if (msg.type === "partial_translation") {
    if (msg.after != null && msg.after < lastSegment) return;
    showEarly(msg.text);
  } else if (msg.type === "segment_start") {
    lastSegment = msg.id;
    holdPlace(msg.id);
    // After holdPlace, which reads the live line: the chunk it described now
    // has its own place, and the next partial belongs to the next chunk.
    clearPartial();
  } else if (msg.type === "heard") {
    showHeard(msg.id, msg.text);
  } else if (msg.type === "final") {
    // The live line is left alone: this card is for an earlier chunk, and the
    // line is describing speech that has not been cut yet.
    newCard(msg);
  } else if (msg.type === "translation_delta") {
    const c = cards.get(msg.id);
    if (!c || !c.rows[msg.target]) return;
    c.rows[msg.target].text += msg.text;
    renderRow(c, msg.target);
    followFeed();
  } else if (msg.type === "translation_done") {
    const c = cards.get(msg.id);
    if (!c) return;
    // Re-render each row without the cursor and with its edit button.
    for (const t of c.targets) renderFinalRow(c, t);
    const secs = ((msg.transcribe_ms + msg.translate_ms) / 1000).toFixed(1);
    const refining = msg.refining ? '<span class="refining">refining…</span> ' : "";
    c.card.insertAdjacentHTML("beforeend",
      `<div class="latency">${refining}<span class="cloud">${msg.claude ? "☁️ " : ""}</span>${secs}s</div>`);
    if (speakChk.checked) speakText(c.rows[c.targets[0]].text, c.targets[0]);
  } else if (msg.type === "translation_revised") {
    const c = cards.get(msg.id);
    if (!c) return;
    c.card.querySelector(".refining")?.remove();
    for (const [t, text] of Object.entries(msg.texts || {})) {
      const row = c.rows[t];
      if (!row || row.edited) continue; // a user edit outranks the refinement
      row.text = text;
      renderFinalRow(c, t);
      row.el.classList.add("revised"); // brief flash marks the swap
      const cloud = c.card.querySelector(".cloud"); // whose words are on screen
      if (cloud) cloud.textContent = msg.claude ? "☁️ " : "";
    }
  } else if (msg.type === "engine") {
    engineChip.classList.toggle("hidden", !msg.claude);
  } else if (msg.type === "improved") {
    const c = cards.get(msg.id);
    if (!c) return;
    const row = c.rows[msg.target];
    if (!row) return;
    row.improving = false;
    if (msg.error) {
      renderFinalRow(c, msg.target);
      return showError(msg.error === "busy"
        ? "Still improving another card — try again in a moment."
        : "Could not improve that translation.");
    }
    // A user edit outranks a machine rewrite, here as in the refine pass.
    if (!row.edited && msg.text) {
      // Say so even when nothing changed: "the big model agrees" is a real
      // answer to "is this right?", and silently doing nothing reads as a
      // failed tap.
      row.improved = true;
      row.text = msg.text;
    }
    renderFinalRow(c, msg.target);
    row.el.classList.add("revised");
  } else if (msg.type === "recap") {
    if (msg.error) {
      hideRecap();
      showError(msg.error === "busy"
        ? "Still re-reading the last stretch — one at a time."
        : "Could not re-read the last few seconds.");
    } else {
      showRecap(msg.heard, msg.text);
    }
  } else if (msg.type === "voices") {
    voiceNames = msg.names || [];
  } else if (msg.type === "voice") {
    voiceNames = msg.names || voiceNames;
    const entry = cards.get(msg.id);
    if (entry) {
      entry.voice = msg.name;
      const chip = entry.card.querySelector(".speaker.who");
      if (chip) setVoiceChip(chip, msg.name);
    }
  } else if (msg.type === "gist") {
    showGist(msg.text);
  } else if (msg.type === "stats") {
    showStats(msg);
  } else if (msg.type === "discard") {
    releasePlace(msg.id);
  } else if (msg.type === "error") {
    if (msg.id != null) releasePlace(msg.id);
    showError(msg.message);
  }
}

// --------------------------------------------- "what did they just say?"

// Item 12 measured 41% of cards still broken after the automatic merge: that
// merge only reaches across a 2 s gap, and a German clause routinely spans
// more. So every card on screen can be a fragment while the stretch they
// belong to is a perfectly good sentence. This rejoins the last few and asks
// for one translation of the whole passage.
// 45 s rather than the 15 s this shipped with (Chester, 2026-08-09): 15 s is
// about two cards on real conversation, which is barely more than the card
// already on screen. The question is "what did they just say", and the answer
// wants the stretch, not the last sentence.
const RECAP_WINDOW_MS = 45000;
// High enough that the window is genuinely the time span it promises — the
// character cap on the server is what actually bounds the prompt. A fast
// talker in 45 s is the case this must not silently truncate.
const RECAP_MAX_CARDS = 20;

// The stretch to re-read: most recent first by arrival, in speaking order, all
// sharing the newest card's direction. A window mixing German and English
// cards would be asking for one translation of two languages.
function recapWindow() {
  const all = [...cards.values()].filter((c) => c.text)
                                 .sort((a, b) => a.t - b.t);
  if (!all.length) return null;
  const newest = all[all.length - 1];
  const cutoff = Date.now() - RECAP_WINDOW_MS;
  const win = all.filter((c) => c.t >= cutoff && c.source === newest.source)
                 .slice(-RECAP_MAX_CARDS);
  // After a long silence nothing is inside the window, but the question was
  // still asked — answer about the last thing said rather than refusing.
  return win.length ? win : [newest];
}

function requestRecap() {
  if (!ws || ws.readyState !== WebSocket.OPEN) {
    return showError("Not connected — cannot re-read the last few seconds.");
  }
  const win = recapWindow();
  if (!win) return showError("Nothing has been said yet.");
  showRecap(win.map((c) => c.text).join(" "), "…");
  ws.send(JSON.stringify({
    type: "recap",
    text: win.map((c) => c.text).join(" "),
    source: win[0].source,
    target: win[win.length - 1].targets[0],
    // Context stops where the passage starts, so the model is not handed the
    // same words twice — once as history and once as the thing to translate.
    before_uid: win[0].id,
  }));
}

function showRecap(heard, text) {
  recapPanel.classList.remove("hidden");
  // textContent throughout: both halves are model output or transcript.
  recapHeard.textContent = heard || "";
  recapText.textContent = text || "";
}

function hideRecap() {
  recapPanel.classList.add("hidden");
  recapHeard.textContent = "";
  recapText.textContent = "";
}

recapBtn.onclick = requestRecap;
recapClose.onclick = hideRecap;

// --------------------------------------------------------------- running gist

// Swapped wholesale, never streamed: this sits above text the user is reading,
// and rewriting it token by token would move the conversation under their eyes
// — the same reason the refine pass replaces a card in one go.
// The server's copy of the gist, verbatim — not the display text below, which
// has had its markers rewritten for reading. Sent back on reconnect so a fold
// resumes rather than restarting.
let gistCurrent = "";

function showGist(text) {
  const clean = (text || "").trim();
  if (!clean) return;
  gistCurrent = clean;
  // textContent, not innerHTML: this string came out of a language model.
  // Markers are stripped rather than rendered, so ** never shows up raw.
  gistText.textContent = clean
    .replace(/\*\*/g, "")
    .replace(/^\s*[-*]\s+/gm, "• ");
  gistPanel.classList.remove("hidden");
}

function clearGist() {
  gistCurrent = "";
  gistText.textContent = "";
  gistPanel.classList.add("hidden");
}

gistToggle.onclick = () => {
  const collapsed = gistPanel.classList.toggle("collapsed");
  gistToggle.setAttribute("aria-expanded", String(!collapsed));
  saveSettings();
};

// ------------------------------------------------------ who is speaking
// The name on a card is a button. Tapping it lists the saved voices plus a
// box for a new name; choosing one tells the server "this card is Anna", and
// the server averages the card's audio into Anna's saved voice. That is how
// a wrong name is fixed and how a voice the app has never met gets one.
let voiceNames = [];

// One color per person, so a back-and-forth can be followed without reading
// the names. Hues are chosen away from the language colors (blue, green,
// orange); a saved voice keeps its place in the list, so its color is stable.
const VOICE_HUES = [330, 268, 60, 186, 14, 300];
function voiceHue(name) {
  let i = voiceNames.indexOf(name);
  if (i < 0) i = [...name].reduce((sum, ch) => sum + ch.codePointAt(0), 0);
  return VOICE_HUES[i % VOICE_HUES.length];
}

function setVoiceChip(chip, name) {
  chip.textContent = name || "?";
  chip.classList.toggle("unknown", !name);
  if (name) chip.style.setProperty("--who-hue", voiceHue(name));
  chip.title = name ? `${name}. Tap if that is someone else`
                    : "Not recognized. Tap to say who this is";
}

function voiceChip(id, name) {
  const chip = document.createElement("span");
  chip.className = "speaker who";
  chip.setAttribute("role", "button");
  setVoiceChip(chip, name);
  chip.onclick = (e) => { e.stopPropagation(); openVoiceMenu(id, chip); };
  return chip;
}

function closeVoiceMenu() {
  document.querySelector(".voice-menu")?.remove();
}

function openVoiceMenu(id, chip) {
  const wasOpenHere = chip.nextElementSibling?.classList.contains("voice-menu");
  closeVoiceMenu();
  if (wasOpenHere) return;
  const menu = document.createElement("span");
  menu.className = "voice-menu";
  menu.onclick = (e) => e.stopPropagation();
  const choose = (name) => {
    name = name.trim();
    if (!name) return;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "voice_label", id, name }));
    } else {
      showError("Start a session to save whose voice this is.");
    }
    closeVoiceMenu();
  };
  for (const name of voiceNames) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = name;
    b.onclick = () => choose(name);
    menu.append(b);
  }
  const box = document.createElement("input");
  box.type = "text";
  box.placeholder = "New name";
  box.maxLength = 40;
  box.setAttribute("aria-label", "New name for this voice");
  box.onkeydown = (e) => { if (e.key === "Enter") choose(box.value); };
  const add = document.createElement("button");
  add.type = "button";
  add.textContent = "Add";
  add.onclick = () => choose(box.value);
  menu.append(box, add);
  chip.after(menu);
}
document.addEventListener("click", closeVoiceMenu);

// Names are read off the same voice comparison, so they need Speakers on.
speakersChk.onchange = () => {
  if (!speakersChk.checked) namesChk.checked = false;
  sendConfig(); saveSettings();
};
namesChk.onchange = () => {
  if (namesChk.checked) speakersChk.checked = true;
  sendConfig(); saveSettings();
};
gistChk.onchange = () => {
  if (!gistChk.checked) clearGist();
  sendConfig();
  saveSettings();
};

// ------------------------------------------------------------- export & summary

function conversationItems() {
  return [...cards.values()].filter((c) => c.text).map((c) => ({
    time: c.time,
    speaker: c.voice || (callMode ? (c.speaker === "them" ? "Them" : "You") : ""),
    source: c.source,
    target: c.targets[0],
    text: c.text,
    translations: Object.fromEntries(c.targets.map((t) => [t, c.rows[t].text])),
  }));
}

exportBtn.onclick = async () => {
  const items = conversationItems();
  if (!items.length) return showError("Nothing to export yet.");
  const r = await fetch("/api/export", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ items, summary: lastSummary }),
  });
  const { markdown } = await r.json();
  const blob = new Blob([markdown], { type: "text/markdown" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `allklaro-${new Date().toISOString().slice(0, 16).replace(":", "")}.md`;
  a.click();
  URL.revokeObjectURL(a.href);
};

ankiBtn.onclick = async () => {
  const items = conversationItems();
  if (!items.length) return showError("Nothing to export yet.");
  ankiBtn.disabled = true;
  ankiBtn.textContent = "Building…";
  try {
    const r = await fetch("/api/anki", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items }),
    });
    const { deck, error } = await r.json();
    if (error) return showError(error);
    const blob = new Blob([deck], { type: "text/tab-separated-values" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `allklaro-vocab-${new Date().toISOString().slice(0, 16).replace(":", "")}.txt`;
    a.click();
    URL.revokeObjectURL(a.href);
  } finally {
    ankiBtn.disabled = false;
    ankiBtn.textContent = "Anki";
  }
};

clearBtn.onclick = () => {
  if (!feed.querySelector(".card, .error-banner")) return; // nothing to clear
  if (!confirm("Clear the conversation? This cannot be undone.")) return;
  window.speechSynthesis?.cancel();
  cards.clear();
  lastSummary = ""; // a stale summary must not leak into the next export
  clearGist();      // ...and the pinned gist described the cleared conversation
  hideRecap();      // ...as did the re-read stretch
  clearPartial();
  held.clear();
  feed.replaceChildren(hint);
};

summarizeBtn.onclick = async () => {
  const items = conversationItems();
  if (!items.length) return showError("Nothing to summarize yet.");
  summarizeBtn.disabled = true;
  summarizeBtn.textContent = "Summarizing…";
  try {
    const r = await fetch("/api/summarize", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items, model: modelSel.value }),
    });
    const { summary, error } = await r.json();
    if (error) return showError(error);
    lastSummary = summary;
    const div = document.createElement("div");
    div.className = "card summary";
    div.textContent = summary;
    feed.appendChild(div);
    feed.scrollTop = feed.scrollHeight;
  } catch {
    showError("Summarize failed.");
  } finally {
    summarizeBtn.disabled = false;
    summarizeBtn.textContent = "Summarize";
  }
};

// -------------------------------------------------------------- audio capture

function onPCM(buf, tag) {
  if (ws && ws.readyState === WebSocket.OPEN && !muted) {
    if (callMode) {
      const payload = new Uint8Array(1 + buf.byteLength);
      payload[0] = tag;
      payload.set(new Uint8Array(buf), 1);
      ws.send(payload);
    } else {
      ws.send(buf);
    }
  }
  // Level meter: shows at a glance whether audio is reaching the app.
  const pcm = new Int16Array(buf);
  let peak = 0;
  for (let i = 0; i < pcm.length; i += 8) {
    const v = Math.abs(pcm[i]);
    if (v > peak) peak = v;
  }
  const pct = Math.min(100, (peak / 32768) * 140);
  meterFill.style.width = pct + "%";
  meterFill.classList.toggle("hot", peak > 30000);
}

async function openCapture(deviceId, raw, tag) {
  const audio = {
    echoCancellation: !raw, noiseSuppression: !raw,
    autoGainControl: !raw, channelCount: 1,
  };
  if (deviceId) audio.deviceId = { exact: deviceId };
  const stream = await navigator.mediaDevices.getUserMedia({ audio });
  streams.push(stream);
  const src = audioCtx.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(audioCtx, "pcm-capture");
  node.port.onmessage = (e) => onPCM(e.data, tag);
  src.connect(node);
  workletNodes.push(node);
}

// ----------------------------------------------------- websocket & reconnection

function connectWS() {
  return new Promise((resolve, reject) => {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.onmessage = (e) => handleMessage(JSON.parse(e.data));
    ws.onopen = () => {
      reconnectDelay = 500;
      engineChip.classList.add("hidden"); // a new session starts on this Mac
      sendConfig(); resolve();
    };
    ws.onerror = reject;
    ws.onclose = () => { settlePlaces(); if (running) scheduleReconnect(); };
  });
}

function scheduleReconnect() {
  setStatus("live", "reconnecting…");
  setTimeout(async () => {
    if (!running) return;
    try {
      await connectWS();
      setStatus("live", "listening");
    } catch {
      reconnectDelay = Math.min(5000, reconnectDelay * 2);
      scheduleReconnect();
    }
  }, reconnectDelay);
}

async function acquireWakeLock() {
  try { wakeLock = await navigator.wakeLock?.request("screen"); } catch {}
}
document.addEventListener("visibilitychange", () => {
  if (running && document.visibilityState === "visible") acquireWakeLock();
});

// --------------------------------------------------------------- start / stop

async function start() {
  callMode = deviceSel.value === "__call__";
  let captures;
  if (callMode) {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const bh = devices.find((d) => d.kind === "audioinput" && /blackhole/i.test(d.label));
    if (!bh) return showError("BlackHole input not found for call mode.");
    captures = [{ deviceId: "", raw: false, tag: 0 },
                { deviceId: bh.deviceId, raw: true, tag: 1 }];
  } else {
    const label = deviceSel.selectedOptions[0]?.textContent || "";
    captures = [{ deviceId: deviceSel.value, raw: isLoopback(label), tag: 0 }];
  }

  try {
    if (ws) { ws.onclose = null; ws.close(); } // e.g. opened by typed input
    await connectWS();
  } catch {
    showError("Could not reach the server. Is it running?");
    return;
  }

  audioCtx = new AudioContext();
  // iOS Safari creates audio contexts suspended; resume within the tap gesture.
  if (audioCtx.state === "suspended") await audioCtx.resume();
  await audioCtx.audioWorklet.addModule("/static/worklet.js");
  try {
    for (const c of captures) await openCapture(c.deviceId, c.raw, c.tag);
  } catch {
    showError("Could not open that input device. Allow mic access for this page and retry.");
    stopCapture();
    return;
  }
  loadDevices(); // labels become available after first permission grant

  running = true;
  micBtn.classList.add("live");
  micLabel.textContent = "Stop";
  setStatus("live", "listening");
  acquireWakeLock();
}

function stopCapture() {
  workletNodes.forEach((n) => n.disconnect());
  streams.forEach((s) => s.getTracks().forEach((t) => t.stop()));
  audioCtx?.close();
  workletNodes = []; streams = []; audioCtx = null;
}

function stop() {
  running = false;
  stopCapture();
  if (ws) { ws.onclose = null; ws.close(); ws = null; }
  wakeLock?.release().catch(() => {});
  wakeLock = null;
  micBtn.classList.remove("live");
  micLabel.textContent = "Start";
  clearPartial();
  settlePlaces();
  meterFill.style.width = "0%";
  setStatus("ok", "ready");
}

micBtn.onclick = () => (running ? stop() : start());

// ------------------------------------------------------------- typed input

const typeForm = document.getElementById("typeBar");
const typeInput = document.getElementById("typeInput");

// One-tap paste-and-translate: for text copied out of WhatsApp and the
// like. Falls back to focusing the input if the browser refuses clipboard
// access (then a manual paste is one gesture away).
document.getElementById("pasteBtn").onclick = async () => {
  try {
    const text = (await navigator.clipboard.readText())?.trim();
    if (!text) return typeInput.focus();
    typeInput.value = text;
    typeForm.requestSubmit();
  } catch {
    typeInput.focus();
  }
};

typeForm.onsubmit = async (e) => {
  e.preventDefault();
  const text = typeInput.value.trim();
  if (!text) return;
  if (!ws || ws.readyState !== WebSocket.OPEN) {
    try { await connectWS(); } // typing works without the mic running
    catch { return showError("Could not reach the server. Is it running?"); }
  }
  const payload = { type: "text", text };
  if (pinnedSource && autoPair()?.includes(pinnedSource)) {
    payload.source = pinnedSource;
  }
  ws.send(JSON.stringify(payload));
  typeInput.value = "";
};

loadHubLink();
Promise.all([loadModels(), loadDevices()]).then(() => setStatus("ok", "ready"));
