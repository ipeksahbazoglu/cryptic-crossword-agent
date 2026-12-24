// The tutor's page. All text from the model or the user goes in with textContent.
"use strict";

const $ = (id) => document.getElementById(id);
const PARTS = { definition: "Definition", indicator: "Indicator", fodder: "Fodder" };
const SEEN = "seen-practice-clues"; // for this browser tab only
const POLL_MS = 800;
const SLOW_MS = 20000;

let state = null; // what the server last said about the current clue
let busy = false;

async function api(path, body) {
  let response;
  try {
    response = await fetch(path, body && {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error("I can't reach the tutor. Is cryptic-agent chat still running?");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const known = typeof data.detail === "string";
    throw new Error(known ? data.detail : "Something went wrong. Please try that again.");
  }
  return data;
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// --- drawing ---

function addMessage({ kind, text, tentative }) {
  const bubble = element("div", `bubble ${kind}`);
  const speaker = { user: "You: ", tutor: "Tutor: " }[kind];
  if (speaker) bubble.append(element("span", "visually-hidden", speaker));
  if (tentative) {
    bubble.classList.add("tentative");
    bubble.append(element("span", "tag", "My thoughts, not certain"));
  }
  bubble.append(element("p", "", text));
  $("chat").append(bubble);
  scrollToEnd();
}

function scrollToEnd() {
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  scrollTo({ top: document.body.scrollHeight, behavior: calm ? "auto" : "smooth" });
}

function drawClue() {
  const partOf = {};
  for (const [part, words] of Object.entries(state.highlights)) {
    for (const i of words) partOf[i] = part;
  }
  // Neighbouring words with the same part share one highlight.
  const clue = $("clue");
  clue.replaceChildren();
  let run = null;
  state.words.forEach((word, i) => {
    if (run && partOf[i] === partOf[i - 1]) {
      run.textContent += ` ${word}`;
      return;
    }
    if (i) clue.append(" ");
    run = element("span", partOf[i] ? `word ${partOf[i]}` : "", word);
    clue.append(run);
  });
  clue.append(" ", element("span", "length", `(${state.enumeration})`));

  $("legend").replaceChildren(
    ...Object.entries(state.highlights)
      .filter(([, words]) => words.length)
      .map(([part, words]) => {
        const item = element("li");
        const label = state.known ? PARTS[part] : `${PARTS[part]}, perhaps`;
        const text = words.map((i) => state.words[i]).join(" ");
        item.append(element("span", part, label), ` ${text}`);
        return item;
      }),
  );
}

function drawBoxes() {
  const typed = [...$("boxes").children].map((box) => box.value);
  const starts = new Set();
  state.lengths.reduce((at, length) => (starts.add(at), at + length), 0);
  $("boxes").replaceChildren(
    ...state.cells.map((letter, i) => {
      const box = element("input", starts.has(i) ? "word-start" : "");
      box.value = letter || typed[i] || "";
      box.readOnly = Boolean(letter);
      box.setAttribute("aria-label", `Letter ${i + 1} of ${state.cells.length}`);
      box.autocapitalize = "characters";
      box.spellcheck = false;
      return box;
    }),
  );
  $("check").hidden = state.finished;
}

function draw() {
  drawClue();
  drawBoxes();
  $("options").replaceChildren(
    ...state.options.map(({ id, label }) => {
      const button = element("button", "", label);
      button.type = "button";
      button.disabled = busy;
      button.addEventListener("click", () => turn(id, "", label));
      return button;
    }),
  );
}

function setBusy(on) {
  busy = on;
  for (const button of document.querySelectorAll("#session button, .masthead button")) {
    button.disabled = on;
  }
  $("progress").hidden = !on;
}

// --- talking to the server ---

async function watchProgress(id) {
  const began = Date.now();
  while (busy) {
    const { progress } = await api(`/api/sessions/${id}/progress`).catch(() => ({}));
    if (progress && busy) {
      const slow = Date.now() - began > SLOW_MS;
      const text = slow ? `${progress} (the free AI service can make me wait a minute)` : progress;
      if ($("progress").textContent !== text) $("progress").textContent = text;
    }
    await new Promise((resolve) => setTimeout(resolve, POLL_MS));
  }
}

async function turn(action, text = "", shown = text) {
  if (busy) return false;
  const focused = document.activeElement;
  const solving = action === "start" && !state.known;
  $("progress").textContent = solving ? "solving…" : "thinking…";
  setBusy(true);
  if (shown) addMessage({ kind: "user", text: shown });
  watchProgress(state.id);
  let done = false;
  try {
    const reply = await api(`/api/sessions/${state.id}/turn`, { action, text });
    state = reply.state;
    draw();
    reply.messages.forEach(addMessage);
    done = true;
  } catch (error) {
    addMessage({ kind: "error", text: error.message });
  }
  setBusy(false);
  // The button that had focus may be gone: don't leave keyboard users nowhere.
  if (!focused.isConnected || focused === document.body) $("message").focus({ preventScroll: true });
  return done;
}

async function open(started) {
  state = await started;
  $("welcome").hidden = true;
  $("session").hidden = false;
  $("chat").replaceChildren();
  $("boxes").replaceChildren();
  draw();
  $("options").replaceChildren(); // nothing to ask about until it has started
  if (!(await turn("start"))) draw(); // the server didn't answer: show "Try again"
}

async function startPractice() {
  if (busy) return;
  const seen = JSON.parse(sessionStorage.getItem(SEEN) || "[]");
  try {
    const started = await api("/api/practice", { seen });
    // All seen: the server starts again, and so does the list.
    const before = seen.includes(started.practice) ? [] : seen;
    sessionStorage.setItem(SEEN, JSON.stringify([...before, started.practice]));
    await open(started);
  } catch (error) {
    showWelcome();
    $("start-error").textContent = error.message;
  }
}

function showWelcome() {
  if (busy) return;
  $("session").hidden = true;
  $("welcome").hidden = false;
  $("start-error").textContent = "";
}

// --- events ---

$("start-practice").addEventListener("click", startPractice);
$("new-practice").addEventListener("click", startPractice);
$("new-own").addEventListener("click", () => {
  showWelcome();
  $("own-clue").focus();
});

$("own-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy) return;
  const form = event.target;
  $("start-error").textContent = "";
  try {
    const started = await api("/api/clue", {
      clue: $("own-clue").value,
      enumeration: $("own-enumeration").value,
      pattern: $("own-pattern").value,
    });
    form.reset();
    await open(started);
  } catch (error) {
    $("start-error").textContent = error.message;
  }
});

$("message-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = $("message").value.trim();
  if (!text || busy) return;
  $("message").value = "";
  if (!(await turn("message", text))) $("message").value = text;
});

$("answer-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (state.finished) return;
  const guess = [...$("boxes").children].map((box) => box.value).join("").toUpperCase();
  if (guess) turn("guess", guess, `My answer: ${guess}`);
});

// Typing in the boxes moves along, like a crossword.
function neighbour(box, by) {
  let next = box;
  do next = by > 0 ? next.nextElementSibling : next.previousElementSibling;
  while (next && next.readOnly);
  return next;
}

$("boxes").addEventListener("input", ({ target }) => {
  const letters = target.value.replace(/[^a-z]/gi, "").toUpperCase();
  target.value = "";
  let box = target;
  // Pasting (or a phone keyboard) can bring several letters at once.
  for (const letter of letters) {
    if (!box) return;
    box.value = letter;
    box = neighbour(box, 1);
  }
  if (letters && box) box.focus();
});

$("boxes").addEventListener("keydown", (event) => {
  const back = event.key === "Backspace" && !event.target.value;
  const by = event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" || back ? -1 : 0;
  if (!by) return;
  event.preventDefault();
  neighbour(event.target, by)?.focus();
});

$("boxes").addEventListener("focusin", ({ target }) => target.select());
