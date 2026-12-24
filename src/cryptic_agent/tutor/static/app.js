// The tutor's page. All text from the model or the user goes in with textContent.
"use strict";

const $ = (id) => document.getElementById(id);
const PARTS = { definition: "Definition", indicator: "Indicator", fodder: "Fodder" };
const SEEN = "seen-practice-clues"; // for this browser tab only
const OPEN = "open-session"; // to carry on after a reload, when chats are saved
const TECHNIQUES = {
  anagram: "Anagrams",
  charade: "Charades",
  hidden_word: "Hidden words",
  reversal: "Reversals",
  homophone: "Soundalikes",
  container: "Containers",
  deletion: "Deletions",
  acrostic: "First letters",
  alternation: "Alternate letters",
  double_definition: "Double definitions",
  cryptic_definition: "Cryptic definitions",
};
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
    const error = new Error(known ? data.detail : "Something went wrong. Please try that again.");
    error.status = response.status;
    throw error;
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
    warn(reply.warning);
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

function show(id) {
  for (const view of ["welcome", "session", "stats"]) $(view).hidden = view !== id;
  // The chat scrolls to the bottom, so there the warning sits with the pinned controls.
  document.querySelector(id === "session" ? ".controls" : "main").prepend($("warning"));
}

function warn(text) {
  $("warning").textContent = text;
  $("warning").hidden = !text;
}

function enter(next) {
  state = next;
  if (state.saved !== false) localStorage.setItem(OPEN, state.id);
  show("session");
  $("chat").replaceChildren();
  $("boxes").replaceChildren();
  draw();
}

async function open(started) {
  enter(await started);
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
  show("welcome");
  $("start-error").textContent = "";
}

async function resume() {
  const id = localStorage.getItem(OPEN);
  if (!id) return;
  setBusy(true); // nothing else may start while the last clue is being fetched
  try {
    const saved = await api(`/api/sessions/${encodeURIComponent(id)}`);
    enter(saved.state);
    for (const message of saved.messages) addMessage({ ...message, kind: message.from });
  } catch (error) {
    if (error.status === 404) localStorage.removeItem(OPEN);
    else $("start-error").textContent = error.message;
  }
  setBusy(false);
}

// --- progress ---

function technique({ technique: name, played, alone, needed, revealed, indicated, shares }) {
  const card = element("div", "box");
  card.append(element("h3", "", TECHNIQUES[name] || name));
  const clues = `${played} ${played === 1 ? "clue" : "clues"} played`;
  card.append(element("p", "", shares ? clues : `${clues}. Shares show after 5.`));
  const rows = [
    ["Solved without help", alone, "good"],
    ...(indicated ? [["Needed the indicator", needed, "hard"]] : []),
    ["Revealed", revealed, ""],
  ];
  for (const [label, count, tone] of rows) {
    const row = element("div", `stat ${tone}`);
    const share = shares ? ` (${Math.round((100 * count) / played)}%)` : "";
    row.append(element("span", "", `${label}: ${count} of ${played}${share}`));
    if (shares) {
      const bar = element("div", "bar");
      bar.setAttribute("aria-hidden", "true"); // the words above say it
      bar.append(element("i"));
      bar.firstChild.style.width = `${(100 * count) / played}%`;
      row.append(bar);
    }
    card.append(row);
  }
  return card;
}

async function showStats() {
  if (busy) return;
  show("stats");
  $("back").hidden = !state;
  const list = $("stats-list");
  list.replaceChildren();
  $("stats-title").focus();
  try {
    const { saved, techniques } = await api("/api/progress");
    if (!saved) {
      list.append(element("p", "", "Nothing is being saved at the moment, so there's nothing to count."));
    } else if (!techniques.length) {
      list.append(element("p", "", "Nothing here yet. Play a clue and it will start to fill up."));
    } else {
      list.append(...techniques.map(technique));
    }
  } catch (error) {
    list.append(element("p", "", error.message));
  }
}

// --- events ---

$("start-practice").addEventListener("click", startPractice);
$("new-practice").addEventListener("click", startPractice);
$("show-stats").addEventListener("click", showStats);
$("back").addEventListener("click", () => show("session"));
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

api("/api/info")
  .then(({ warning }) => warn(warning))
  .catch(() => {});
resume();
