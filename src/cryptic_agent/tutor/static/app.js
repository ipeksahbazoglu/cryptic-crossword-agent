// The tutor's page. All text from the model or the user goes in with textContent.
"use strict";

const $ = (id) => document.getElementById(id);
const PARTS = { definition: "Definition", indicator: "Indicator", fodder: "Fodder" };
const OPEN = "open-session"; // the chat to carry on after a reload, when chats are saved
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

let state = null; // what the server last said about this chat and its clue
let drawn = ""; // the clue in the display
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
    error.state = data.state; // sent when this page was showing an old clue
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

function drawDisplay() {
  const { clue } = state;
  if (JSON.stringify(clue) === drawn) return; // don't read an unchanged clue out again
  drawn = JSON.stringify(clue);
  $("empty").hidden = Boolean(clue);
  $("open-clue").hidden = !clue;
  const [name, status] = !clue ? ["empty", ""]
    : clue.finished && clue.known ? ["solved", "Finished: this is the full parse."]
    : clue.finished ? ["guessed", "My best guess. I can't prove it."]
    : clue.known ? ["known", "I know how this one works."]
    : clue.started ? ["unproven", "Not proven: I only have thoughts on this one."]
    : ["unsolved", "I haven't worked this one out yet."];
  $("display").dataset.state = name;
  $("status").textContent = status;
  if (clue) {
    drawClue(clue);
    drawCells(clue);
  }
}

function drawClue({ words, enumeration, highlights, known }) {
  const partOf = {};
  for (const [part, places] of Object.entries(highlights)) {
    for (const i of places) partOf[i] = part;
  }
  // Neighbouring words with the same part share one highlight.
  const line = $("clue");
  line.replaceChildren();
  let run = null;
  words.forEach((word, i) => {
    if (run && partOf[i] === partOf[i - 1]) {
      run.textContent += ` ${word}`;
      return;
    }
    if (i) line.append(" ");
    run = element("span", partOf[i] ? `word ${partOf[i]}` : "", word);
    line.append(run);
  });
  line.append(" ", element("span", "length", `(${enumeration})`));

  $("legend").replaceChildren(
    ...Object.entries(highlights)
      .filter(([, places]) => places.length)
      .map(([part, places]) => {
        const item = element("li");
        const label = known ? PARTS[part] : `${PARTS[part]}, perhaps`;
        item.append(element("span", part, label), ` ${places.map((i) => words[i]).join(" ")}`);
        return item;
      }),
  );
}

function drawCells({ cells, lengths }) {
  const starts = new Set();
  lengths.reduce((at, length) => (starts.add(at), at + length), 0);
  $("cells").setAttribute(
    "aria-label",
    `Answer, ${cells.length} letters: ${cells.map((letter) => letter || "blank").join(", ")}`,
  );
  $("cells").replaceChildren(
    ...cells.map((letter, i) => {
      const cell = element("span", "cell", letter);
      cell.classList.toggle("filled", Boolean(letter));
      cell.classList.toggle("word-start", starts.has(i));
      return cell;
    }),
  );
}

function draw() {
  drawDisplay();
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
  for (const button of document.querySelectorAll("#tutor button, .masthead button")) {
    button.disabled = on;
  }
  $("options").hidden = on;
  $("progress").hidden = !on;
}

// --- talking to the server ---

async function watchProgress(id) {
  const began = Date.now();
  while (busy) {
    const { progress } = await api(`/api/conversations/${id}/progress`).catch(() => ({}));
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
  $("progress").textContent = "thinking…";
  setBusy(true);
  if (shown) addMessage({ kind: "user", text: shown });
  watchProgress(state.id);
  let done = false;
  try {
    const reply = await api(`/api/conversations/${state.id}/turn`, {
      action, text, session: state.clue?.session ?? null,
    });
    state = reply.state;
    if (state.saved) localStorage.setItem(OPEN, state.id);
    warn(reply.warning);
    draw();
    reply.messages.forEach(addMessage);
    done = true;
  } catch (error) {
    if (error.state) {
      state = error.state;
      draw();
    }
    addMessage({ kind: "error", text: error.message });
  }
  setBusy(false);
  scrollToEnd();
  // The button they pressed was disabled, or is gone: don't leave keyboard users nowhere.
  if ([document.body, focused].includes(document.activeElement)) {
    $("message").focus({ preventScroll: true });
  }
  return done;
}

function show(id) {
  for (const view of ["tutor", "stats"]) $(view).hidden = view !== id;
}

function warn(text) {
  $("warning").textContent = text;
  $("warning").hidden = !text;
}

async function openChat() {
  setBusy(true); // nothing may be sent until there is a chat
  const id = localStorage.getItem(OPEN);
  let problem = "";
  try {
    let chat = null;
    if (id) {
      try {
        chat = await api(`/api/conversations/${encodeURIComponent(id)}`);
      } catch (error) {
        if (error.status === 404) localStorage.removeItem(OPEN);
        else problem = error.message;
      }
    }
    chat ??= await api("/api/conversations", {});
    state = chat.state;
    draw();
    for (const message of chat.messages) addMessage({ ...message, kind: message.kind ?? message.from });
    if (problem) addMessage({ kind: "error", text: problem });
    setBusy(false);
    scrollToEnd();
  } catch (error) {
    addMessage({ kind: "error", text: error.message });
    $("progress").hidden = true; // still busy: there is nothing to talk to until a reload
  }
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

$("show-stats").addEventListener("click", showStats);
$("back").addEventListener("click", () => {
  show("tutor");
  $("message").focus();
});

$("message-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = $("message").value.trim();
  if (!text || busy) return;
  $("message").value = "";
  if (!(await turn("message", text))) $("message").value = text;
});

api("/api/info")
  .then(({ warning }) => warn(warning))
  .catch(() => {});
openChat();
