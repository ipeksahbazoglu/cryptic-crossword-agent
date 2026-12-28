# Plan: PRs for several agents

Builds [spec.md](spec.md). Each row is one PR for one `pr-builder` agent, in its own worktree. One `pr-reviewer` (Opus) reviews each PR. The owner merges.

**Sonnet** gets work with a clear right answer. **Opus** gets work that sets a design others depend on, or needs judgement about clues.

## Before starting

1. Merge #40, which replaces the old rule. Everything below assumes it.
2. Close #36. It was built to the old rule and conflicts with #40. PR 6 covers its cases, so reuse its tests.
3. Decide on #29 (local model). Nothing here needs it, and PR 4 touches the same file.
4. Merge #42, the model gateway. It is PR 4 below, already built.

## Waves

PRs in a wave can run at the same time: no two edit the same source file. Merge a whole wave before starting the next.

| Wave | PR | Model | Needs | Owns |
|---|---|---|---|---|
| 1 | **1. Parse tree and evidence types** | Opus | #40 | new `agent/parse.py`, `agent/checks/__init__.py` |
| 1 | **2. Evaluation sets and the model-alone run** | Sonnet | #40 | `evaluation/`, `cli.py` |
| 1 | **3. Dictionary and pronunciation data** | Sonnet | #40 | `lexicon/` |
| 1 | **4. Free model gateway** | built in #42 | none | `llm/`, `config.py` |
| 1 | **5. Shorten `CLAUDE.md`** | Sonnet | #40 | `CLAUDE.md`, new `docs/architecture.md` |
| 2 | **6. Letter checks** | Sonnet | 1 | new `agent/checks/letters.py`, `tools/wordplay.py` |
| 2 | **7. Meaning checks** | Opus | 1, 3 | new `agent/checks/meaning.py` |
| 2 | **8. Sound checks** | Sonnet | 1, 3 | new `agent/checks/sound.py` |
| 2 | **9. Learn from scraped clues** | Opus | 1, 2, 3 | `extraction/`, `lexicon/`, `cli.py` |
| 3 | **10. Tree checker** | Opus | 6, 7, 8 | new `agent/check.py`, `agent/checks/structure.py` |
| 4 | **11. New solving loop** | Opus | 4, 9, 10 | `agent/solver.py`, `agent/assemble.py`, `cli.py`, `evaluation/` |
| 4 | **12. Tools and MCP server** | Sonnet | 10 | `agent/tools.py`, `mcp_server.py` |
| 5 | **13. `solve` and `explain` skills** | Opus | 11, 12 | `skills/solve/`, `skills/explain/`, new `explain/` |
| 5 | **14. `tutor` skill** | Sonnet | 12 | `skills/tutor/` |
| 5 | **15. Chatbot on the new core** | Opus | 11 | `tutor/` except `static/` |
| 6 | **16. Chat history and visual explanation in the page** | Sonnet | 13, 15 | `tutor/static/`, `tutor/web.py`, `tutor/store.py` |
| 6 | **17. The bundle** | Sonnet | 13, 14 | `.claude-plugin/`, `.mcp.json`, `packaging/`, `README.md` |
| 6 | **18. Similar solved clues as examples** | Opus | 9, 11 | new `agent/examples.py`, `agent/solver.py` |

Tests live beside what they test and belong to the same PR. From wave 2 on, a builder also updates its own section of `docs/architecture.md`.

**Longest chain:** 1 → 7 → 10 → 11 → 15 → 16. Delays there delay everything.

**Quota is shared.** Only one agent at a time may run an evaluation, or they will use up each other's allowance.

## Rules for every builder

- Read `CLAUDE.md`, `spec.md` and your brief. Open other files only as you need them.
- Edit only the files you own. If you need a change elsewhere, stop and report it.
- Write the failing test first. Use invented clues in tests, never scraped ones.
- No network or model calls in tests. Every past-clue lookup respects `exclude_urls`.
- Report evaluation numbers as they are, with the number of clues.
- Finish with ruff, mypy and pytest passing, then open the PR. Don't merge.

## Briefs

### 1. Parse tree and evidence types (Opus)

Define the types in the spec's "The parse": `Node`, `Definition`, `Parse`, `Evidence`, `CheckedParse`. Define the interface each check follows: node and context in, evidence out, looked up by technique. Write the strict JSON schema by hand, since providers accept a narrow dialect, and test that it matches. Convert old `Worksheet`s to the new type so later PRs can move over one at a time. A strict schema may not allow recursion on every provider, so also define a flat form (nodes with ids and child ids) and convert between the two.

**Done when:** the COATS tree in the spec survives a round trip through both forms, and a dummy check can be registered and called.

### 2. Evaluation sets and the model-alone run (Sonnet)

Add fixed development and test sets, chosen by seed and stored as clue keys only. No puzzle may appear in both. The test set uses puzzles after a given date. Add a run with no tools that asks for an answer and a parse. Report accuracy and fully backed share by technique, and requests per clue. Pin one model per run, and refuse to report a run whose rows used more than one. Runs must resume across days, since free quotas run out. Use the set sizes in the spec. Compare two runs clue by clue. Export the test puzzles' URLs so PR 9 can keep them out.

**Done when:** two saved runs can be compared with one command, and a test proves no puzzle is in both sets.

### 3. Dictionary and pronunciation data (Sonnet)

Add two pinned, checksum-verified sources and lookups for them: `define(phrase)` returns numbered entries, and `sounds(word)` returns pronunciations with their accent. Suggested sources are Open English WordNet, and Britfone with CMUdict as a fallback. Confirm each licence allows this use and record it in the README. Don't use BEEP: it is for research and development only. Also add the standard one-letter abbreviations still missing from `abbreviations.tsv` (over = O, hotel = H, uniform = U, quietly = P, the rest of the NATO alphabet), and a short table for the setter: I, me, my, I'm, I've.

**Done when:** `sounds` gives "scene" and "seen" a shared pronunciation, `define` handles plurals and past tenses, and CI still avoids large downloads.

### 4. Free model gateway (built in #42)

Groq first, then Gemini when Groq's quota runs out, switching mid-clue if needed. `CRYPTIC_AGENT_MODELS` sets the order or pins one model.

**Done when:** the owner has solved one clue with a real Gemini key, since the tests use a fake server.

### 5. Shorten `CLAUDE.md` (Sonnet)

Cut it to about one page: purpose, the one rule, commands, a map of the folders, and conventions. Move the rest to `docs/architecture.md`, one section per module, and drop anything the code no longer does. Remove pointers to files outside the repo.

**Done when:** it is under 80 lines, and every command in it has been run.

### 6. Letter checks (Sonnet)

Checks for anagram, hidden word, letter selection (now with middle and outer), reversal, deletion (including any fraction, from either end), substitution, moving a letter, and re-reading the answer as other words. Each works on a child node's letters, not just on clue words. A failure gives the nearest hint, such as "one letter short: E".

**Done when:** these are backed. "Celebrity rodents returning (4)": STAR is RATS reversed. "Headless animal in grain (3)": OAT is GOAT less G. "Rug at 50% off for vehicle (3)": CAR is half of CARPET, with a number in the instruction. Port the test cases from #36.

### 7. Meaning checks (Opus)

Checks for definitions, synonym parts, abbreviations and double definitions, using the three kinds of backing in the spec. Handle tense, number and part of speech. This is the PR that matters most: today's lookups miss 57% of definitions. Try a trimmed definition (without "say", "perhaps", "a") as weaker evidence, and label it so. Quotes must match a `define` entry exactly after normalising. Hints list the closest supported answers.

**Done when:** "Flat even (5)" backs LEVEL by both definitions, and an invented quote fails.

### 8. Sound checks (Sonnet)

Checks for homophones and spoonerisms, comparing sounds with British pronunciations first. Treat common British mergers as equal, and record which accent matched. If a word has no pronunciation, return `no_tool`, not `failed`.

**Done when:** "View reportedly noticed (5)" backs SCENE from SEEN, and an unknown word gives `no_tool`.

### 9. Learn from scraped clues (Opus)

Load scraped clues into the lexicon with their source, leaving out the test puzzles from PR 2. Use the blogger's formatting where it is clear. Where it isn't, a model turns the explanation into a parse. Until PR 10 lands, keep a parse only if its letters build the blogger's answer. Model extraction runs in small daily batches and stops when quota is low. Make updates incremental, and make every row removable by puzzle.

**Done when:** no test puzzle's URL is in the lexicon, a second run adds nothing, and a hand check of 50 extracted parses is in the PR with its error rate.

### 10. Tree checker (Opus)

Add `check_parse()`: walk the tree, run each node's check, join charades and containers, handle reordering and &lit, and check that every clue word has a role. Note a word used twice rather than failing it. Return a `CheckedParse` with a status from the spec. Leave `verify.py` in place until PRs 11, 12 and 15 have moved off it.

**Done when:** the spec's COATS example is valid, a reversed container is valid, and every `verify.py` test that still applies passes against it.

### 11. New solving loop (Opus)

Implement gather, propose, check, repair, answer. Two repairs at most, using the hints, and 5 requests or fewer for a typical clue. Run model alone and model with tools on the development set, then try it without the code-only shortcut. Run the test set once.

**Done when:** the PR shows model alone against model with tools. If the tools don't raise accuracy, say so: their value is then evidence and explanation, and the owner decides what to do.

### 12. Tools and MCP server (Sonnet)

Offer `check_parse`, `define`, `sounds` and the new letter tools through the shared registry. Rewrite tool descriptions to say when to use each one. Keep results short. Mark the old `verify_parse` as deprecated.

**Done when:** an MCP client can solve and check a clue from start to finish using only the server.

### 13. `solve` and `explain` skills (Opus)

`solve` replaces the current skill. For `explain`, code turns a `CheckedParse` into ordered explanation steps as JSON, and a fixed template draws them as described in the spec. The model may word the captions, but can't add facts that aren't in the evidence.

**Done when:** the owner approves the look on five clues of different techniques, on a phone and a laptop.

### 14. `tutor` skill (Sonnet)

Coach one clue: definition, then indicator, then fodder, then assembly. Give one hint per turn, let the user lead, and don't reveal the answer unless asked. Reuse the wording that already works in `tutor/prompts.py`.

**Done when:** ten scripted conversations, including attempts to fish for the answer, are in the PR with no early reveal.

### 15. Chatbot on the new core (Opus)

Move the tutor to `CheckedParse` and the new solver. Keep the leak checks, the saved chats and the reading step. Old saved sessions must still open. Remove `verify.py` and `Worksheet` once nothing uses them; this PR may edit those files too.

**Done when:** the existing tutor tests pass, and a chat saved before the change opens after it.

### 16. Chat history and visual explanation in the page (Sonnet)

Add a list of past chats to open, search and delete. Show the `explain` template when a clue is finished.

**Done when:** it works after a restart, on a phone-sized screen, and without a database.

### 17. The bundle (Sonnet)

Package the skills and server as a plugin and a `.mcpb` file. First use downloads the data, with progress and a clear error if it fails. Add install steps for Claude Code, Claude Desktop and any other MCP client.

**Done when:** `claude plugin validate` passes, a clean machine goes from install to a solved clue by following the README, and the package holds no scraped text.

### 18. Similar solved clues as examples (Opus)

Find a few solved clues that share an indicator, definition or technique, and show them to the solver. Keep it only if the development set improves.

**Done when:** the PR reports the change by technique, with test puzzles left out of the examples.

## Running it

For each wave:

1. Start one builder per PR with its brief and the rules above. Pass `model: opus` where the table says Opus, as `pr-builder` defaults to Sonnet.
2. When a PR opens, start one reviewer with the same brief.
3. Send findings back to the same builder. After two rounds, bring it to the owner.
4. Once the wave is merged, run the evaluation and note the result here.

| Wave | Development set | Test set | Requests per clue |
|---|---|---|---|
| Baseline | | | |
