# Architecture

What each module does, and why. One section per folder or module, so update only your own.
[harness-internals.md](harness-internals.md) walks through the solver, the checks and the tutor function by function, with examples.

## How the pieces fit

- **Solving:** `lexicon/` builds reference data, then `agent/` solves a clue with it. The CLI, `tutor/` and `mcp_server.py` sit on top.
- **Measuring:** `scraper/` fetches blog posts, `extraction/` reads the clues out, and `evaluation/` scores the solver on them.
- Scraped clues are used only for evaluation. The past clues the solver looks up come from a third-party dataset.
- Each stage reads the previous one's output from `data/` (gitignored; `CRYPTIC_AGENT_DATA_DIR` overrides it).

## agent/

The solver. Its rule: every part of an answer rests on a tool's output.
[Sections 1 to 8 of the harness guide](harness-internals.md#1-the-objects-that-move-through-the-system) cover it in detail.

### The ladder (`solver.py`)

`Solver(strategy="tiered")` escalates to save tokens. A later tier runs only if the earlier one isn't confirmed.

| Tier | What runs |
|---|---|
| 0 | code only (`assemble.py`): no model call |
| 1 | one strict-schema model call with the fast pass's finds; skipped when it found no wordplay |
| 2 | the tool loop, at most `MAX_ROUNDS` (8), answering through `submit_answer` |

- Tier 1 is skipped without wordplay because, measured, it cost about 4,500 tokens per hard clue and confirmed nothing.
- Tier 2 is told why tier 1 wasn't confirmed, and a repeated tool call gets a reminder instead of running again.
- If tier 2 fails, or its answer doesn't fit while tier 1's did, tier 1's worksheet and verdict are returned.
- `RateLimitedError` is always raised: running out of quota says nothing about the clue.
- `strategy="agent"` goes straight to tier 2, for comparisons.
- Every thought, tool call and model call is a `Step`.

### Code-only finds

- `fastpass.py`: definition spans at either end (past answers, thesaurus) and wordplay from the clue's own letters. It never confirms anything.
- `assemble.py`: tier 0 writes a worksheet from a strong fast-pass candidate with a recognised indicator, or from a charade or container.
  It must pass `verify()`, and exactly one answer may survive: choosing between two takes judgement.
- `charade.py`: parts joined in clue order (CAR + PET = CARPET), each backed by a lookup. Its `charade_words` must split a clue as `normalize_phrase` does.
- `container.py`: one part's letters inside the other's (C(O)AT = COAT), plus an indicator that past clues used for a container.
  Direction is never assumed ("in" and "about" go both ways), so both ways round are tried.

### The parse and the checks

- `worksheet.py`: the model's parse of a clue. The JSON schema is written by hand because providers' strict mode accepts less than pydantic emits; a test keeps the two in step.
- `verify.py`: code re-checks the worksheet and returns **confirmed**, **pencilled** (fits, but a part has no tool behind it) or **unsure** (doesn't fit).
  Its docstring lists what confirmed requires.
- A check is `True`, `False` or `None` ("no tool can tell"). Only `True` counts towards confirmed.
- A lookup must link each definition to the answer, because letters don't give meaning ("Star back for planet" is RATS).
- No tool covers a homophone, a double or cryptic definition, or a sign or number in the fodder, so these stay pencilled.
- A deletion is never `False`: its letters may come from a synonym that code can't see.

### Tools and token costs

- `tools.py`: `Toolbox` declares each tool once. `run()` turns bad arguments into an error result the model can read, and passes `exclude_urls` to past-clue lookups.
- `ledger.py`: each model call's tokens, hidden reasoning included. `solve --tokens` and `demos/03_tokens.ipynb` show it.

## llm/

Free tiers only. The solver and tutor know just the `LLMClient` protocol in `client.py`: OpenAI-style messages in, a `Completion` out.

- `gateway.py`: `make_gateway()` is what the CLI uses. Models are tried in `config.models()` order, skipping those with no API key.
  - `RateLimitedError` rests that provider for `REST_SECONDS` and tries the next.
  - `RequestTooLargeError` moves on for that request only. Other errors go to the caller.
  - `CRYPTIC_AGENT_MODELS` sets the order, or pins one model, which a fair evaluation needs.
- `client.py`: `GroqClient` paces itself with `TokenBudget`, from the `x-ratelimit-*` headers, and waits out a per-minute limit once. `ScriptedLLM` is the test fake.
- `gemini.py`: Gemini refuses a history without its own signature on tool calls (`ToolCall.extra`), so calls another model made get a placeholder.
  `GroqClient` strips both. Gemini's JSON is checked here, and small reply limits are raised because hidden thinking counts towards them.

| Error | What the caller does |
|---|---|
| `StructuredOutputError`, `InvalidToolCallError` | retry, or tell the model |
| `RequestTooLargeError` | shorten the request: waiting won't help |
| `RateLimitedError` | stop and resume later |
| `LLMError` (parent of the rest) | give up on this clue or turn |

Groq free tier, per model, none of it set in code: 8,000 tokens and 10 requests a minute, 100 requests a day (seen in Groq's response headers on 25 December 2026)
and 200,000 tokens a day, which no header reports. Requests are the tighter limit: a hard clue can take 14.
Groq has no embeddings API, so any embeddings must be local.

## lexicon/

Third-party reference data: the solver's experience.

- `sources.py` pins each source to a URL and SHA-256 and downloads it to `data/lexicon/sources/`.

| Source | What | Licence |
|---|---|---|
| UKACD | word list | BSD-style |
| Moby Thesaurus | related terms | public domain |
| George Ho's cryptics dataset | about 660,000 past clues, with definitions, charades and indicators | ODbL |

- Nothing in `data/` is committed: the repo is public, and ODbL requires a published derived database to be ODbL too.
- `build.py` makes one SQLite file. Each mined row keeps `clue_ref`, which leads to `clue_refs.source_url`.
- `store.py`: `definition_answers`, `abbreviations` and `indicator_types` return support counts; `synonyms` returns plain terms.
- `exclude_urls` hides puzzles from those past-clue lookups (not from the thesaurus, which isn't mined from puzzles). `clue_urls` finds reprints of a clue.
- Mined abbreviations need 3 or more clues, which filters noise like `a → GR`. The hand-checked `data/abbreviations.tsv` always counts.
  `data/indicators.tsv` adds indicators the mined data lacks. Run `ingest` again after changing the abbreviations; indicators are read directly.
- `wordlist.py`: some UKACD entries lost their accents upstream. `build.py` restores one only when exactly one attested word fits, so a repair can't add a non-word.

## tools/

Pure checks on letters, returning frozen pydantic results.

- `dictionary.py`: `Dictionary.load()` is UKACD, plus well-attested past answers and repaired entries once the lexicon is built. Lookup and anagrams are one step each.
  It is passed in, not kept as a global, so tests can use a small one.
- `wordplay.py`: anagrams, hidden words, reversals, letter selection, pattern matching, and `check_answer`, which accepts a phrase whole or word by word.

## tutor/

A chat that helps the user solve a clue. [tutor-scope.md](tutor-scope.md) says how it should behave;
[sections 9 and 10 of the harness guide](harness-internals.md#9-the-tutor-tutorchatpy) follow a turn through the code.

### Modules

- `chat.py`: conversations (one chat, many clues; each clue is a `Session`) and the turn loop. It knows nothing about the web.
- `web.py`: the FastAPI layer. Only local host names are accepted. A turn made on a clue that is no longer open gets a 409.
- `static/`: the page. All colours are variables at the top of `style.css`.
- `prompts.py`: what the model is told. `highlight.py` finds the clue words to light up.
- `practice.py`, `data/practice.json`: built-in practice clues, our own inventions.

### Who decides what

**The model understands, reasons and talks; code does string work, lookups and state.**

- A typed message usually costs two calls: `_read` (strict schema: what do they want?) and the reply. `_Doing` acts on the reading in between.
  Keep that a forced choice: offered as optional tools, the model skipped them, and once solved a typed clue out loud.
- Code doesn't trust the reading. `typed.py` checks that an own clue, its length and letters were really typed, and a guess counts only if it is in the message.
- A step holding a clue typed with its length opens it, whatever the step is called. So does a clue ending in "(5)" that no step holds.
  Both were added after misreadings seen live.
- Code introduces every new clue, because the model once introduced one it had made up.
- A typed request for the answer gets a fixed question first (`SHALL_I`), since a misreading can't be undone. The button reveals at once.
- Only `verify` turns an unknown parse into a known one, which is what offers the parts.
- `leaks.py` keeps unsolved answers, including those of clues left unfinished, out of replies. A made-up clue or a tool's name is caught too:
  one rewording, then a fixed sentence.

### Saving (`store.py`)

- All the SQL is here. Postgres at `CRYPTIC_AGENT_DATABASE_URL`; the schema is in `migrations/`.
- A failed write only logs a warning, and statements and connections time out, so the database never costs the user a turn.
  Without a database the chat runs in memory.
- Chats over 3 months old are pruned, at start too.
- The database tests use a real Postgres and skip without one, unless `CRYPTIC_AGENT_TEST_DATABASE_URL` names a server.

## scraper/

- `client.py`: the site's WordPress REST API, at most 1 request a second, with a User-Agent and retries on 429 and 5xx. Clock and sleep are injectable.
- `clean.py`: pure HTML to `RawPost`. Bloggers mark clue parts with formatting, so bold, `<u>` and `<color=red>` are kept; plain markdownify would drop them.
- `scrape.py`: merges posts into the existing file by ID. Without `--pages` it stops at the first post already saved.

## extraction/

`table_parser.py` turns a post into `ParsedClue`s with plain code, no model.

- It reads two layouts, tables and paragraphs, recognising cells by content, since layouts vary by blogger and era.
- Underlined words are taken as the definition and coloured words as the indicator. It doesn't read a blogger's legend.
- A row whose answer doesn't fit the enumeration is skipped rather than guessed.

## evaluation/

`run.py` scores the solver on scraped clues.

- The sample is seeded and spread evenly across the blogger's wordplay labels, so rare kinds aren't drowned out.
- Each result is appended to `data/runs/<name>.jsonl` as it finishes, so a run that stops on quota resumes.
- Each clue's own puzzle, and any other that printed the same clue, is passed as `exclude_urls`.
- The default run name includes the flags that change solving (`cli.py`), or a second run would report the first one's rows. Keep it that way for new flags.
- Compare runs with the same `--n` and `--seed`.

## mcp_server.py

`cryptic-agent mcp` serves the tools over MCP (stdio), so the client's model does the reasoning.

- `fast_pass`, `verify_parse` (the only route to "confirmed"), every `Toolbox` tool from the same registry, so the two can't drift, and a `solve_cryptic` prompt.
- It uses the SDK's low-level `Server` (mcp 2.x, where `FastMCP` no longer exists). The SDK doesn't validate arguments, so `call_tool` does.
- Nothing may write to stdout.
- `.mcp.json` registers it for Claude Code. `.claude/skills/solve-cryptic/` takes a whole clue, which the prompt can't there: Claude Code splits its arguments on spaces.

## cli.py and config.py

- Nothing happens at import time, and settings are read through functions, so tests can change the environment.
- `cli.py` loads the `.env` found from the current directory upwards. Each handler returns an exit code; the logic lives in its own module.
- `config.py` holds model names, data paths, API keys and the database URL.

## models.py and jsonl.py

- `models.py`: `RawPost`, and the text helpers `normalize_answer`, `normalize_phrase` and `enumeration_lengths`. Use them, so every module splits words the same way.
- `jsonl.py`: typed reading with `file:line` errors, atomic writing, and appending for jobs that resume.

## Tests, hooks and CI

- `tests/conftest.py` builds a miniature lexicon from tiny copies of the sources.
- `.pre-commit-config.yaml`: file hygiene, notebook output stripping (which keeps scraped text out of the repo), ruff and mypy.
- CI (`.github/workflows/ci.yml`): `uv sync --locked`, ruff, mypy, `ingest --source ukacd`, then pytest with Postgres.
  It never downloads the large dataset, so the tests that need the real lexicon skip there.
- The `ci-gate` ruleset protects `main`: CI must pass, and force pushes and deletion are blocked.
