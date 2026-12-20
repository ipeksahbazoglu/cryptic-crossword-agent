# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

An agent that solves UK cryptic crossword clues by searching a store of real, already-explained clues scraped from Fifteensquared, then verifying candidate answers mechanically. The owner is building it to learn LLM engineering, CI/CD and git practice. Claude writes the code; the owner makes the design decisions and reviews and merges the PRs.

The design comes from `../CLAUDE_CODE_HANDOFF.md`. Its "Repo state" section is out of date; this file and the code are current. `../cryptic-agent-code/` is an earlier proof of concept built on a flat schema. It is superseded, so use it only as a reference, never as a template.

## Commands

```bash
uv sync                                        # install deps + dev group into .venv
uv run cryptic-agent --help                    # CLI: scrape|ingest|solve|eval
uv run cryptic-agent scrape --category guardian/quick-cryptic   # -> data/raw/*.jsonl; reruns fetch only new posts
uv run cryptic-agent solve --clue "Senator arranged crime" --enumeration 7 [--pattern T?E?S?N]
uv run cryptic-agent eval --n 60 --seed 42 --name baseline   # resumable; results in data/runs/<name>.jsonl
uv run cryptic-agent eval --n 60 --seed 42 --name baseline --report-only
uv sync --group demo                           # then open demos/*.ipynb (kernel: .venv); outputs are stripped on commit
uv run ruff check . && uv run ruff format --check .
uv run mypy src tests                          # strict, with the pydantic plugin
uv run pytest                                  # tests never hit the network or an LLM
uv run pytest tests/agent/test_verify.py::test_unexplained_clue_word   # single test
uv run pre-commit run --all-files              # hooks call .venv/bin tools, so run `uv sync` first
uv run cryptic-agent ingest                    # download sources (checksum-verified) + build data/lexicon/lexicon.sqlite (~1 min)
```

CI (`.github/workflows/ci.yml`) runs `uv sync --locked`, ruff, `mypy src tests`, runs `cryptic-agent ingest --source ukacd` (CI never downloads the 187 MB dataset, so real-lexicon tests skip there), and runs pytest. The `ci-gate` ruleset protects `main` only: CI must pass, and force pushes and deletions are blocked. Commits follow Conventional Commits. For stacked PRs, merge the lower PR, retarget the next one to `main`, and only then delete the merged branch; deleting it first makes GitHub close the dependent PR.

## Architecture

The pipeline is **scrape → parse → (ingest the lexicon) → solve → eval**. Each stage reads the previous stage's output from `data/` (gitignored; override with `CRYPTIC_AGENT_DATA_DIR`).

- **`models.py`:** the shared text helpers (`normalize_answer`, `normalize_phrase`, `enumeration_lengths`) and `RawPost`. Parsed clues are `ParsedClue` (`extraction/table_parser.py`); the solver's answer is a `Worksheet` (`agent/worksheet.py`).
- **`jsonl.py`:** typed `read_jsonl(path, Model)` with `file:line` errors, an atomic `write_jsonl`, and `append_jsonl` for resumable jobs.
- **`scraper/`:** `client.py` is a WordPress REST client that limits itself to 1 request/s (with an injectable clock and sleep), sends a User-Agent, and retries 429/5xx via urllib3 `Retry`. `clean.py` is pure HTML→`RawPost` conversion. `scrape.py` merges posts into the existing file by ID. **Bloggers mark clue parts with formatting.** For example, the Quick Cryptic legend says "the definition is in bold and underlined, the indicator is in red". `clean.py` keeps that formatting as `**bold**`, `<u>…</u>` and `<color=red>…</color>`, which plain markdownify would drop. It records formatting, not meaning: extraction reads each blogger's own legend.
- **`lexicon/`:** third-party reference data, the solver's "experience".
  - `sources.py` pins each source to a URL and SHA-256 and downloads it to `data/lexicon/sources/`. Nothing in `data/` is committed: the repo is public, and ODbL requires any published derived database to be ODbL too.
  - Sources: UKACD (word list, BSD-style), Moby Thesaurus (public domain), and George Ho's cryptics dataset (660k past clues with definitions, charades and indicators; ODbL).
  - `build.py` turns them into one SQLite file. Every mined row keeps `clue_ref` → `clue_refs.source_url`. `store.Lexicon` answers `definition_answers`, `synonyms`, `abbreviations` and `indicator_types` with support counts, and its `exclude_urls` hides given puzzles from every lookup. **Evaluation must use `exclude_urls`**, or the solver can look up the clue under test.
  - About 1,300 UKACD entries lost their accents upstream ('pr\ufffdcis'). They are restored only when exactly one attested word fits the pattern, never guessed, so a repair can never add a non-word.
  - Mined abbreviations need 3+ supporting clues, which filters noise like `a → GR`. `lexicon/data/abbreviations.tsv` is a hand-checked list that always counts (it adds "one → I", which the data misses).
- **`tools/`:** the verification tools. `Dictionary.load()` (UKACD + well-attested past answers + repaired entries; 99.7% of real answers) gives O(1) membership and anagram lookup, indexed by sorted letters, and is passed in rather than kept as a global. `wordplay.py` has `find_anagrams`, `check_hidden_word`, `check_answer` (which checks multi-word answers word by word) and `reverse_letters`. Each returns a frozen pydantic result.
- **`evaluation/run.py`:** a seeded sample of scraped clues, spread evenly across the blogger's wordplay labels; each result is appended to `data/runs/<name>.jsonl` as it finishes, so an interrupted run resumes; each clue's own puzzle, and any other puzzle that printed the same clue text, is passed as `exclude_urls`. The report's key number is **CONFIRMED BUT WRONG**, which must stay 0. Compare runs with the same `--n --seed` to measure a change.
- **`mcp_server.py`:** `cryptic-agent mcp` serves the tools over MCP (stdio) for Claude: `fast_pass`, `verify_parse` (the only route to "confirmed") and every `Toolbox` tool, generated from the same registry so the Groq agent and MCP can't drift, plus a `solve_cryptic` prompt. Built on the SDK's low-level `Server` (mcp 2.x; `FastMCP` no longer exists). The SDK does not validate arguments, so `call_tool` checks each against its schema with jsonschema. **Nothing may write to stdout** (it carries the protocol): log to stderr. `.mcp.json` registers it for Claude Code, and `.claude/skills/solve-cryptic/` is the `/solve-cryptic <clue> (<enum>)` command: Claude Code splits MCP prompt arguments on spaces, so the prompt can't take a whole clue there.
- **`config.py` / `cli.py`:** nothing happens at import time. The CLI loads `.env` from the current directory, and each handler returns an exit code.

**`agent/`: the solver**, built so it is never confidently wrong.
  - `tools.py`: `Toolbox` declares each tool once (name, description for the model, JSON parameters, function) over the dictionary and lexicon; `run()` returns compact JSON and turns bad calls into error results the model can read. `exclude_urls` flows into every lexicon lookup.
  - `solver.py`: `Solver(strategy="tiered")` escalates to save tokens: **tier 0** code only (`assemble.py`: a STRONG fast-pass candidate with a recognised indicator, all leftover words in `LINK_WORDS`, or a charade on strict evidence; verified, and exactly one such answer, else escalate), **tier 1** one strict-schema call with the fast-pass evidence (skipped when the fast pass found no wordplay at all), **tier 2** the tool loop (at most `max_rounds`, answering via the `submit_answer` tool, told why tier 1 wasn't confirmed, and nudged rather than re-run when it repeats a tool call). A later tier runs only if the earlier one isn't confirmed. `strategy="agent"` goes straight to tier 2, for comparisons. `SolveResult.tier` records where it was answered; every thought and tool call is a `Step`.
  - `worksheet.py`: the model's full parse of the clue (definitions with positions, wordplay steps with indicator, fodder and produced letters, link words). The schema is hand-written for providers' strict mode; a test keeps it in sync with the pydantic model.
  - `fastpass.py`: code-only candidates found before the model starts: definition spans at either end (past answers, thesaurus; a trailing 's also tried as "is") and wordplay from the clue's letters (anagrams, boundary-crossing hidden words, acrostics, alternations, literal reversals) with neighbouring indicators. A candidate is STRONG when a definition span and a separate wordplay span agree. Its summary opens the model's first message (`Solver(fast_pass=False)` / `--no-fast-pass` turns it off). It never confirms anything itself.
  - `ledger.py`: every model call is a `"call"` step carrying its `Usage` (prompt, completion, and `reasoning_tokens`, the model's hidden thinking). `ledger(result)` lists them with a running total; rejected calls appear as rows with unknown cost. `solve --tokens` and `demos/03_tokens.ipynb` show it. Measured on a hard clue: about half the tokens are reasoning, and the worksheet calls are the most expensive.
  - `charade.py`: explains an answer as parts joined in clue order (CAR + PET = CARPET) from lexicon evidence. **Accepting is strict**: `accepted_answers` (the definition: past clues only) and `accepted_letters` (a part: a past clue, an abbreviation, or one clue word of up to 3 letters as is) are the only place that decides it. **Looking for rivals is loose**: the thesaurus counts too. Making the rival search strict would weaken the rule, not tighten it.
  - `verify.py`: code re-checks the worksheet. **confirmed** needs all of: the answer fits the enumeration (and `--pattern`) and is a real word; the definitions sit where claimed; at least one wordplay step is verified mechanically and none fails; the pieces the steps produce join into the answer; every clue word is used exactly as often as it appears (counted, so no word plays two roles; &lit is the one exception); the model claimed confirmed; and, **if the same wordplay could have made a different real word** (SORE, ORES, ROES from "rose"), the lexicon links the definition to this answer (respecting `exclude_urls`). A worksheet with a charade step also needs: every step a charade with strict evidence, one definition with strict evidence, only link words left over, and no rival answer. Otherwise **pencilled** (fits, not proven) or **unsure** (doesn't fit). Don't loosen these rules without tests: they are what "never confidently wrong" rests on.

**LLM provider: Groq free tier**, model `openai/gpt-oss-120b` (`config.MODEL`; key in `.env` as `GROQ_API_KEY`). `llm/client.py` defines a provider-neutral `LLMClient` protocol (OpenAI-style messages in, `Completion` with text, tool calls, usage and the model's separate `reasoning` out). `GroqClient` implements it: it paces requests with `TokenBudget` using the `x-ratelimit-*` headers (free tier: 8,000 tokens/min, 1,000 requests/day, and **200,000 tokens/day**, which no header reports: about 40 solves a day), and the SDK retries 429/5xx. Errors are typed: `LLMError` > `StructuredOutputError` / `InvalidToolCallError` (recoverable; the solver retries or tells the model) / `RateLimitedError` (out of quota: the solver re-raises it and evaluation stops so it can resume, never recording it as a clue's result). Tests use `ScriptedLLM` or an `httpx.MockTransport`, never the real API. Groq has no embeddings API, so any embeddings must be local.
