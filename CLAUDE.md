# CLAUDE.md

Guidance for coding agents working in this repository.

## Project

An agent that solves UK cryptic crossword clues and shows the evidence for each answer. It has a command-line solver, an MCP server and a tutor in the browser.
The owner is building it to learn LLM engineering, CI/CD and git practice. It runs on free model tiers only.

## The one rule

**Every part of an answer must rest on a tool's output.** Occasional wrong answers are acceptable; an answer with a part no tool backs must not be called confirmed.
The model's own confidence never counts. Don't loosen the checks in `agent/verify.py` without tests: they are what this rule rests on.

## Who does what

- The owner makes the design decisions, and reviews and merges the PRs.
- Agents write the code: one PR for each brief, editing only the files it owns. Never merge, force-push or push to `main`.
- If the evidence contradicts an agreed rule or brief, stop and report it. Don't invent a new rule.

## Commands

```bash
uv sync                                       # install dependencies; do this first
uv run ruff check . && uv run ruff format --check .
uv run mypy src tests                         # strict
uv run pytest                                 # database tests need Postgres, and skip without it
uv run pytest tests/agent/test_verify.py::test_unexplained_clue_word   # one test
uv run pre-commit run --all-files             # needs `uv sync` first
uv run cryptic-agent --help                   # scrape|ingest|solve|mcp|chat|db|eval
uv run cryptic-agent ingest                   # download the sources and build the lexicon (large download)
uv run cryptic-agent scrape --category guardian        # fetch explained clues; reruns get only new posts
uv run cryptic-agent solve --clue "Senator arranged crime" --enumeration 7   # [--pattern T?E?S?N] [--tokens]
uv run cryptic-agent chat                     # the tutor at http://127.0.0.1:8000
uv run cryptic-agent mcp                      # the tools over MCP (stdio)
uv run cryptic-agent db migrate               # the tutor's Postgres tables; `db prune` deletes old chats
uv run cryptic-agent eval --n 30 --seed 42    # spends model quota; resumes; add --report-only to only read it
uv sync --group demo                          # then open demos/*.ipynb
```

`solve`, `chat` and `eval` (not with `--report-only`) need `GROQ_API_KEY` or `GEMINI_API_KEY`: see `.env.example`. Spend no model quota unless your task says so.
Data lives in `data/`, or in `CRYPTIC_AGENT_DATA_DIR`. A new worktree has no data.

## Map

- `src/cryptic_agent/agent/`: the solver, its tools and the checks on a parse.
- `src/cryptic_agent/llm/`: model clients and the gateway between free tiers.
- `src/cryptic_agent/lexicon/`: downloads the reference data, builds it into SQLite and looks things up.
- `src/cryptic_agent/tools/`: the dictionary and the letter checks.
- `src/cryptic_agent/tutor/`: the browser chat.
- `src/cryptic_agent/scraper/`: fetches Fifteensquared posts.
- `src/cryptic_agent/extraction/`: reads clues out of those posts.
- `src/cryptic_agent/evaluation/`: scores the solver on scraped clues.
- `src/cryptic_agent/*.py`: CLI, settings, MCP server and shared helpers.
- `tests/`: mirrors `src/cryptic_agent/`. `demos/`: notebooks. `docs/`: see below. `.claude/`: agent definitions and the solve skill.

## Conventions

- The repo is public. Never commit scraped data or anything from `data/`, and never put scraped clues in tests or `tutor/data/practice.json`. Invent clues.
- Evaluation must pass `exclude_urls` to every past-clue lookup, or the solver can look up the clue under test.
- The MCP server must never write to stdout, which carries the protocol. Log to stderr.
- Tests never use the network or a model. Use `ScriptedLLM` or a mock transport.
- Never edit an applied migration in `tutor/migrations/`; add a new one.
- Commit with Conventional Commits. CI must pass before a merge into `main`.
- Stacked PRs: merge the lower one, retarget the next to `main`, then delete the merged branch. Deleting it first makes GitHub close the dependent PR.

## More

| Read | When |
|---|---|
| [docs/spec.md](docs/spec.md) | before deciding what something should do: the goal, the parse, the rule and the techniques |
| [docs/plan.md](docs/plan.md) | before starting a PR: your brief, the files you own and the rules for builders |
| [docs/architecture.md](docs/architecture.md) | before changing a module: read its section, and update it with the change |
| [docs/harness-internals.md](docs/harness-internals.md) | to follow the solver, the checks or a tutor turn function by function |
| [docs/tutor-scope.md](docs/tutor-scope.md) | before changing how the tutor behaves: its flows, rules and data retention |
