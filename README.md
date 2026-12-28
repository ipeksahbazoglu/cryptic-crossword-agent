# cryptic-crossword-agent

An agent that solves UK cryptic crossword clues, with every part of its answer
backed by a tool's output.

```
$ cryptic-agent solve --clue "Mountain observed in severe storm" --enumeration 7

ANSWER: EVEREST  [CONFIRMED]  (tier 0: code only)
  definition: 'Mountain' (start)
  wordplay:   hidden_word of 'severe storm', indicator 'observed in' -> EVEREST
checks:
  [  ok] answer fits: 7 letters for (7)
  [  ok] real word: in the dictionary
  [  ok] definition 'Mountain': at the start
  [  ok] wordplay: hidden_word of 'severe storm': hidden there
  [  ok] every word has a role: all words accounted for
cost: 0 requests, 0 tokens
```

## How it works

A cryptic clue has two halves that lead to the same answer: a **definition** at
one end, and **wordplay** (an anagram, a hidden word, first letters…) made from
the other words. The solver works like a careful human:

1. **Fast pass (code, no AI).** Looks for quick wins: anagrams of neighbouring
   words, hidden words, first letters, and what each end of the clue has meant in
   660,000 past clues.
2. **Tier 0: code only.** If both halves are found and agree, code writes the
   whole explanation. No AI call, no cost.
3. **Tier 1: one AI call.** If code found the wordplay but not the definition,
   the model is asked once to finish the parse.
4. **Tier 2: the agent.** Otherwise the model reasons with tools (anagram and
   hidden-word checks, past definitions, abbreviations, indicators).
5. **Verify (code, always).** Whatever tier produced the answer, code checks it:
   right length, a real word, the definition really at one end, the wordplay
   really works, every clue word used exactly once, and past clues or the
   thesaurus linking the definition to the answer.

The verdict is **confirmed** (a tool backs every part), **pencilled** (it fits, but
no tool backs some part) or **unsure**. The model's own confidence never
decides it.

## Setup

Needs Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                        # install
uv run cryptic-agent ingest    # download the word list and build the lexicon (~1 min, ~500 MB)
echo "GROQ_API_KEY=gsk_..." > .env   # a free key from https://console.groq.com/keys
echo "GEMINI_API_KEY=..." >> .env     # optional, a free key from https://aistudio.google.com/apikey
```

### Models

Everything runs on free tiers. The gateway uses Groq until its quota runs out, then moves to
Gemini, even in the middle of a clue, and tries Groq again after 15 minutes. With one key it
uses that model alone. `CRYPTIC_AGENT_MODELS` changes the models or their order, and naming one
pins it. `eval` always uses just one (see [Measuring it honestly](#measuring-it-honestly)).

- **Limits:** Google sets free limits per project and changes them often.
  [AI Studio](https://aistudio.google.com) shows yours.
- **Staying free:** use a Google project without billing. With billing on, Gemini can charge you.
- **Only for you:** Google's terms allow only its paid service in apps offered to other people
  in the UK, the EEA or Switzerland. Don't host the chat for others on a free Gemini key.

To have the tutor remember your chats, install Postgres 18 and set up its database once:

```bash
brew install postgresql@18 && brew services start postgresql@18
"$(brew --prefix postgresql@18)/bin/createdb" cryptic_tutor
uv run cryptic-agent db migrate   # safe to rerun; do so after updating
```

`CRYPTIC_AGENT_DATABASE_URL` points it elsewhere (default: `postgresql:///cryptic_tutor`). The
database tests make and drop their own `cryptic_tutor_test`, and skip if no server is running.

## Use

```bash
# solve one clue; --tokens shows what each AI call cost
uv run cryptic-agent solve --clue "Cook using mere sweet desserts" --enumeration 9 --tokens

# with letters from crossing answers
uv run cryptic-agent solve --clue "Mountain observed in severe storm" --enumeration 7 --pattern "E?E?E?T"

# download explained puzzles from Fifteensquared (test data; no AI involved)
uv run cryptic-agent scrape --category guardian   # first run: the whole archive; later: only new posts

# measure the solver on real clues it has not seen
uv run cryptic-agent eval --n 30 --seed 42 --since 2023-01-01
```

Three notebooks in `demos/` walk through it (run `uv sync --group demo` first):
the data, the agent solving clues step by step, and where the tokens go.

## Learn with the tutor

```bash
uv run cryptic-agent chat        # then open http://127.0.0.1:8000  (--port to change it)
```

A chat in your browser that helps you solve clues instead of solving them for you. Ask for a
practice clue ("another one", "give me a container"), or type your own in one message, with its
length and any letters you have: *Senator arranged crime, 7 letters, starts with T*. The clue
sits above the chat and follows it: letters you mention and parts you ask about show up there.
When the explanation is known, you choose what to be told: the definition, the indicator, the
fodder, a letter, and so on, by tapping a suggestion or just asking, and the words light up in
the clue. When it isn't, the tutor says so and offers its thoughts. You can type a guess, a
question or a theory at any time. The Reveal button shows the answer at once; if you type that
you want it, the tutor checks first. To go back to a clue you left, type it in again.

The AI model does the reasoning and the talking, and calls the same tools as the solver to
test ideas. Code checks each reply for the answer before you see it, so it isn't given away
early. It needs the lexicon and a model key; a typed message costs very
roughly 1,000 to 9,000 tokens, more if a clue of yours has to be solved by the model.

With the database set up, chats are saved: reloading the page or restarting the server brings
back the whole chat, practice offers clues you haven't played (ones you didn't solve return after
two weeks), and "Your progress" counts which kinds of wordplay needed help. Only opening a clue
doesn't count as playing it, and the clue you're on isn't counted yet. Messages are deleted
3 months after a clue was last used (`cryptic-agent db prune`, also run when the chat starts);
the results are kept. Without a database the chat still works, in memory only, and the page says
so.

## Use it from Claude (MCP)

`cryptic-agent mcp` serves the solver's tools over the
[Model Context Protocol](https://modelcontextprotocol.io), so Claude can solve clues
with them. Claude does the reasoning; your machine supplies the dictionary, the
660,000 past clues and the checks. Nothing but tool results leaves it, and no Groq
key is needed.

- **Tools:** `fast_pass` (candidates code finds alone), `verify_parse` (the code-checked
  verdict, and the only way an answer becomes "confirmed"), and the agent's nine
  lookup and wordplay tools.
- **Prompt:** `solve_cryptic` gives Claude the method step by step (clue and
  enumeration as separate fields, as Claude Desktop shows them).

In Claude Code, type `/solve-cryptic Middle Easterner first to suffer actual
unpleasantness dating Iraqi (5)` (a project skill in `.claude/skills/`), or just ask.
Claude Code splits an MCP prompt's arguments on spaces, so the skill, not the
prompt, is the way to pass a whole clue there.

**Claude Code:** open this repo and accept the `cryptic-crossword` server from
`.mcp.json`, or add it anywhere with:

```bash
claude mcp add cryptic-crossword -- uv --directory /path/to/cryptic-agent run cryptic-agent mcp
```

**Claude Desktop:** add to `claude_desktop_config.json` and restart:

```json
{
  "mcpServers": {
    "cryptic-crossword": {
      "command": "uv",
      "args": ["--directory", "/path/to/cryptic-agent", "run", "cryptic-agent", "mcp"]
    }
  }
}
```

Run `uv run cryptic-agent ingest` first; the server stops at startup with that hint
if the lexicon is missing.

## Measuring it honestly

`eval` solves a fixed, reproducible sample of clues with known answers. Each
clue's own explanation is hidden from the solver's memory, so it cannot look the
answer up. The report gives accuracy and the fully backed share, by clue type and
by tier, how often each verdict was right, and tokens and requests per clue.

```bash
# fixed sets (clue keys only): 30 development clues, 50 test clues from recent puzzles
uv run cryptic-agent eval --set dev                  # the solver with its tools
uv run cryptic-agent eval --set dev --model-alone    # one request per clue, no tools
uv run cryptic-agent eval --code-only --name before  # no model: thousands of clues, minutes
uv run cryptic-agent compare before after            # what was gained and lost, clue by clue
uv run cryptic-agent sets test-urls                  # puzzles that learning must leave out
uv run cryptic-agent sets build                      # choose the sets again
```

- **One model per run:** the first one in `CRYPTIC_AGENT_MODELS` (or the default order) whose
  key is set. There is no fallback: when its quota runs out the run stops, and the same command
  resumes it. A provider failure also stops it, without recording the clue.
- **One run per name:** a results file won't take rows made with another mode or other flags.
- **Test set:** `--code-only` leaves its clues out unless given `--include-test`, so nobody
  tunes on them by accident.
- **Techniques:** the sets also report by technique, from hand labels (`evaluation/labels.json`).

Results so far are from small samples, so treat them as early signs, not
benchmarks: about 13 of 15 Guardian *Quick Cryptic* clues right, and 3 of 6 full
Guardian cryptics. They were measured before the thesaurus counted as evidence.

## Limits

- **Free-tier quota.** The model runs on Groq's free tier: 8,000 tokens a minute,
  200,000 tokens a day and 100 requests a day. A hard clue can use over 20,000 tokens
  and up to 14 requests, so about 7 hard clues fit in a day.
- **Not every mechanism has a tool yet.** Homophones, double definitions and cryptic
  definitions are solved but stay "pencilled", as do some deletions, and any charade
  (CAR + PET) or container (C(O)AT) with a part no lookup knows.
- **Older blog layouts.** The parser reads about 90% of Guardian posts from 2014
  on; earlier posts use layouts it does not handle.

## Data and credits

Nothing below is stored in this repository; `ingest` and `scrape` download it to
a local `data/` folder.

- **[UKACD](https://pypi.org/project/ccxxv/)**, the UK Advanced Cryptics
  Dictionary, © 2009 J Ross Beresford (BSD-style licence).
- **[Moby Thesaurus II](https://www.gutenberg.org/ebooks/3202)** by Grady Ward
  (public domain).
- **[cryptics.georgeho.org](https://cryptics.georgeho.org/)**, George Ho's
  dataset of past cryptic clues (Open Database License).
- Clue explanations for testing come from the bloggers of
  **[Fifteensquared](https://fifteensquared.net)**, fetched politely through the
  site's public API.

## Development

```bash
uv run pytest                              # tests never call the network or the AI
uv run ruff check . && uv run mypy src tests
uv run pre-commit install
```

## License

MIT, see [LICENSE](LICENSE). The data sources above have their own licences.
