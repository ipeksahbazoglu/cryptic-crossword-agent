# Scope: cryptic clue tutor (chat service + MCP server)

Status: milestone 1 built, 4 partly (scoped 2026-12-09, redesigned 2026-12-24, one straight chat
since 2026-12-25).

Goal: a chat that helps the user solve a cryptic clue, with interactive, illustrated hints.
Built to practise AI engineering: tool use, streaming, guardrails, evals.

## Principle

This is an LLM product. The LLM reasons about the clue, chooses what to say and talks to the
user. Code does the string work it is bad at: anagrams, hidden words, reversals, letter counts,
dictionary and past-clue lookups. The LLM calls that code as tools and reasons over the results.

## Flow

One conversation, many clues. The page is a chat with a display above it: the open clue, its
letters, the parts shown so far, and whether the parse is known. The display is not a form;
everything is typed in the chat, or picked from the suggested replies under the last message.

A typed message is read first: one small LLM call says, in a fixed format, what the user wants (a
practice clue, their own clue, letters, a part, a guess, their progress, or just talk). Code does
it, and a second call writes the reply. This is a forced choice because, offered as optional
tools, the LLM skipped them (seen live 2026-12-25): it gave a hint without reporting it, and
solved a typed clue out loud instead of opening it.

A message can want several things. Letters that follow a new clue go in before it is solved. A
new clue takes up the whole reply, so a hint asked for beside it is neither given nor counted,
and the tutor says that it hasn't done everything. Typing a clue left earlier opens it as it was.

| | Practice | The user's own clue |
|---|---|---|
| Clue | one from the database the user hasn't seen, of one technique if they ask | typed in one message, with its length and any letters |
| Parse | already known, from the blogger's explanation | the solver runs first |
| Result | **known** | **known** if confirmed, else **not known** (pencilled or unsure) |

**Known:** the tutor offers options: definition, indicator, fodder, technique, building blocks,
a letter, reveal. Only parts this clue has are offered (no fodder in a double definition). The
LLM explains the chosen part, and the page highlights the words.

**Not known:** those options are not shown. The tutor says it isn't sure and asks "Do you want
my thoughts on what each part could be?" If yes, the LLM gives its candidates for each part with
its reasons, using the pencilled parse and tool results, and the two work on it together. If a
joint parse is confirmed, the options appear.

In both, the user can type anything at any time: a guess, a question, a theory. The LLM answers,
calling tools to test ideas. The session ends with a recap of the full parse.

## Who does what

| LLM | Code |
|---|---|
| solve the clue, using tools | anagram, substring, reversal and letter checks |
| read the blogger's explanation into a parse | check the parse's letters build the answer |
| explain hints, discuss theories, give thoughts | look up past clues, synonyms, abbreviations |
| judge meaning: does this definition fit? | `verify`: is the parse confirmed, so options can show? |
| choose the next useful hint | track the session; compare a guess with a known answer |

## Rules

- Never present a thought as a fact. Known parts are stated plainly; anything else is "could be"
  or "probably".
- The LLM is given the full parse when it is known, so it can teach well. It must not give the
  answer away before the user solves it or asks; code checks replies for the answer and has the
  LLM reword. Eval target: LEAKED BEFORE REVEAL = 0.
- The LLM never makes up a clue. Code picks practice clues and introduces every new one. A reply
  that sets out a clue (ending in a length like "(6)") that isn't a real one is reworded once,
  then replaced.
- A clue the user typed is opened only with words, a length and letters found in their messages.
- The answer of a clue they left unfinished stays secret for the rest of the conversation.
- The user can reveal the answer at any time. No streaks or points. The button reveals at once. A
  typed request is first answered with "Shall I show you the answer?", because misreading "please
  don't reveal it" can't be undone; only a yes straight after that question reveals.
- A letter that doesn't fit an unproven answer hides that answer as a best guess, but it is kept
  and stays secret: the letter may be corrected.
- Never show Fifteensquared explanations word for word.

## Data

- Postgres, installed directly on the Mac with Homebrew (decided 2026-12-24; lighter than a
  container): posts, clues, parses, clue_facts, conversations, sessions,
  session_events (drawn in
  `tutor-flow.html`). The lexicon stays in SQLite.
- Weekly update: scrape new posts, parse, upsert, then the LLM turns explanations into parses.
- A clue joins the practice pool when its parse uses the clue's words and builds the blogger's
  answer. The blogger is trusted on meaning, so this does not need `verify`'s past-clue rule.
- Memory: when a clue shares a technique, indicator, definition or part with one the user has
  seen, the LLM is given that earlier clue and can mention it. Exact matches, no embeddings.

- Chats: messages and events are deleted 3 months after the session was last used. The session
  itself stays (clue, result, hints used, wrong guesses), because memory and the counts need it.
- A conversation groups the sessions of one chat, so a reload restores all of it. What was said
  with no clue open is deleted after 3 months too, also when the chat itself is still in use.
- Practice: never a clue the user solved. One they revealed or left can return after 2 weeks.
  Opening a clue isn't playing it: it stays unplayed (behind those opened longer ago), and
  neither it nor the clue being played is counted.
- Struggles are counted by code, not judged by the LLM: for each technique, how many clues were
  played, solved without help, needed the indicator, and were revealed. Shown as a share of the
  clues played, and only after 5 clues of that technique. A step without an indicator never
  counts as needing one. Practice leans towards the weakest: the larger of needed and revealed.

## Solver (done)

PRs #23, #24, #25, #27 and #28. Tier 0, right / wrong: 446 / 0 (seen) and 513 / 0 (held out).
Those were measured when only past clues counted. Since then the rule is that every part
rests on a tool's output, and the thesaurus counts. Not yet measured under it: any tier.

## Milestones (one PR each)

1. Browser chat: LLM tutor + tools, both flows, option buttons, clue highlights. Local web
   server, sessions in memory, a few invented practice clues.
2. Tutor eval: scripted conversations scored for leaks, false certainty and usefulness.
3. Explanations to parses by LLM, with a measured sample.
4. Postgres, weekly update, practice pool, saved sessions. Built so far: the database, saved
   sessions, practice choice from the built-in clues, struggle counts and pruning.
5. Richer visuals: animated anagrams and building blocks.
6. Memory.
7. The tutor as MCP tools.

## Open decisions

- Model for the tutor and for reading explanations. Leaning Groq `openai/gpt-oss-120b`; the 4B
  local model froze the 8 GB Mac on 2026-12-21. PR #29 (local model, Postgres container) is open.
- How many clues a week to turn into parses, within Groq's 100 requests and 200,000 tokens a day. This would
  replace the earlier decision to work out facts for every clue.
- Frontend: starts as one plain HTML/JS page in the style of `tutor-flow.html`; the colour
  scheme is still to be chosen. Revisit React if it outgrows one page.

## Out of scope

User accounts, whole grids, a mobile app, voice.
