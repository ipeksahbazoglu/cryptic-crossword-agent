# Spec: a cryptic solver that shows its evidence

Status: proposed 27 December 2026. The PRs that build it are in [plan.md](plan.md).

## Goal

1. Solve Guardian cryptic clues, and explain every answer.
2. Back every part of an answer with a tool's output.
3. Learn from scraped, explained clues.
4. Ship the tools and skills as one bundle anyone can add to their agent.
5. Offer the same thing as a chatbot that keeps its history.

Occasional wrong answers are acceptable. Unbacked parts are not.

Everything runs on free model tiers: Groq first, then Gemini when Groq runs out.

## What the research says

| Finding | What we do about it |
|---|---|
| Reasoning matters most. On a 50-clue set, GPT-5.5 went from 52% without reasoning to 94% with it; Sonnet 5 at high effort reached at least 58% ([CrypticBench](https://github.com/Nat-Elder/cryptic-bench)). | Give the model room to reason, even on a free tier. Always score **the model alone** next to **the model with our tools**. |
| Code that checks parses can be too narrow. For the strongest models there, rejected derivations behind right answers were valid parses that the checker's grammar couldn't express. | Parses are trees, so techniques nest freely. Record "no tool for this" separately from "wrong". |
| A checker is a poor way to *choose* answers. In a 2026 championship solver, a symbolic verifier's proofs alone solved 14% of clues, against 28% for taking the most frequent proposal ([Darmok](https://arxiv.org/pdf/2611.13557)). | The model chooses. Tools supply evidence, catch slips and feed back what failed. |
| Asking for the wordplay helps. In the same system, dropping the explanation cut one model's accuracy by 2.86 points. | The model always submits a full parse, never a bare answer. |
| Crossing letters help a lot: 33 to 50 points in the same system. | Letters are part of every input, and evaluation runs with and without them. |
| Meaning is where lookups fail. An earlier propose-and-check system traced many false rejections to definitions far from the answer, such as "damaged" for UNDERMINED ([Andrews and Witteveen](https://arxiv.org/pdf/2506.04824)). It fed near misses back as hints, for up to two rewrites. | Add a real dictionary beside the thesaurus. Return near misses as hints. Allow two repairs. |
| Experts treat the wordplay as coded instructions and set the misleading surface aside ([Friedlander and Fine](https://www.frontiersin.org/articles/10.3389/fpsyg.2016.00567/pdf)). | The tutor teaches in that order: find the definition, find the instruction, carry it out. |

These studies used different clues and models, so their numbers can't be compared with each other or with ours.

## What 13,218 Guardian clues say

An agent labelled every scraped clue from the bloggers' explanations. On 60 fresh clues checked by hand, about 90% of its labels were right, and 50 clues were labelled fully right. Shares overlap, because a clue can use several techniques.

| Technique | Share | | Technique | Share |
|---|---|---|---|---|
| charade | 48% | | cryptic definition | 4% |
| container | 26% | | hidden word | 4% |
| anagram | 20% | | homophone | 3% |
| letter selection | 18% | | uses another clue's answer | 3% |
| deletion | 13% | | answer re-read as other words | 1.5% |
| reversal | 8% | | &lit, spoonerism, substitution, letter move | under 1% each |
| double definition | 6% | | setter as I, me or I'm | 0.5% |

- **Most clues are short.** 56% use one technique, 33% two, 10% three or more.
- **Meaning is the weak point, not letters.** Neither past clues nor the thesaurus links 57% of definitions, or about 30% of synonym parts, to what they mean in the clue. Only 26% of the clues checked have every part backed by today's lookups. That makes the dictionary in PR 3 and the quote rule in PR 7 the most valuable work here.
- **Longer definitions fail most.** One-word definitions are found 72% of the time, three-word ones 10%.
- **Deletions and reversals mostly work on a synonym,** which today's checks can't see.
- **Charade parts are out of clue order in 14%** of those that could be checked.
- **"About" has at least three uses:** anagram, container and reversal, besides meaning C or RE. Never fix a word's job early.

## Why the current solver struggles

- Its parse is a flat list, so a container inside a reversal can't be written down.
- Homophones, double definitions and cryptic definitions have no check at all, and they appear in 13% of clues.
- Scraped clues are used only for evaluation. The solver never sees them.
- A hard clue can take 14 requests, so Groq's free tier covers about 7 a day. That makes changes slow to measure.
- Rules have piled up in `verify.py`, and `CLAUDE.md` is long enough to crowd out a coding agent's task.

## The parse

One clue has one **parse**: an answer, one or more definitions, a wordplay tree and link words.

```text
Parse
  answer        COATS
  definitions   ["garments", end]
  wordplay      charade -> COATS
                ├─ container "eating" -> COAT
                │   ├─ literal "Cat" -> CAT
                │   └─ abbreviation "nothing" -> O
                └─ abbreviation "small" -> S
  links         ["with"]
```

Every node has: `technique`, the clue `words` it uses, its `indicator` (or none), its `letters` and its `children`.

Checking a parse returns the same tree with one **evidence** record per node and definition:

| Field | Meaning |
|---|---|
| `result` | `backed`, `failed` or `no_tool` |
| `tool` and `call` | which tool, with which input |
| `output` | the part of its output that backs the node |
| `hint` | for a failure, the nearest thing that would work |

## The rule

- **valid**: it fits the length and any crossing letters, every clue word has one role, and every node and definition is `backed`.
- **partly backed**: it fits, but something is `no_tool` or `failed`. The user is told which part.
- **doesn't fit**: wrong length, or it clashes with the crossing letters.

A word that serves both the definition and the wordplay gets a note, not a failure: setters do this.

Code recomputes each tool call. The model can't claim an output it didn't get.

### Backing a definition

Any one of these counts, and the evidence says which:

1. a past clue used this definition for this answer,
2. the thesaurus links them,
3. a dictionary entry supports it: the model quotes words from an entry the `define` tool returned, and code confirms the quote is in that entry.

The third is how judgement comes in. The model decides that the entry fits, but it must point at a real entry.

## Techniques and their tools

An instruction may hold a number or sign, as in "at 50% off". Today that leaves it unchecked; the new checks must read it.

| Technique | Backed by | Today |
|---|---|---|
| anagram | same letters, new order | yes |
| hidden word, forwards or reversed | letter run crossing words | yes |
| first, last, alternate letters | letter selection | yes |
| middle, outer letters | letter selection | **new** |
| reversal | reversed letters of a child node | clue words only |
| deletion | child letters less first, last, middle or named letters, or any fraction from either end | clue words only, never a fraction |
| substitution, moving a letter | one letter swapped or moved | **new** |
| charade | children join in order, or reordered by an indicator ("after") | in clue order only |
| container | one child inside another | two simple parts only |
| synonym part | past clue, thesaurus or dictionary quote | no dictionary |
| abbreviation, literal | abbreviation list, or the clue's own letters | yes |
| homophone | same sounds in a pronunciation dictionary, British first | **new** |
| spoonerism | opening sounds swapped | **new** |
| double definition | each definition backed separately | **new** |
| answer re-read | the answer's letters, spaced as other words | **new** |
| setter as I, me, my, I'm | short fixed table, plus the setter's own name when known | **new** |
| foreign word | dictionary for that language | not planned: about 1% of clues |
| another clue's answer | needs the grid: ask the user for it | not planned |
| &lit | whole clue is the definition, and its wordplay is backed | partly |
| cryptic definition | no tool can back one; always `no_tool`, with the model's reason | stays that way |

## Solving

1. **Gather.** Code runs the fast pass and hands its finds to the model as hints.
2. **Propose.** The model uses the tools, then submits a full parse.
3. **Check.** Code returns the evidence tree.
4. **Repair.** If something failed, the model sees the hints and tries again, twice at most.
5. **Answer.** Return the best parse with its evidence, whatever its status.

**Budget:** aim for 5 model requests or fewer per clue, so a day's free quota goes further. Code looks up everything it can first, and the model can ask for several tools at once.

The code-only shortcut (tier 0) costs no quota, so it stays unless evaluation shows it loses accuracy.

## Learning from clues

- **Source:** Fifteensquared posts about Guardian puzzles, as now. They hold the clue, the answer and the explanation. The site allows this scraping (confirmed by the owner).
- **Extract:** code reads what the blogger marked, which costs no quota. A model turns the rest into parses, a few each day from quota left over, and the checker tests them.
- **Store:** each definition, indicator, abbreviation and synonym goes into the lexicon with the clue it came from.
- **Use:** lookups get richer, and the solver can see a few similar solved clues as examples.
- **Hold out:** puzzles in the test set never enter the lexicon or the examples.

## Measuring

Free quotas shape this, so runs are small and resume over several days.

- **Checks without a model:** thousands of scraped clues, run by code alone. Every change to a check runs these first.
- **Development set:** 30 clues, spread across techniques.
- **Test set:** 50 clues from recent puzzles. Run once, after wave 4.
- **Two runs:** model alone (one request per clue), and model with tools. Crossing letters are a separate, later run.
- **One model per run.** The gateway may switch models in normal use, but a run is pinned to one, or the comparison means nothing.
- **Report:** answer accuracy, share of answers fully valid, both by technique, and requests per clue.
- **Reading results:** one clue is 3 points on the development set. Trust only large gaps, and look at the clues that changed.

## Skills

| Skill | What it does |
|---|---|
| `solve` | Solves a clue with the tools, and reports the evidence. |
| `explain` | Turns a checked parse into the visual explanation. Code supplies the content as JSON, and a fixed template draws it, so it looks the same every time. |
| `tutor` | Coaches the user through a clue, one hint at a time, without giving the answer away. |

### How `explain` looks

Sketches: [canvas](https://claude.ai/artifact/JQRfPqCrJfuxF3CQRK2NY2) (private link), numbers 5 to 10.

- **Default, for every clue:** Markdown style on the pink theme. The answer, the clue with its definition in bold and its instructions in italics, then one line per part. Small character faces replace the bullets. Agents that can't show pictures get the same content as plain Markdown.
- **Four characters,** shown a step at a time in solving order, three at most, and only for steps a tool backs. Together they cover about 59% of clues.

  | Character | Draws |
  |---|---|
  | Gobbler | containers |
  | Juggler | anagrams, and letters that move. Two rows for answers of 12 letters or more |
  | Snipper | deletions, middle and outer letters, substitutions |
  | Flipper | reversals. Shows the order swapping, with the letters still readable |

- **Everything else uses the default,** because a drawing adds nothing: charades (one line per part is already the picture), hidden words and letter selections (highlighted in the clue itself), homophones and spoonerisms (the change is in sound), and double or cryptic definitions (no letters move).
- **The Shrug** is a small face beside any wordplay part no tool backs. Backed letters are solid and the rest dashed. An unbacked definition gets a plain note instead, or most clues would carry a Shrug.
- **Not parsed:** the one place the Shrug is drawn large, with what was tried, what would help, and a best guess labelled as unbacked.

The owner draws the final characters.

## Bundle

- The tools stay one MCP server, so any MCP client can use them.
- A Claude Code plugin holds the three skills and the server's settings. A one-click `.mcpb` file covers Claude Desktop.
- The word data is downloaded on first use to the plugin's data folder. It isn't in the bundle: the past-clue dataset is under the Open Database License, and bloggers' explanations are theirs.
- No top-level `bin/` folder, because claude.ai won't install a plugin that has one ([plugin reference](https://code.claude.com/docs/en/plugins-reference)).

## Chatbot

The current tutor stays and moves onto the new core. It gains a list of past chats and the visual explanation. Postgres already stores the history.

## Decisions for the owner

| Decision | Needed before | Suggested default |
|---|---|---|
| Whether an unparsed clue shows its best guess at once | PR 13 | Hidden behind a tap in the tutor, shown everywhere else. |
| Final character drawings | PR 13 | Ship with the sketched placeholders, and swap drawings in as they are ready. |
| Whether the chatbot is hosted for others | after PR 16 | Local, one user. Hosting would be a separate plan, and it would need a paid Gemini key: Google's terms rule out its free tier in apps offered to people in the UK, the EEA or Switzerland ([terms](https://aistudio.google.com/docs/terms)). People who install the bundle use their own agent's model, so this doesn't affect them. |
