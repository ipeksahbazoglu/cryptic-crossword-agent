# How the harness works, in detail

This guide follows the code function by function. Every output shown came from running the real code on made-up clues. Where the LLM's side is scripted, it says so.

It describes the solver after pull request #34, which added containers, and the tutor after #33, the straight chat. [Section 11](#11-what-pr-33-changed-in-the-tutor) lists what #33 changed.

**The main idea:** an LLM is good at suggesting what a clue might mean and bad at letters, counting and knowing when it's wrong. So the LLM only ever *proposes*. Code gathers evidence before it, runs tools for it, limits it, and decides whether its proposal is proven.

## 1. The objects that move through the system

Most of the code creates, checks or passes on one of these. Learn them first.

### Worksheet: the LLM's claim (`agent/worksheet.py`)

A worksheet is a full explanation of a clue, with every word given a job:

```python
class Worksheet(BaseModel):
    answer: str
    definitions: list[WorksheetDefinition]  # text + position: "start" | "end" | "whole"
    wordplay: list[WorksheetStep]  # mechanism, indicator, fodder, produces, explanation
    link_words: list[str]
    confidence: Literal["confirmed", "pencilled", "unsure"]
    alternatives: list[str]
```

For "Senator arranged crime (7)" it is:

```json
{
  "answer": "TREASON",
  "definitions": [{"text": "crime", "position": "end"}],
  "wordplay": [{
    "mechanism": "anagram", "indicator": "arranged",
    "fodder": "Senator", "produces": "TREASON",
    "explanation": "anagram of 'Senator', indicated by 'arranged'"
  }],
  "link_words": [], "confidence": "confirmed", "alternatives": []
}
```

Three design points:

- **It is structured so it can be checked.** "It's an anagram of senator" in prose can't be tested. `mechanism`, `fodder` and `produces` can.
- **It is frozen and rejects unknown fields** (`frozen=True, extra="forbid"`). Nothing can change a claim after it was checked.
- **There are two definitions of its shape.** The pydantic model validates in Python. `WORKSHEET_SCHEMA` is a hand-written JSON Schema sent to the LLM provider, because strict mode accepts less than pydantic generates. `test_worksheet_schema_matches_the_model` fails if they drift apart.

### Check and Verdict: code's answer to the claim (`agent/verify.py`)

```python
class Check(BaseModel):
    name: str
    passed: bool | None  # True, False, or None = "code can't tell"
    detail: str


class Verdict(BaseModel):
    answer: str
    status: Literal["confirmed", "pencilled", "unsure"]
    checks: list[Check]
```

`passed` has **three values**, and that matters more than anything else here. `False` means "I checked and it's wrong". `None` means "I have no way to check". A normal true/false would force every uncertainty into one of the wrong boxes.

### Step and SolveResult: the record of a solve (`agent/solver.py`)

Everything that happens is appended to a list of `Step`s. `kind` is one of `fastpass`, `tier`, `call`, `thought`, `tool` or `worksheet`. `SolveResult` holds the steps, the final worksheet, the verdict, total tokens, any error, and which tier finished.

One list has several uses. The command line prints it live through the `on_step` callback, the tutor turns it into "testing an anagram…", and the token ledger adds up its `call` steps.

### Message and Completion: talking to the LLM (`llm/client.py`)

A `Message` is a plain dict: `{"role": ..., "content": ...}`. The roles are `system` (our rules), `user`, `assistant` (the LLM) and `tool` (a tool's result). A `Completion` is one reply: text, tool calls, token usage and hidden reasoning.

**The LLM keeps no memory between calls.** Every call sends the whole list again. "The agent remembers" really means "we appended it to the list".

## 2. The evidence: dictionary and lexicon

### Normalising text (`models.py`)

Nothing is compared as typed. Two functions do this everywhere:

| Function | Example | Used for |
|---|---|---|
| `normalize_answer` | `ice-cream` → `ICECREAM` | comparing letters |
| `normalize_phrase` | `Senator, arranged!` → `senator arranged` | comparing clue words |

If two parts of the program split words differently, they can disagree about whether a word was used. That is why `charade_words` has a comment saying it must split a clue as `normalize_phrase` does.

### Dictionary (`tools/dictionary.py`)

It holds 257,378 entries in memory and takes about 3 seconds to load, so it is loaded once and passed around. It keeps two structures:

- `_words`, a `frozenset`, so "is this a word?" takes the same time however big the list is.
- `_by_letter_key`, a dict from sorted letters to words. SENATOR and TREASON both sort to `AENORST`, so finding anagrams is one lookup. Trying every order of 7 letters would mean 5,040 checks.

### Lexicon (`lexicon/store.py`)

A read-only SQLite file, the solver's "experience" of past clues:

| Table | Rows | Question it answers |
|---|---|---|
| `clue_refs` | 660,613 | where did this evidence come from? |
| `definitions` | 544,385 | what did "crime" lead to before? |
| `indicators` | 94,274 | what does "arranged" signal? |
| `abbreviations` | 127,047 | what letters can "sailor" stand for? |
| `thesaurus` | 3,518,718 | what is related to "joyful"? |
| `words` | 65,499 | extra words for the dictionary |

Results are `Evidence(value, support)`, where `support` is how many past clues agree:

```
definition_answers("crime", length=7) → TREASON 22, LARCENY 11, OFFENCE 9, ROBBERY 2, ASSAULT 1
indicator_types("arranged")           → anagram 231
```

Support separates a convention from a one-off. Extracted abbreviations need at least 3 clues, because the source data contains nonsense such as "a → GR".

**`exclude_urls`** hides chosen puzzles from past-clue lookups (the thesaurus isn't mined from puzzles, so it isn't filtered). Without it, an evaluation would look up the very clue it is testing, and the score would mean nothing. It's called *data leakage* in machine learning.

## 3. The fast pass: evidence before the LLM (`agent/fastpass.py`)

`fast_pass()` works from both ends of the clue and looks for a meeting point.

**Definition side.** `definition_hits` takes the first 1 to 4 words and the last 1 to 4 words, and looks each phrase up in past clues and the thesaurus, filtered by length. It uses only the ends because a cryptic definition always sits at one. A trailing `'s` is also tried without it, since it often means "is".

**Wordplay side.** `_wordplay_hits` tries every unbroken run of words. A clue of *n* words has n(n+1)/2 runs, so 10 words give 55, which is cheap. For each run it tests:

| Mechanism | Test |
|---|---|
| anagram | right number of letters, then a dictionary lookup |
| reversal | the letters backwards |
| hidden word | every slice of the right length, both directions |
| acrostic | first or last letter of each word |
| alternation | odd or even letters |

A hidden word must start in the run's first word and end in its last. Otherwise the same find would be reported again for every longer run containing it.

Each find must be a whole dictionary entry (`fits`). Splitting it into words would invent answers, like LOCUMOP as LOCUM + OP.

`_indicator_near` then checks the 1 to 3 words on either side for a known indicator of that mechanism, longest phrase first.

**Where they meet.** A candidate is `strong` when a definition and a wordplay find give the same word and **don't overlap**. If they overlapped, one word would be doing two jobs.

Real output for "Senator arranged crime (7)", which is also exactly what the LLM would be shown:

```
Fast pass (found mechanically; verify before relying on it):
- TREASON [STRONG]: definition 'crime' (past clues (22)); anagram of 'Senator', indicator 'arranged'
- ATONERS [partial]: anagram of 'Senator', indicator 'arranged'
- NOREAST [partial]: anagram of 'Senator', indicator 'arranged'
- ONESTAR [partial]: anagram of 'Senator', indicator 'arranged'
- OFFENCE [partial]: definition 'crime' (past clues (9)); definition 'crime' (thesaurus)
- ASSAULT [partial]: ...
```

ATONERS has wordplay but no meaning. OFFENCE has meaning but no wordplay. Only TREASON has both. At most 8 candidates are shown, to save tokens.

## 4. `Solver._solve()`: the ladder

Here is the function with the bookkeeping removed:

```python
found = run_fast_pass(...)

by_code = solve_by_code(found, ...)  # tier 0
if by_code is not None:
    return result(...)

sheet1 = None
if any(c.wordplay for c in found.candidates):  # tier 1
    sheet1 = self._quick_worksheet(...)
if sheet1 is not None:
    verdict1 = self._verified(sheet1, ...)
    if verdict1.status == "confirmed":
        return result(...)
    earlier = "A quick first attempt answered X, but it could not be confirmed (reasons)..."

    first = sheet1, verdict1

try:
    sheet2 = self._agent_worksheet(..., earlier, ...)  # tier 2
except LLMError:  # but out of quota is raised
    sheet2 = None  # with no tier 1 answer, this is raised too
if sheet2 is not None:
    verdict2 = self._verified(sheet2, ...)
    if first is pencilled and verdict2.status == "unsure":
        return result(*first)
    return result(sheet2, verdict2)
return result(*first) or an empty result, with the error
```

- **Every tier passes through the same `verify()`.** There is no easier route to "confirmed" for the expensive tier or the free one.
- **Escalating carries information.** `earlier` holds the names and details of the checks that didn't pass. A plain retry would probably repeat the mistake.
- **Tier 1 is skipped when code found no wordplay.** This was measured: without wordplay to build on, the call cost about 4,500 tokens per hard clue and confirmed nothing.
- **Tier 1's answer isn't thrown away.** If tier 2 fails, or its answer doesn't even fit while tier 1's did, tier 1's worksheet is returned with its own verdict. `SolveResult.error` still says what went wrong. Otherwise tier 2's result is returned whatever its verdict, as there is nothing left to escalate to.

### Tier 0: `solve_by_code()` (`agent/assemble.py`)

For each strong candidate, code writes the worksheet itself, but only if there's a recognised indicator and every leftover word is a genuine link word such as "for" or "in". It adds any charades, containers and takeaways found (section 8), and runs `verify()` on each.

```python
if len(confirmed) == 1 and blocking <= confirmed.keys():
    return next(iter(confirmed.values()))
return None
```

This is the most important line in tier 0. If **two** answers can both be proven, code doesn't pick the first or the better supported. Ambiguity goes to the LLM. `blocking` holds the answers found as containers or takeaways. If `verify()` refused one of them because of a rival, the rival mustn't be left looking like the only answer, so code declines then too.

The whole solve of "Senator arranged crime", fast pass included, took about 70 ms and 0 tokens on this Mac.

## 5. The LLM client (`llm/client.py`)

The solver and tutor know only this interface:

```python
class LLMClient(Protocol):
    def complete(
        self, messages, *, tools=None, json_schema=None, max_tokens=4096, effort=None
    ) -> Completion: ...
```

A `Protocol` means anything with a matching `complete` method counts, without inheriting. `GroqClient` is the real one. `ScriptedLLM` returns prepared replies and records each request, which is how tests run with no network.

### What `GroqClient.complete()` does

1. **Waits if needed.** `TokenBudget` reads the `x-ratelimit-remaining-tokens` header from the last reply. The allowance refills steadily, 8,000 a minute or about 133 a second. So it waits only until about 2,500 tokens are available, not for the whole minute to reset.
2. **Builds the request.** `tools` lists what may be called. `json_schema` becomes `response_format` with `strict: True`. `effort` becomes `reasoning_effort`.
3. **Sends it.** The SDK retries rate limits and server errors up to 5 times, with a 60-second timeout for each attempt.
4. **Handles a rate limit that outlasts the retries.** If the error says "per day" it gives up. The free tier allows 100 requests and 200,000 tokens a day, and the requests usually run out first. Otherwise it waits 60 seconds and tries once more.
5. **Translates errors** into the project's own types.
6. **Returns a `Completion`.** Badly formed tool arguments become `{"_raw": ...}` rather than an exception.

### Why there are five error types

| Error | Meaning | What callers do |
|---|---|---|
| `StructuredOutputError` | reply didn't match the schema | try again |
| `InvalidToolCallError` | asked for a tool that doesn't exist | tell the LLM, continue |
| `RequestTooLargeError` | this request alone is over the per-minute limit, so waiting won't help | send a shorter one |
| `RateLimitedError` | out of allowance | stop everything |
| `LLMError` | anything else; parent of the other four | give up on this clue or turn |

The type tells the caller whether to recover, retry or stop. With one general error, an evaluation would record "wrong answer" for every clue after the day's tokens ran out.

## 6. Tier 1: one structured call

`_quick_worksheet()` sends two messages and no tools: the method with "solve in one go", then the clue with the fast-pass summary. `_request_worksheet()` makes the call:

```python
WORKSHEET_ATTEMPTS = (("medium", 6000), ("medium", 6000), ("low", 3000))
```

These came from watching it live. At medium effort the LLM writes good worksheets but sometimes spends its whole allowance on hidden reasoning and returns nothing. At low effort it always returns JSON but solves carelessly. So it tries medium twice, then low. A careless answer is safe here, because `verify()` won't confirm it.

Three failures are treated differently:

- **The provider rejects the output:** try the next setting. After the first failure only, a message is added asking for just the JSON.
- **The request is too large:** cut older tool results to 200 characters, then try the next setting. If there was nothing left to cut, settings with a reply as long are skipped.
- **The JSON arrives but fails pydantic:** return `None` at once. Strict mode should make this impossible, so another try is unlikely to help.

## 7. Tier 2: the agent loop

This is the part people usually mean by "agent". `_agent_worksheet()`, shortened:

```python
messages = [system_prompt, clue + fast_pass_summary + earlier + "You have 8 rounds..."]
tools = [*self.toolbox.specs(), SUBMIT_TOOL]
asked = set()

for round_number in range(1, self.max_rounds + 1):        # 8
    try:
        reply = self.llm.complete(messages, tools=tools)
    except InvalidToolCallError as exc:
        messages.append({"role": "user", "content": "That tool call was rejected ..."})
        continue                                          # costs a round
    except RequestTooLargeError:
        shorten_results(messages)                         # older ones, to 200 characters
        messages.append({"role": "user", "content": "Stop using tools now."})
        break                                             # exit D: it grew too large
    messages.append(reply.as_message())
    if not reply.tool_calls:
        break                                             # exit A: it stopped asking
    for call in reply.tool_calls:
        if call.name == "submit_answer":
            try:
                return Worksheet.model_validate(call.arguments)   # exit B: it submitted
            except ValidationError as exc:
                output = "worksheet invalid, fix and resubmit"
        elif this exact call is in asked:
            output = "You already made exactly this call..."
        else:
            output = self.toolbox.run(...)[:1200]
        messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
else:
    messages.append({"role": "user", "content": "Stop using tools now."})  # exit C: out of rounds

messages.append(WORKSHEET_PROMPT)
return self._request_worksheet(messages, ...)             # exits A, C and D end here
```

Python's `for ... else` runs the `else` only if the loop finished **without** `break`. So "Stop using tools now" is added only when the rounds ran out.

### What a tool call really is

The LLM can't run anything. Each `Tool` in `agent/tools.py` has a name, a description, a JSON Schema for its inputs, and a Python function. The first three are sent to the LLM as text. When it wants one, it replies with a name and arguments. *Our* code looks up the function, runs it and appends the result. The next request contains that result.

`tool_call_id` matches each result to its request, because one reply can ask for several tools.

`submit_answer` is a tool with no function behind it. It gives the LLM a clear way to say "I'm finished", in the right shape, without guessing from its prose.

### A real trace of the messages

The clue is "Senator arranged wrongdoing (7)", chosen because no past clue links "wrongdoing" to TREASON. The solver code is real. The LLM's replies are scripted to show the mechanics.

**Request 1, tier 1:** 2 messages, strict schema, no tools, 6,000 tokens at most. The reply is TREASON, claiming "confirmed". `verify()` returns pencilled.

**Request 2, tier 2 round 1:** 2 messages and 10 tools. The user message now ends:

```
A quick first attempt answered TREASON, but it could not be confirmed (definition means the
answer: no past clue links the definition to it; the wordplay also gives ATONERS, NOREAST,
ONESTAR). Reconsider it, or find something better.

You have 8 rounds of tool calls: submit by the last.
```

The scripted LLM asks for two tools at once. Code appends:

```json
{"role": "tool", "tool_call_id": "0",
 "content": "{\"input_letters\":\"SENATOR\",\"matches\":[\"ATONERS\",\"NOREAST\",\"ONESTAR\",\"TREASON\"],\"count\":4}"}
{"role": "tool", "tool_call_id": "1",
 "content": "{\"results\":[{\"value\":\"OFFENCE\",\"clues\":1}],\"total\":1}"}
```

**Request 3, round 2:** 5 messages. It repeats the anagram call, so it gets the reminder instead of the result.

**Request 4, round 3:** 7 messages. It submits TREASON again. The loop ends by exit B, `verify()` gives the same verdict, and the user is told **pencilled**.

So TREASON is a sensible answer that the system declines to call proven. That's the intended behaviour: it would rather be unsure than wrong.

### Why rounds get more expensive

The 10 tool descriptions are 5,088 characters, roughly 1,250 tokens, and are sent **every round** along with all earlier messages. That's why results are cut to 1,200 characters, lists to 15 items and rounds to 8, and why the prompt asks for several tools at once.

### Why tool errors are returned, not raised

`Toolbox.run()` catches every exception and returns `{"error": "..."}` as the result. The LLM wrote the arguments, so anything can arrive. A returned error lets it read what went wrong and correct itself.

## 8. `verify()`: where trust comes from

This is the longest file and the one to know best. It takes a worksheet and a clue and returns a verdict. It never calls the LLM.

### The checks, in order

| Check | How it is tested |
|---|---|
| answer fits | letter count equals the enumeration |
| real word | whole answer, or each word of it, is in the dictionary |
| crossing letters | only if a pattern was given |
| definition 'x' | the words really sit at the start or end claimed; cross-references such as "See 12" give `None` |
| wordplay: ... | one check per step, below |
| wordplay builds the answer | the pieces join up into the answer |
| every word has a role | word counting, below |
| charade, container or deletion is certain | only if there's a charade, a container or a takeaway |
| definition means the answer | a past clue links **every** definition to this answer |

### Checking each kind of wordplay (`_check_step`)

| Mechanism | Rule | Possible results |
|---|---|---|
| anagram | same letters sorted, and not unchanged | True / False |
| hidden word | inside the fodder either way round, and not just whole words of it | True / False |
| acrostic, alternation | `produces` equals one of the two selections | True / False |
| reversal | True if it reverses words of the clue | True / None |
| deletion | True for removed end letters, one word taken from another, or a takeaway (below) | True / None |
| charade | True if past clues or abbreviations supply the parts | True / None |
| container | True if past clues or abbreviations supply both parts, one fits inside the other, and the indicator is a known container one | True / None |
| homophone, other | no code for these yet | None |

Before any of this, a step can fail or become `None` for producing no letters, using words not in the clue, or lacking a required indicator.

Deletion is never `False`. "Bird almost" could be TERN without its N. Code can't see the synonym TERN, so it can't say the LLM is wrong, only that it can't check.

**A consequence worth knowing:** a clue with a homophone, double definition or cryptic definition can never be confirmed today, however right it is. Nor can a container mixed with other wordplay.

### Every word has a role

```python
in_clue  = Counter(clue words)
in_roles = Counter(words in definitions, indicators, fodder, link words)
missing  = in_clue - in_roles      # words nobody explained
reused   = in_roles - in_clue      # words doing two jobs
```

`Counter` subtraction keeps only positive counts, so each line catches one kind of cheating. Counting, rather than using sets, matters when a clue has the same word twice. Claimed link words must also be on a short fixed list, or the LLM could file any awkward word there.

The exception is an &lit clue, where the whole clue is both definition and wordplay. There, reuse is allowed.

Real result for "Senator quickly arranged crime", with "quickly" left out of the worksheet:

```
status: pencilled
False  every word has a role: unexplained: ['quickly']
```

### Steps that build on other steps

Some clues transform letters twice. `_builds_on` spots a step whose fodder is an earlier step's `produces`. Such a step needs its own indicator, and it can't build on an anagram: letters in any order could be trimmed into almost anything, so it would prove nothing. Only steps that nothing later uses must join into the answer.

### Meaning: the rule that prevents confident mistakes

Correct letters don't prove meaning. This worksheet has faultless letter work:

```
clue: "Star back for planet (4)"   claimed: RATS
True   wordplay: reversal of 'Star': fodder reversed
True   wordplay builds the answer
True   every word has a role
None   definition means the answer: no past clue links the definition to it
status: pencilled
```

RATS isn't a planet. Only the last check stops it. `_means()` asks for a past clue where that definition gave that answer. The thesaurus isn't enough (`THESAURUS_COUNTS = False`). When it was allowed, 2 of 31,720 clues were confirmed wrongly; without it, none were, but 105 correct answers were no longer confirmed. That's a trade of *recall* for *precision*, and this project chooses precision.

### Charades: two standards of evidence (`agent/charade.py`)

In CAR + PET = CARPET, no letters in the clue prove anything. It all rests on "vehicle" meaning CAR. So the code uses two standards:

- **Strict, to accept an answer:** past clues, trusted abbreviations, or a clue word of up to 3 letters used as it is.
- **Loose, to search for rivals:** the thesaurus counts too.

An answer is certain only if strict evidence supports it **and** even the loose search finds no other answer. Being generous when looking for rivals makes the rule *harder* to pass. If you made that search strict, more wrong answers would get through.

```
"Vehicle favourite for floor covering (6)" → CAR (Vehicle) + PET (favourite), confirmed
"Car favourite on floor (6)"               → tier 0 declines: only the thesaurus links "floor" to CARPET
```

`_split()` finds the parts by recursion: take some words, try each string of letters they can stand for, and if the answer starts with it, solve the rest the same way.

### Containers (`agent/container.py`)

In C(O)AT, O goes inside CAT. The two standards are the same as for charades, plus an indicator that past clues used for a container. It must stand between the two parts. Code never assumes which part is outside, because past clues use words like "in" and "about" both ways, so it tries both.

The search for rivals is wider than for a charade. Containers, charades and answers made from the clue's own letters all count:

```
"Cat eating nothing in garment (4)" → O (nothing) inside CAT (Cat), confirmed by tier 0
"Cat eating nothing in jacket (4)"  → pencilled: no past clue links "jacket" to COAT
"Scrap around in cut (5)"           → pencilled: JOT around IN gives JOINT, but the clue also explains SCARP
```

A container is checked only when it is the single step, with both parts in its fodder ("Cat nothing"). Inside a longer chain of wordplay it stays unchecked, and so does the answer.

### Takeaways (`agent/takeaway.py`)

Some clues take letters off the answer and describe what is left. "Haze losing carbon is noisy (5)" is CLOUD: without C it is LOUD. The wordplay doesn't build the answer, so the worksheet uses one deletion step that produces the whole answer, with the fodder "carbon noisy".

Strict evidence means past clues for the definition **and** for the remainder, `accepted_letters` for what is removed, and an indicator that past clues used mostly for deletions, at least 10 times. A lower limit gave right answers with wrong explanations. So did "short" and "mostly", which don't name the letters that go, so they never count. Nor do "leaves" and "leaving", because the letters that go come before them. The clue must read in the order definition, indicator, removed, remainder. "Can" and "still" may be left over just before the remainder ("can still be noisy"), and nowhere else.

A rival can be any other deletion, in any order. That includes the usual kind, where the answer is what is left of a longer word. Containers, charades and the clue's own letters count too.

One more kind of rival needs no definition at all. Nothing in "City losing left is centre (5)" says where the L comes out of the city: BASEL and BASLE both leave BASE. Past clues may only call one of them a city. So any dictionary word made by putting the removed letters back in another place, or in another remainder that past clues support, blocks the answer unless crossing letters rule it out.

Code can still only see rivals that its word list and lexicon know. "No rival found" is not proof that no other answer fits.

`verify()` doesn't take the worksheet apart: it runs the same strict search as tier 0 and asks whether the worksheet states a reading that search found.

### From checks to a status (`_status`)

```python
if not answer_fits or (pattern given and not matched):
    return "unsure"
if worksheet.confidence == "confirmed" and step_checks and all(c.passed for c in checks):
    return "confirmed"
return "pencilled"
```

- `all(c.passed ...)` treats `None` like `False`, so "can't tell" is never enough.
- `step_checks` must not be empty. `all([])` is `True` in Python, so without this a worksheet with no wordplay could be confirmed.
- The LLM can lower the result but not raise it. The same perfect TREASON worksheet marked "pencilled" by the LLM stays pencilled.

## 9. The tutor (`tutor/chat.py`)

The solver answers one question and ends. The tutor holds a conversation, so it needs state.

### Conversation and Session: what it remembers

A `Conversation` is one chat. It holds many clues, and each clue is a `Session`.

| `Conversation` field | Purpose |
|---|---|
| `session` | the open clue, shown in the display. `None` until there is one |
| `past` | clues they left or finished. Unfinished answers stay secret |
| `history` | the last 8 messages for the LLM |
| `loose` | what you typed before the first clue. Cleared when a clue opens, and not saved |
| `since` | nothing in `history` is older than this, so old words can be forgotten after 3 months |
| `lock` | allows one turn at a time |

| `Session` field | Purpose |
|---|---|
| `worksheet`, `verdict` | the explanation, proven or rough |
| `known` | is it proven? This decides which buttons appear |
| `pattern` | the letters you have, `?` for a gap |
| `finished`, `revealed` | is the answer out, and was it shown rather than found? |
| `said`, `replies` | everything you typed about it, everything the tutor said |
| `offered`, `tried` | words you gave as answers; answers the LLM has tested |
| `shown`, `given` | highlighted parts; letters given as hints |
| `unexplained` | a letter whose explanation failed, so asking again gives the same one |
| `hints`, `wrong_guesses` | counted for your progress |

`answer`, `clashes()`, `ruled_out` and `options()` are calculated from these, not stored, so they can't disagree with them. `ruled_out` means that your letters don't fit an unproven answer. The answer is then no longer offered as a best guess, but it is kept and stays secret, because the letter may be corrected.

### One turn, from click to reply

1. **`web.py` receives the request** and tries `chat.lock.acquire(blocking=False)`. If a turn is running you get a 409, "I'm still thinking about your last message". Without the lock, two requests could change one chat at the same time.
2. **It compares the clue your page shows** with the one that is open. If another tab has moved on, you get a 409 with the current state, and the page redraws. Otherwise a Reveal tapped on one clue could show the answer to another.
3. **`turn()`** checks that a tapped option is allowed right now.
4. **Your message is saved first**, before any LLM call, so a crash doesn't lose it.
5. **`_act()`** chooses the route. A tap goes straight to `_show()`. Exactly the right answer goes to `_judge()`. Everything else you type goes to `_do()`, below.
6. **`_reply()`** talks to the LLM and checks the result.
7. **Errors become messages.** `RateLimitedError` gives "I've used up my allowance", and other LLM errors give "please try that again".
8. **If a proof appeared during the turn**, "That parse is proven" is added.
9. **The replies are saved**, and `chat.state()` goes to the page. It contains only what you're allowed to see.

### A typed message: read, do, reply (`_do`)

**1. `_read()` finds out what you want.** It is a small LLM call with a strict schema, on low effort. It sees the clue and the last 4 messages, and returns steps such as `{"want": "practice_clue"}` or `{"want": "submit_guess", "word": "marbles"}`. The schema is built for the moment, so with no clue open there is no `submit_guess`. If the call returns something unusable, the message is treated as just talk, unless code sees a clue in it.

Code corrects two kinds of misreading. Live, "Cat eating nothing in jacket, 4 letters" was twice read as `show_part`, with the clue and its length filled in. So `_is_own()` looks at every step: if it holds a clue that you typed in this message, with its length, the step becomes `own_clue`, whatever it was called. A clue that shares a word with the open one doesn't count, since "is muddled rambles an anagram? 7 letters" is just talk. A `show_part` that names no part is dropped.

The other: a bare clue ending in "(5)" was read as `talk`, with nothing copied out, so there was no step to look at. If no step can open a clue, `typed_clue()` looks for one in your own words: something ending in "(5)" at the end of a line or a quotation, without a lead-in such as "try this:" or a clue number. It isn't one if it is a guess ("NERO (4)"), if a question mark follows the length ("an anagram of rambles (7)?"), or if it shares a word with the open clue. ", 5 letters" is left to the LLM, because "I have a clue, 5 letters" looks the same to code.

**2. `_Doing` carries the steps out.** This is plain code, with one method for each want:

| Want | What code does |
|---|---|
| `practice_clue` | picks a clue you haven't played, of one kind if you asked |
| `own_clue` | checks it with `typed.py`, then opens it, or reopens it if you left it earlier |
| `known_letters` | fills in `pattern` |
| `show_part` | highlights the part and counts the hint |
| `submit_guess` | compares the word with the answer |
| `progress` | reads the counts from the database |
| `talk` | nothing |

Each method returns a note that tells the LLM what to say. If something can't be done, the note says what is missing.

`run_all()` decides the order when a message wants several things. A new clue takes up the whole reply. So a hint asked for in the same message waits, and if a clue did open, the hint is neither given nor counted, and you are told that not everything was done. Letters that follow a clue of your own go in before it is solved.

**3. The reply.** A new clue is introduced by a fixed sentence, because the LLM once described a clue it had made up. Anything else goes to `_reply()`, with the notes as its instruction.

**Why not tools?** In a live test, the LLM often skipped these actions when they were optional tools. It gave a hint without reporting it, and once solved a typed clue out loud. A required field can't be skipped. This is a general pattern: **use a tool when the LLM may choose, and a required field when it must decide.** A strict schema makes it answer, but it can still misread you.

**So nothing the LLM reads is taken on trust:**

- `typed.py` confirms that the clue, its length and its letters appear in your own words.
- A guess counts only if the word is in your current message: `if session.finished or not mentions(guess, self.message): return ""`. Without this, the LLM could submit guesses for you until one was right.
- A typed request for the answer gets a fixed question, "Shall I show you the answer?". Only a yes to that very question reveals it. A misread "please don't reveal it" couldn't be undone. The Reveal button works at once.

### What the LLM is sent

`_reply()` builds the list fresh every turn:

```python
messages = [
    {"role": "system", "content": system},  # who it is, the clue, the parse, what is secret
    *chat.history[-8:],  # recent chat, 800 characters per message
    {"role": "user", "content": said},  # your message
    {"role": "system", "content": instruction},  # what to do with it
]
```

`system_prompt()` changes with the state:

| State | What is included |
|---|---|
| Known | "Your private notes", with the certain parse |
| Not known | "every idea is a thought, never a fact", with any rough parse and why it isn't proven |
| Not finished | "Never write the answer, spell it, or put its pieces side by side" |
| Finished | "They have seen the answer, so you can discuss it freely" |

The instruction goes **last**, next to your message, so it's the most recent thing the LLM reads.

The LLM is told the answer on purpose. A tutor that doesn't know it can't tell a promising idea from a poor one. The cost is that it might say it, so the check comes afterwards.

### Tools in a chat turn

Tools are allowed when there is something to test: a theory or question, a guess that isn't settled, letters for an unproven clue, and "share your thoughts". Other parts have a known explanation, so they need none.

`_use_tools()` runs up to 8 rounds (`MAX_ROUNDS`), ending when the LLM replies in words. The LLM is told the limit. As in the solver, an identical call in the same turn isn't run again: the LLM gets `REPEATED_CALL_NOTE` instead. Otherwise 8 rounds could be spent on one question. If the request grows too large, older results are shortened and the LLM must reply without tools.

One tool exists only here. **`verify_parse`** runs `verify()` on an explanation the LLM and you reached together. If it's confirmed, the session changes from unknown to known and the buttons appear. This tool *changes the session*, unlike the lookups, so it may be called again with the same explanation if the session has changed since.

### The answer check (`tutor/leaks.py`)

`gives_away()` first decides *which* answers to protect. For a known clue, that's the answer. For an unproven one, it's the rough answer **and every answer the LLM has tried**. Words you typed yourself aren't secrets. `Conversation.gives_away()` asks the same about every clue you left unfinished.

`leaks()` then does more than search for the word:

| Reply contains | Answer | Leak? | Why |
|---|---|---|---|
| "It's a car-pet!" | CARPET | yes | neighbouring words are joined |
| "C, then A, then R, then P, E, T" | CARPET | yes | single letters are collected |
| "a 'car' and then a 'pet'" | CARPET | yes | quoted pieces are joined |
| "think about treasonable acts" | TREASON | yes | longer forms count |
| "often" | TEN | no | inside another word |
| "Look at the letters of Senator" | TREASON | no | it's only a clue word |

`_completes_pieces()` also catches slow leaks. It remembers which building blocks earlier replies gave, and blocks the one that would complete the set.

`tells_remainder()` covers clues where letters come off the answer (section 8). LOUD all but gives CLOUD away, so it is blocked in the same way, spelt out too. `verify()` puts the exact word in `Verdict.remainders`. It is no secret if the clue prints it, if you typed it, or once the answer is out.

`_problem()` runs this check and two more. A reply that names a tool, such as `verify_parse`, is sent back. And `presented_clues()` finds anything set out like a clue, such as "... garden (6)", and blocks it unless it's a real one. An answer or a count with its length, such as "gives MARBLES (7)", isn't a clue.

If a check fails, the LLM is told and gets **one** rewrite. That's checked too. If it also fails, you see a fixed sentence, chosen so that it doesn't contain the answer itself. The check leans towards blocking too much, because a needless rewrite costs little and a leaked answer spoils the clue.

### Saving (`tutor/store.py`)

- Each save is one transaction, so it happens completely or not at all.
- A failed save logs a warning and never breaks the chat. After a connection failure it stops trying for 30 seconds, so a dead database doesn't slow every turn.
- Database statements stop after 2 seconds, so a stuck lock can't hang a chat.
- `snapshot` stores each session, and the conversation, as JSON, so a whole chat can be restored after a restart. Tool results are left out of the restored chat, since they may name the answer.
- `prune()` deletes messages after 3 months. What was said with no clue open goes too, even if the chat is still in use.
- Hint counts are plain SQL over saved sessions. No LLM is involved.

## 10. What happens when things go wrong

| Problem | Solver | Tutor |
|---|---|---|
| Tool that doesn't exist | told, loses a round | told, loses a round |
| Bad tool arguments | error returned as the result | same |
| Same call repeated | reminder, not run | same, but `verify_parse` may run again if the session changed |
| Message can't be read | not relevant | treated as just talk |
| Page shows an old clue | not relevant | 409, and the page redraws |
| Worksheet has the wrong shape | told to fix and resubmit | error returned from `verify_parse` |
| Out of rounds | tools off, asked for a worksheet | tools off, asked to reply |
| Empty reply | next attempt setting | one more try, then an error message |
| Answer, or a made-up clue, in the reply | not relevant | one rewrite, then a fixed sentence |
| Request too large | older results cut, tools off, asked for a worksheet | older results cut, tools off, asked to reply |
| LLM fails in tier 2 | tier 1's answer is kept, if there was one | not relevant |
| Per-minute limit | waits | waits, and the page says it may take a minute |
| Daily limit (100 requests or 200,000 tokens) | raised, evaluation stops | message; the chat is kept |
| Database down | not used | chat continues with a warning |

**Most calls possible:** a solve takes at most 3 + 8 + 3 = 14. A typed message takes at most 1 + 8 + 2 + 2 = 13: reading, tool rounds, tries at a reply, tries at a rewrite. A tap skips the reading. Typing your own clue takes at most 1 + 14 = 15, because its introduction is fixed. None of these counts the SDK's own retries. With 100 requests a day, that is about 7 hard clues.

## 11. What PR #33 changed in the tutor

Sections 9 and 10 describe the tutor after this change. #33 didn't change how the solver works.

| Before | After |
|---|---|
| one chat per clue | a `Conversation` with many clues, and a display that follows it |
| `_understand()` matched a few phrases such as "I give up" | `_read()`, an LLM call with a required answer |
| `submit_guess` was a tool the LLM could skip | `_Doing` compares the guess after the reading |
| your own clue went into a form | you type it in the chat, and `typed.py` checks what was read |
| only the open clue's answer was protected | answers of unfinished clues are too, and made-up clues are caught |
| 4 rounds of tools, repeats run again | 8 rounds, repeats get a reminder |

## 12. Weak points

1. **The tutor can misread you.** The reading must be one of the allowed wants, but it can be the wrong one, and a wrong one can give a hint you didn't ask for. Only the reveal is checked with a question.
2. **No total budget.** Rounds are limited, but nothing caps the tokens, requests or time for one clue. One hard clue can use 14 of the day's 100 requests.
3. **Some containers can't be confirmed.** A container inside a longer chain, or with a split indicator ("put A in B"), stays pencilled. A rival with a split indicator isn't looked for either: that check blocked 2 or 3 right answers of 82 and no wrong one.
4. **Most deletions from the answer can't be confirmed.** Only one order of the clue is accepted, and "endless" or "headless", which name no letter, are not.
5. **Tier 2's submission isn't in strict mode.** Tool arguments are checked only after they arrive, so a malformed worksheet costs a round.

## 13. See it for yourself

**Watch a solve, with its token costs.** The first is solved by code. The second uses the LLM and your Groq allowance:

```bash
uv run cryptic-agent solve --clue "Senator arranged crime" --enumeration 7 --tokens
uv run cryptic-agent solve --clue "Senator arranged wrongdoing" --enumeration 7 --tokens
```

**Step through it without spending tokens.** Tests use the scripted LLM. Put `breakpoint()` inside the loop in `_agent_worksheet()` and run:

```bash
uv run pytest tests/agent/test_solver.py::test_a_repeated_tool_call_is_answered_with_a_nudge_not_run_again -s
```

Then type `p messages` at each stop and watch the list grow.

**Read in this order:** `worksheet.py`, `test_verify.py`, `verify.py`, `solver.py`, `test_solver.py`, `chat.py`. The tests are the clearest list of what each rule is for.

**Try breaking a rule.** Change `all(c.passed for c in checks)` to `all(c.passed is not False for c in checks)`, run `uv run pytest tests/agent/test_verify.py`, and see what gets confirmed. Undo it afterwards.

## 14. Test yourself

1. Why does `Check.passed` need three values?
2. Why must a rival charade be searched for with *weaker* evidence than the answer needed?
3. What would go wrong without the "word must be in this message" rule for a guess?
4. "Star back for planet" passes every letter check. Which check stops it, and what does it look up?
5. Why is `submit_answer` a tool rather than an instruction to reply in JSON?

**Answers**

1. "Wrong" and "can't check" need different treatment. Only a definite yes counts towards "confirmed", while the detail tells the LLM which kind of problem it has.
2. Rivals are reasons for doubt. Weaker evidence finds more of them, so the answer has to survive more.
3. The LLM could submit words you never said, and use the replies to find or reveal the answer.
4. "Definition means the answer". It looks for a past clue in which "planet" gave RATS.
5. It lets the LLM finish in any round, mixed with other tools, and gives code an unmistakable signal that it's done.
