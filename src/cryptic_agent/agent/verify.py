"""Check the model's worksheet with code, and decide the verdict.

The model's own confidence is never enough. An answer is CONFIRMED only when:
  - it fits the enumeration (and crossing-letter pattern) and is a real word,
  - every definition sits where the worksheet says (start, end or whole clue), and
    none is a cross-reference ("See 12", "7 down"),
  - every wordplay step is verified mechanically and produces letters (double and
    cryptic definitions have none, so they stay pencilled; so does a homophone),
  - the pieces the steps produce join up into the answer,
  - every clue word, and every sign like £, has exactly one role (definition,
    indicator, fodder or link); a link word must be a genuine one ("a", "for", "in":
    charade.LINK_WORDS), a double or cryptic definition step gives no role, and a step
    whose fodder holds a sign or number, or whose indicator is a number, is unchecked,
  - a hidden word has an indicator and is not just whole words of its fodder,
  - past clues in the lexicon link every definition to this answer (the thesaurus
    alone is not enough unless THESAURUS_COUNTS is set). Mechanics prove letters, not
    meaning, and a rival answer may come from another mechanism or from the same one
    (SORE, ORES and ROES are all anagrams of "rose"), so this is asked of every answer,
  - if any step is a charade: every step is one, each part has strict evidence
    (charade.py), the parts run in clue order with only link words around them, and
    the clue explains no other answer as a charade, even on loose evidence and as
    separate words (CAR PAL for CAR PET at (3,3)),
  - if any step is a container: it is the only step, both parts have strict evidence, a
    known container indicator stands between them with only link words around, and the
    clue explains no other answer as a container or a charade, even on loose evidence,
    nor by its own letters as tier 0 would (container.py),
  - if a deletion takes letters off the answer itself, and the clue describes what is left
    (CLOUD without C is LOUD): it is the only step, that is how the whole clue reads on
    strict evidence, and no other answer is found: by a deletion either way round, a
    container, a charade or the clue's own letters, nor any word with the removed letters
    put back elsewhere (takeaway.py). Only there may "can" and "still" be link words,
  - a charade or container has no rival that is such a takeaway on strict evidence,
  - and the model itself is not unsure.
Otherwise it is PENCILLED (fits, but not proven) or UNSURE (doesn't even fit).

A check's `passed` is True, False, or None for "code can't tell" (e.g. a
homophone). Only True counts towards CONFIRMED; only False is a fault to report.

A step can work on an earlier step's letters ("documentaries" minus AIM, then an
anagram of DOCUENTRES): its fodder is that step's `produces`, not clue words. Then
  - it needs its own indicator, and a checked step to build on that isn't an anagram
    (letters in any order could be trimmed into almost anything),
  - the pieces that must join into the answer are the steps nothing later works on,
  - the other real words it reports include those from every way the earlier step
    could have gone (CLAMP clipped is LAMP or CLAM, so mixed it is PALM or CALM).
A charade part can't: its fodder must be clue words in clue order.
"""

import unicodedata
from collections import Counter
from collections.abc import Collection
from itertools import combinations
from typing import Literal

from pydantic import BaseModel, ConfigDict

from cryptic_agent.agent.charade import (
    MAX_WORDS,
    _variants,
    accepted_answers,
    explain_part,
    find_charades,
    in_clue_order,
    is_link,
)
from cryptic_agent.agent.container import (
    explain_container,
    fills_clue,
    find_containers,
    is_container_indicator,
    letter_rivals,
)
from cryptic_agent.agent.takeaway import (
    Takeaway,
    find_takeaways,
    is_remainder_link,
    takeaway_rivals,
)
from cryptic_agent.agent.worksheet import Worksheet, WorksheetStep
from cryptic_agent.lexicon.store import Lexicon
from cryptic_agent.models import normalize_answer, normalize_phrase
from cryptic_agent.tools.dictionary import Dictionary
from cryptic_agent.tools.wordplay import (
    LetterSelection,
    check_answer,
    matches_pattern,
    select_letters,
)

Status = Literal["confirmed", "pencilled", "unsure"]


class Check(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    passed: bool | None
    detail: str


class Verdict(BaseModel):
    model_config = ConfigDict(frozen=True)

    answer: str
    status: Status
    checks: list[Check]
    # What the answer becomes when a takeaway's letters go (LOUD for CLOUD): nearly the answer.
    remainders: tuple[str, ...] = ()

    def failed(self) -> list[Check]:
        return [c for c in self.checks if c.passed is False]


def _in_clue(clue: str, phrase: str) -> bool:
    """Whole clue words. 'of ... for' (a split indicator) means each piece is in the clue."""
    pieces = [p for p in phrase.replace("\u2026", "...").split("...") if p.strip()]
    return bool(pieces) and all(
        f" {normalize_phrase(p)} " in f" {normalize_phrase(clue)} " for p in pieces
    )


def _symbols(text: str) -> list[str]:
    """Signs like £ or $: they stand for letters, but normalize_phrase() drops them."""
    return [c for c in text if unicodedata.category(c).startswith("S")]


def _builds_on(steps: list[WorksheetStep], clue: str) -> list[int | None]:
    """Which earlier step's letters each step works on, if any.

    Fodder that is in the clue is read as clue words, so it always needs a role there.
    """
    found: list[int | None] = []
    for step in steps:
        fodder = normalize_answer(step.fodder)
        usable = not _in_clue(clue, step.fodder)
        earlier = (
            j
            for j in range(len(found))
            if usable and j not in found and normalize_answer(steps[j].produces) == fodder
        )
        found.append(next(earlier, None))
    return found


def _without(word: str, removed: str) -> set[str]:
    """The word less these letters, taken from anywhere; what is left stays in order."""
    left = {("", removed)}
    for c in word:
        left = {(kept + c, todo) for kept, todo in left} | {
            (kept, todo.replace(c, "", 1)) for kept, todo in left if c in todo
        }
    return {kept for kept, todo in left if not todo}


def _deletions(fodder: str, *, scattered: bool) -> set[str]:
    """What is left of a word without its first or last letters, or, given two words,
    of one without the other: an unbroken run, or `scattered` letters."""
    words = [w for w in map(normalize_answer, fodder.split()) if w]
    left: set[str] = set()
    if len(words) == 1:
        left = {words[0][1:], words[0][:-1], words[0][1:-1]}
    elif len(words) == 2:
        for word, removed in (words, words[::-1]):
            if scattered:
                left |= _without(word, removed)
            else:
                at = (i for i in range(len(word)) if word.startswith(removed, i))
                left |= {word[:i] + word[i + len(removed) :] for i in at}
    return left


def _check_deletion(
    step: WorksheetStep, clue: str, *, chained: bool, scattered: bool
) -> tuple[bool | None, str]:
    """Never False: the letters may come from a synonym of the fodder ('Bird almost' =
    TER(N)), which code can't see."""
    words = [w for w in step.fodder.split() if normalize_answer(w)]
    if len(words) > 2:
        return None, "can't be checked: give the fodder as the word and the word removed"
    if not chained and not all(_in_clue(clue, w) for w in words):
        return None, "fodder is not words of the clue"
    produces = normalize_answer(step.produces)
    left = _deletions(step.fodder, scattered=scattered)
    # An anagram follows `scattered` letters, so the order they are written in is free.
    if produces in left or (scattered and sorted(produces) in map(sorted, left)):
        return True, "one word taken out of the other" if len(words) == 2 else "end letters removed"
    return None, "not the fodder's own letters, or removed in a way code can't check"


def _check_step(
    step: WorksheetStep,
    clue: str,
    answer: str,
    lexicon: Lexicon | None,
    exclude_urls: Collection[str],
    *,
    chained: bool,
    scattered: bool,
) -> Check:
    """Verify one wordplay step with code, where its mechanism allows that.

    chained: the fodder is an earlier step's letters. scattered: an anagram works on
    this step's letters next, so a deletion may take letters from anywhere.
    """
    name = f"wordplay: {step.mechanism} of {step.fodder!r}"
    if not normalize_answer(step.produces):
        return Check(name=name, passed=False, detail="produces no letters")
    if _symbols(step.fodder) or any(c.isdigit() for c in step.fodder):  # £ or 50 for L
        return Check(name=name, passed=None, detail="a symbol or number in the fodder")
    literal = step.mechanism in ("anagram", "hidden_word", "acrostic", "alternation")
    if literal and not chained and not _in_clue(clue, step.fodder):
        # These mechanisms use clue words verbatim; others may use a synonym.
        return Check(name=name, passed=False, detail="fodder is not words of the clue")
    if step.indicator and not _in_clue(clue, step.indicator):
        return Check(name=name, passed=False, detail=f"indicator {step.indicator!r} not in clue")
    if step.indicator and any(c.isdigit() for c in step.indicator):  # "10": a cross-reference
        return Check(name=name, passed=None, detail="a number is not an indicator")
    if not step.indicator and (chained or step.mechanism in ("deletion", "hidden_word")):
        return Check(name=name, passed=None, detail="no indicator in the clue for this")

    fodder, produces = normalize_answer(step.fodder), normalize_answer(step.produces)
    if step.mechanism == "anagram":
        ok = sorted(fodder) == sorted(produces) and fodder != produces
        return Check(name=name, passed=ok, detail="letters rearrange" if ok else "letters differ")
    if step.mechanism == "hidden_word":
        words = [normalize_answer(w) for w in step.fodder.split()]
        runs = {"".join(words[i:j]) for i, j in combinations(range(len(words) + 1), 2)}
        if produces in runs or produces[::-1] in runs:
            return Check(name=name, passed=False, detail="whole words, not hidden in them")
        ok = produces in fodder or produces[::-1] in fodder
        return Check(name=name, passed=ok, detail="hidden there" if ok else "not hidden there")
    if step.mechanism in ("acrostic", "alternation"):
        ways: tuple[LetterSelection, ...] = (
            ("first", "last") if step.mechanism == "acrostic" else ("odd", "even")
        )
        ok = produces in {select_letters(step.fodder, way).letters for way in ways}
        return Check(name=name, passed=ok, detail="letters match" if ok else "letters differ")
    if step.mechanism == "reversal" and fodder[::-1] == produces:
        if not chained and not _in_clue(clue, step.fodder):  # a synonym code can't see
            return Check(name=name, passed=None, detail="fodder is not words of the clue")
        return Check(name=name, passed=True, detail="fodder reversed")
    if step.mechanism == "deletion":
        passed, detail = _check_deletion(step, clue, chained=chained, scattered=scattered)
        return Check(name=name, passed=passed, detail=detail)
    if step.mechanism == "charade" and lexicon is not None:
        parts = explain_part(step.fodder, produces, answer, lexicon, exclude_urls)
        if parts:
            detail = " + ".join(f"{p.letters} ({p.text})" for p in parts)
            return Check(name=name, passed=True, detail=detail)
        return Check(name=name, passed=None, detail="no past clue or abbreviation for this")
    if step.mechanism == "container" and lexicon is not None:
        if not step.indicator or not is_container_indicator(step.indicator, lexicon, exclude_urls):
            return Check(name=name, passed=None, detail="no known container indicator")
        nested = explain_container(step.fodder, produces, lexicon, exclude_urls)
        if nested:
            outer, inner = nested[0]
            detail = f"{inner.letters} ({inner.text}) inside {outer.letters} ({outer.text})"
            return Check(name=name, passed=True, detail=detail)
        return Check(
            name=name,
            passed=None,
            detail="no past clue or abbreviation puts one part of the fodder inside the other",
        )
    return Check(name=name, passed=None, detail="can't be checked by code yet")


def _other_explanations(
    clue: str,
    enumeration: str,
    dictionary: Dictionary,
    lexicon: Lexicon,
    *,
    pattern: str | None,
    exclude_urls: Collection[str],
) -> set[str]:
    """Every answer the clue explains as a charade or container on loose evidence, or by its
    own letters."""
    found = letter_rivals(
        clue, enumeration, dictionary, lexicon, pattern=pattern, exclude_urls=exclude_urls
    )
    for find in (find_charades, find_containers):
        explained = find(
            clue,
            enumeration,
            dictionary,
            lexicon,
            strict=False,
            pattern=pattern,
            exclude_urls=exclude_urls,
        )
        found |= {e.answer for e in explained}
    return found


def _synonym_problems(
    mechanism: Literal["charade", "container"],
    worksheet: Worksheet,
    step_checks: list[Check],
    clue: str,
    enumeration: str,
    dictionary: Dictionary,
    lexicon: Lexicon | None,
    pattern: str | None,
    exclude_urls: Collection[str],
) -> list[str]:
    """Why a parse with a charade or container step can't be trusted. Synonyms are weaker
    evidence than letters, so nothing may be left open."""
    if lexicon is None:
        return ["no lexicon to check the parts"]
    problems: list[str] = []
    steps = worksheet.wordplay
    if any(s.mechanism != mechanism for s in steps) or not all(c.passed for c in step_checks):
        problems.append(f"not every step is a supported {mechanism}")

    words = normalize_phrase(clue).split()
    size = (
        len(normalize_phrase(worksheet.definitions[0].text).split()) if worksheet.definitions else 0
    )
    at_start = bool(size) and worksheet.definitions[0].position == "start"
    rest = words[size:] if at_start else words[: len(words) - size]
    if mechanism == "charade":
        fodders = [normalize_phrase(s.fodder).split() for s in steps]
        in_place = in_clue_order(rest, fodders)
        order = "parts in clue order"
    else:
        in_place = any(
            fills_clue(rest, parts, steps[0].indicator or "")
            for parts in explain_container(
                steps[0].fodder, steps[0].produces, lexicon, exclude_urls
            )
        )
        order = "one container with its indicator between the parts"
        if size > MAX_WORDS:
            problems.append("a definition too long to look for rivals of")
    if len(worksheet.definitions) != 1 or not in_place:
        problems.append(f"not one definition, then {order} and link words")

    if mechanism == "container":
        found = _other_explanations(
            clue, enumeration, dictionary, lexicon, pattern=pattern, exclude_urls=exclude_urls
        )
    else:
        charades = find_charades(
            clue,
            enumeration,
            dictionary,
            lexicon,
            strict=False,
            pattern=pattern,
            exclude_urls=exclude_urls,
        )
        found = {c.answer for c in charades}
    # On strict evidence only, as at tier 0: a loose search blocked 112 right answers of 260.
    takeaways = find_takeaways(
        clue, enumeration, dictionary, lexicon, pattern=pattern, exclude_urls=exclude_urls
    )
    found |= {t.answer for t in takeaways}
    if rivals := sorted(found - {normalize_answer(worksheet.answer)}):
        problems.append(f"the clue also explains {', '.join(rivals[:5])}")
    return problems


def _takeaways(
    worksheet: Worksheet,
    clue: str,
    enumeration: str,
    dictionary: Dictionary,
    lexicon: Lexicon | None,
    pattern: str | None,
    exclude_urls: Collection[str],
) -> list[Takeaway]:
    """The answer - removed = remainder readings this worksheet states, if the clue has any:
    more than one if the clue's words can stand for different letters."""
    if lexicon is None or len(worksheet.definitions) != 1 or len(worksheet.wordplay) != 1:
        return []
    [definition], [step] = worksheet.definitions, worksheet.wordplay
    answer = normalize_answer(worksheet.answer)
    if step.mechanism != "deletion" or normalize_answer(step.produces) != answer:
        return []
    used = step.fodder + (step.indicator or "")
    if _symbols(used) or any(c.isdigit() for c in used):
        return []  # as for every other step: no evidence accounts for a sign or number
    stated = (answer, normalize_phrase(definition.text), normalize_phrase(step.indicator or ""))
    found: list[Takeaway] = []
    for t in find_takeaways(
        clue, enumeration, dictionary, lexicon, pattern=pattern, exclude_urls=exclude_urls
    ):
        parts = (t.removed.text, t.remainder.text)
        if stated == (
            t.answer,
            normalize_phrase(t.definition.text),
            normalize_phrase(t.indicator),
        ) and normalize_phrase(step.fodder) in {
            normalize_phrase(" ".join(p)) for p in (parts, parts[::-1])
        }:
            found.append(t)
    return found


def _outcomes(step: WorksheetStep, fodder: str, *, scattered: bool = False) -> set[str]:
    """All the letters this step could have taken from the fodder. Empty for an anagram
    (too many) and for mechanisms code can't check."""
    letters = normalize_answer(fodder)
    if step.mechanism == "hidden_word":
        runs = {letters[i:j] for i, j in combinations(range(len(letters) + 1), 2)}
        return runs | {run[::-1] for run in runs}
    if step.mechanism in ("acrostic", "alternation"):
        ways: tuple[LetterSelection, ...] = (
            ("first", "last") if step.mechanism == "acrostic" else ("odd", "even")
        )
        return {select_letters(fodder, way).letters for way in ways}
    if step.mechanism == "reversal":
        return {letters[::-1]}
    if step.mechanism == "deletion":
        return _deletions(fodder, scattered=scattered)
    return set()


def _other_words(
    step: WorksheetStep, fodders: Collection[str], answer: str, dictionary: Dictionary
) -> set[str]:
    """Other real words the same wordplay could have produced from any of these fodders."""
    found: set[str] = set()
    for fodder in fodders:
        if step.mechanism == "anagram":
            letters = normalize_answer(fodder)
            found |= set(dictionary.anagrams(letters)) - {letters}
        else:
            made = _outcomes(step, fodder)
            found |= {w for w in made if len(w) == len(answer) and w in dictionary}
    return found - {answer}


# Measured on tier 0 (PR #28): with the thesaurus counting, 2 wrong confirms in 31,720
# clues (TERSE, SPONGE); without it 0, at the cost of 105 right ones. Charades and
# containers never count the thesaurus, whatever this says.
THESAURUS_COUNTS = False


def _means(
    text: str, answer: str, lexicon: Lexicon, exclude_urls: Collection[str], *, synonyms: bool
) -> bool:
    """Does the lexicon link this definition to the answer?"""
    if answer in accepted_answers(text, lexicon, exclude_urls):
        return True
    thesaurus = {t for v in _variants(text) for t in lexicon.synonyms(v, length=len(answer))}
    return THESAURUS_COUNTS and not synonyms and answer in thesaurus


def verify(
    worksheet: Worksheet,
    clue: str,
    enumeration: str,
    dictionary: Dictionary,
    *,
    pattern: str | None = None,
    lexicon: Lexicon | None = None,
    exclude_urls: Collection[str] = (),
) -> Verdict:
    answer = normalize_answer(worksheet.answer)
    checks: list[Check] = []

    fit = check_answer(dictionary, answer, enumeration)
    checks.append(
        Check(
            name="answer fits",
            passed=fit.length_ok,
            detail=f"{len(answer)} letters for ({enumeration})",
        )
    )
    checks.append(
        Check(
            name="real word",
            passed=fit.valid if fit.length_ok else None,
            detail="in the dictionary" if fit.valid else f"unknown: {fit.unknown_words}",
        )
    )
    if pattern:
        checks.append(
            Check(name="crossing letters", passed=matches_pattern(answer, pattern), detail=pattern)
        )

    clue_phrase = normalize_phrase(clue)
    for d in worksheet.definitions:
        text = normalize_phrase(d.text)
        at = {
            "start": clue_phrase.startswith(text + " ") or clue_phrase == text,
            "end": clue_phrase.endswith(" " + text) or clue_phrase == text,
            "whole": clue_phrase == text,
        }[d.position]
        # Worded to make sense on its own: tier 2 shows failures to the model.
        detail = f"at the {d.position}" if text and at else f"not at the {d.position} of the clue"
        passed: bool | None = bool(text) and at
        if passed and any(c.isdigit() for c in text):  # "See 12", "7 down"
            passed, detail = None, "a cross-reference to another clue: code can't follow it"
        checks.append(Check(name=f"definition {d.text!r}", passed=passed, detail=detail))
    if not worksheet.definitions:
        checks.append(Check(name="definition", passed=False, detail="no definition given"))

    steps = [
        s
        for s in worksheet.wordplay
        if s.mechanism not in ("double_definition", "cryptic_definition")
    ]
    builds_on = _builds_on(steps, clue)
    fodders: list[set[str]] = []  # what each step may have worked on
    outcomes: list[set[str]] = []  # and what it could have made of it
    step_checks: list[Check] = []
    for i, (s, j) in enumerate(zip(steps, builds_on, strict=True)):
        scattered = i in builds_on and steps[builds_on.index(i)].mechanism == "anagram"
        if j is not None:  # letters, not words: the model's spacing means nothing
            s = s.model_copy(update={"fodder": normalize_answer(s.fodder)})
        fodders.append({s.fodder} if j is None else outcomes[j])
        outcomes.append({o for f in fodders[i] for o in _outcomes(s, f, scattered=scattered)})
        check = _check_step(
            s, clue, answer, lexicon, exclude_urls, chained=j is not None, scattered=scattered
        )
        if j is not None and check.passed:
            if not step_checks[j].passed or steps[j].mechanism == "anagram":
                detail = f"{check.detail}, but builds on letters code can't be sure of"
                check = check.model_copy(update={"passed": None, "detail": detail})
            elif normalize_answer(s.produces) == s.fodder or (
                s.mechanism == "anagram" and normalize_answer(s.produces) in fodders[i]
            ):
                check = check.model_copy(update={"passed": False, "detail": "changes nothing"})
        step_checks.append(check)
    takeaways: list[Takeaway] = []
    if step_checks and step_checks[0].passed is None:
        takeaways = _takeaways(
            worksheet, clue, enumeration, dictionary, lexicon, pattern, exclude_urls
        )
    takeaway = takeaways[0] if takeaways else None
    if takeaway:
        gone, left = takeaway.removed, takeaway.remainder
        detail = f"without {gone.letters} ({gone.text}) it is {left.letters} ({left.text})"
        step_checks = [step_checks[0].model_copy(update={"passed": True, "detail": detail})]
    checks.extend(step_checks)

    # The answer is built from the steps nothing later works on.
    final = [i for i in range(len(steps)) if i not in builds_on]
    if len(final) == 1 and step_checks[final[0]].passed is not False:
        built = normalize_answer(steps[final[0]].produces)
        checks.append(
            Check(
                name="wordplay builds the answer",
                passed=built == answer,
                detail=f"{built} vs {answer}",
            )
        )
    elif len(final) > 1:
        joined = "".join(normalize_answer(steps[i].produces) for i in final)
        checks.append(
            Check(
                name="wordplay builds the answer",
                passed=True if joined == answer else None,
                detail="pieces join to the answer"
                if joined == answer
                else "pieces combine non-linearly",
            )
        )

    # Double and cryptic definition steps are checked by nothing, so give no role.
    roles = [d.text for d in worksheet.definitions]
    roles += [s.indicator for s in steps if s.indicator]
    # Letters from an earlier step are not clue words, so they take no role.
    chained = [s for s, j in zip(steps, builds_on, strict=True) if j is not None]
    roles += [s.fodder for s in steps if not any(s is c for c in chained)]
    signs = _symbols("".join(roles))  # £ stands for letters: a link word never explains it
    roles += worksheet.link_words
    # Count words, so a repeated clue word needs a role each time it appears, and no
    # word can serve twice (as definition and fodder, say). An &lit clue is the
    # exception: the whole clue is the definition and also the wordplay.
    in_clue = Counter(clue_phrase.split() + _symbols(clue))
    in_roles = Counter(" ".join(normalize_phrase(r) for r in roles).split() + signs)
    and_lit = any(d.position == "whole" for d in worksheet.definitions)
    missing = sorted((in_clue - in_roles).elements())
    reused = [] if and_lit else sorted((in_roles - in_clue).elements())
    # A leftover word the worksheet calls a link must really be one: "a", "for", "in"...
    # A takeaway has already placed every word, so its own links ("can", "still") count.
    is_real_link = is_remainder_link if takeaway else is_link
    not_links = [w for w in worksheet.link_words if not all(map(is_real_link, w.split()))]
    problems = (
        [f"unexplained: {missing}"] * bool(missing)
        + [f"used more often than it appears: {reused}"] * bool(reused)
        + [f"not link words: {not_links}"] * bool(not_links)
    )
    checks.append(
        Check(
            name="every word has a role",
            passed=not problems,
            detail="; ".join(problems) or "all words accounted for",
        )
    )

    # Other real words the same wordplay could have made: shown when the definition
    # can't pick this answer.
    verified = [i for i in final if step_checks[i].passed]
    others = sorted(
        {w for i in verified for w in _other_words(steps[i], fodders[i], answer, dictionary)}
    )
    synonyms = bool(takeaway) or any(s.mechanism in ("charade", "container") for s in steps)
    for mechanism in ("charade", "container"):
        if all(s.mechanism != mechanism for s in steps):
            continue
        problems = _synonym_problems(
            mechanism,
            worksheet,
            step_checks,
            clue,
            enumeration,
            dictionary,
            lexicon,
            pattern,
            exclude_urls,
        )
        checks.append(
            Check(
                name=f"{mechanism} is certain",
                passed=None if problems else True,
                detail="; ".join(problems) or "every part supported, no rival answer",
            )
        )
    if takeaway and lexicon is not None:
        found = takeaway_rivals(
            clue, enumeration, dictionary, lexicon, pattern=pattern, exclude_urls=exclude_urls
        )
        found |= _other_explanations(
            clue, enumeration, dictionary, lexicon, pattern=pattern, exclude_urls=exclude_urls
        )
        rivals = sorted(found - {answer})
        checks.append(
            Check(
                name="deletion is certain",
                passed=None if rivals else True,
                detail=f"the clue also explains {', '.join(rivals[:5])}"
                if rivals
                else "every part supported, no rival answer",
            )
        )
    # Mechanics prove letters, not meaning: "Star back for planet" is RATS, and another
    # mechanism may make another word of the same clue. Past clues only: with the
    # thesaurus, "Clear" broke a tie for TERSE (RESET) and "tub" was SPONGE (BREATH).
    supported = lexicon is not None and all(
        _means(d.text, answer, lexicon, exclude_urls, synonyms=synonyms)
        for d in worksheet.definitions
    )  # each one: a second "definition" could soak up a word nothing else explains
    checks.append(
        Check(
            name="definition means the answer",
            passed=True if supported else None,
            detail="found in the lexicon"
            if supported
            else "no past clue links the definition to it"
            + (f"; the wordplay also gives {', '.join(others[:5])}" if others else ""),
        )
    )

    return Verdict(
        answer=answer,
        status=_status(worksheet, checks, step_checks),
        checks=checks,
        remainders=tuple(sorted({t.remainder.letters for t in takeaways})),
    )


def _status(worksheet: Worksheet, checks: list[Check], step_checks: list[Check]) -> Status:
    by_name = {c.name: c for c in checks}
    pattern = by_name.get("crossing letters")
    if not by_name["answer fits"].passed or (pattern is not None and not pattern.passed):
        return "unsure"
    # Every check must say yes: "can't tell" is not enough, for a step either. Double
    # and cryptic definitions have no mechanics to check, so they stay pencilled.
    if worksheet.confidence == "confirmed" and step_checks and all(c.passed for c in checks):
        return "confirmed"
    return "pencilled"
