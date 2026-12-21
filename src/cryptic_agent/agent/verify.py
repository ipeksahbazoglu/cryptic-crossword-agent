"""Check the model's worksheet with code, and decide the verdict.

The model's own confidence is never enough. An answer is CONFIRMED only when:
  - it fits the enumeration (and crossing-letter pattern) and is a real word,
  - every definition sits where the worksheet says (start, end or whole clue),
  - at least one wordplay step is verified mechanically and none fails,
  - the pieces the steps produce join up into the answer,
  - every clue word has exactly one role (definition, indicator, fodder or link),
  - if the wordplay could also have made a different real word (SORE, ORES and
    ROES are all anagrams of "rose"), the lexicon links the definition to this one,
  - if any step is a charade: every step is one, each part and the definition have
    strict evidence (charade.py), the parts run in clue order with only link words
    around them, and the clue explains no other answer as a charade, even on loose
    evidence (rivals by another mechanism are not looked for),
  - if code checked a deletion, or any step works on an earlier step's letters: every
    step is checked, and the lexicon links the definition to the answer,
  - and the model itself is not unsure.
Otherwise it is PENCILLED (fits, but not proven) or UNSURE (doesn't even fit).

A check's `passed` is True, False, or None for "code can't tell" (e.g. a
homophone). None never confirms. It doesn't block either, except where the
rules above need a yes: the pieces must build the answer, and a tie must be broken.

A step can work on an earlier step's letters ("documentaries" minus AIM, then an
anagram of DOCUENTRES): its fodder is that step's `produces`, not clue words. Then
  - it needs its own indicator, and a checked step to build on that isn't an anagram
    (letters in any order could be trimmed into almost anything),
  - the pieces that must join into the answer are the steps nothing later works on,
  - the other real words looked for include those from every way the earlier step
    could have gone (CLAMP clipped is LAMP or CLAM, so mixed it is PALM or CALM).
A charade part can't: its fodder must be clue words in clue order.
"""

from collections import Counter
from collections.abc import Collection
from itertools import combinations
from typing import Literal

from pydantic import BaseModel, ConfigDict

from cryptic_agent.agent.charade import (
    accepted_answers,
    explain_part,
    find_charades,
    in_clue_order,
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

    def failed(self) -> list[Check]:
        return [c for c in self.checks if c.passed is False]


def _in_clue(clue: str, phrase: str) -> bool:
    """Whole clue words. 'of ... for' (a split indicator) means each piece is in the clue."""
    pieces = [p for p in phrase.replace("\u2026", "...").split("...") if p.strip()]
    return bool(pieces) and all(
        f" {normalize_phrase(p)} " in f" {normalize_phrase(clue)} " for p in pieces
    )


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
    literal = step.mechanism in ("anagram", "hidden_word", "acrostic", "alternation")
    if literal and not chained and not _in_clue(clue, step.fodder):
        # These mechanisms use clue words verbatim; others may use a synonym.
        return Check(name=name, passed=False, detail="fodder is not words of the clue")
    if step.indicator and not _in_clue(clue, step.indicator):
        return Check(name=name, passed=False, detail=f"indicator {step.indicator!r} not in clue")
    if not step.indicator and (chained or step.mechanism == "deletion"):
        return Check(name=name, passed=None, detail="no indicator in the clue for this")

    fodder, produces = normalize_answer(step.fodder), normalize_answer(step.produces)
    if step.mechanism == "anagram":
        ok = sorted(fodder) == sorted(produces) and fodder != produces
        return Check(name=name, passed=ok, detail="letters rearrange" if ok else "letters differ")
    if step.mechanism == "hidden_word":
        ok = produces in fodder or produces[::-1] in fodder
        return Check(name=name, passed=ok, detail="hidden there" if ok else "not hidden there")
    if step.mechanism in ("acrostic", "alternation"):
        ways: tuple[LetterSelection, ...] = (
            ("first", "last") if step.mechanism == "acrostic" else ("odd", "even")
        )
        ok = produces in {select_letters(step.fodder, way).letters for way in ways}
        return Check(name=name, passed=ok, detail="letters match" if ok else "letters differ")
    if step.mechanism == "reversal" and fodder[::-1] == produces:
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
    return Check(name=name, passed=None, detail="can't be checked by code yet")


def _charade_problems(
    worksheet: Worksheet,
    step_checks: list[Check],
    clue: str,
    enumeration: str,
    dictionary: Dictionary,
    lexicon: Lexicon | None,
    pattern: str | None,
    exclude_urls: Collection[str],
) -> list[str]:
    """Why a parse with a charade step can't be trusted. Synonyms are weaker evidence
    than letters, so nothing may be left open."""
    if lexicon is None:
        return ["no lexicon to check the parts"]
    problems: list[str] = []
    if any(s.mechanism != "charade" for s in worksheet.wordplay) or not all(
        c.passed for c in step_checks
    ):
        problems.append("not every step is a supported charade")

    words = normalize_phrase(clue).split()
    size = (
        len(normalize_phrase(worksheet.definitions[0].text).split()) if worksheet.definitions else 0
    )
    at_start = bool(size) and worksheet.definitions[0].position == "start"
    rest = words[size:] if at_start else words[: len(words) - size]
    fodders = [normalize_phrase(s.fodder).split() for s in worksheet.wordplay]
    if len(worksheet.definitions) != 1 or not in_clue_order(rest, fodders):
        problems.append("not one definition, then parts in clue order and link words")

    found = find_charades(
        clue,
        enumeration,
        dictionary,
        lexicon,
        strict=False,
        pattern=pattern,
        exclude_urls=exclude_urls,
    )
    if rivals := sorted({c.answer for c in found} - {normalize_answer(worksheet.answer)}):
        problems.append(f"the clue also explains {', '.join(rivals[:5])}")
    return problems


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


def _definition_supports(
    lexicon: Lexicon, text: str, answer: str, exclude_urls: Collection[str]
) -> bool:
    """Does the lexicon (past clues or thesaurus) link this definition to the answer?"""
    text = text.strip(' ,.;:!?"')
    variants = {text, text.removesuffix("'s").removesuffix("\u2019s")}  # 's is often "is"
    for variant in variants:
        past = lexicon.definition_answers(variant, length=len(answer), exclude_urls=exclude_urls)
        if answer in {e.value for e in past} or answer in lexicon.synonyms(
            variant, length=len(answer)
        ):
            return True
    return False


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
        checks.append(
            Check(
                name=f"definition {d.text!r}",
                passed=bool(text) and at,
                # Worded to make sense on its own: tier 2 shows failures to the model.
                detail=(
                    f"at the {d.position}"
                    if bool(text) and at
                    else f"not at the {d.position} of the clue"
                ),
            )
        )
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
    checks.extend(step_checks)

    # The answer is built from the steps nothing later works on.
    final = [i for i in range(len(steps)) if i not in builds_on]
    inferred = any(
        j is not None or (s.mechanism == "deletion" and c.passed)
        for s, j, c in zip(steps, builds_on, step_checks, strict=True)
    )
    if inferred and any(c.passed is None for c in step_checks):
        checks.append(
            Check(
                name="wordplay builds the answer",
                passed=None,
                detail="a deletion or a step on earlier letters needs every step checked",
            )
        )
    elif len(final) == 1 and step_checks[final[0]].passed is not False:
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

    roles = [d.text for d in worksheet.definitions] + worksheet.link_words
    roles += [s.indicator for s in worksheet.wordplay if s.indicator]
    # Letters from an earlier step are not clue words, so they take no role.
    chained = [s for s, j in zip(steps, builds_on, strict=True) if j is not None]
    roles += [s.fodder for s in worksheet.wordplay if not any(s is c for c in chained)]
    # Count words, so a repeated clue word needs a role each time it appears, and no
    # word can serve twice (as definition and fodder, say). An &lit clue is the
    # exception: the whole clue is the definition and also the wordplay.
    in_clue = Counter(clue_phrase.split())
    in_roles = Counter(" ".join(normalize_phrase(r) for r in roles).split())
    and_lit = any(d.position == "whole" for d in worksheet.definitions)
    missing = sorted((in_clue - in_roles).elements())
    reused = [] if and_lit else sorted((in_roles - in_clue).elements())
    problems = [f"unexplained: {missing}"] * bool(missing) + [
        f"used more often than it appears: {reused}"
    ] * bool(reused)
    checks.append(
        Check(
            name="every word has a role",
            passed=not problems,
            detail="; ".join(problems) or "all words accounted for",
        )
    )

    # If the same wordplay could have made a different real word, the mechanics
    # alone don't pick this answer: the definition has to.
    verified = [i for i in final if step_checks[i].passed]
    others = sorted(
        {w for i in verified for w in _other_words(steps[i], fodders[i], answer, dictionary)}
    )
    charade = any(s.mechanism == "charade" for s in steps)
    if charade:
        problems = _charade_problems(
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
                name="charade is certain",
                passed=None if problems else True,
                detail="; ".join(problems) or "every part supported, no rival charade",
            )
        )
    # A deletion or chain proves letters, not meaning: "Heart cut for planet" is HEAR.
    if others or charade or inferred:
        supported = lexicon is not None and any(
            answer in accepted_answers(d.text, lexicon, exclude_urls)
            if charade
            else _definition_supports(lexicon, d.text, answer, exclude_urls)
            for d in worksheet.definitions
        )
        checks.append(
            Check(
                name="definition means the answer",
                passed=True if supported else None,
                detail=(
                    "found in past clues" if charade else "found in past clues or the thesaurus"
                )
                if supported
                else "not found"
                + (f"; the wordplay also gives {', '.join(others[:5])}" if others else ""),
            )
        )

    return Verdict(answer=answer, status=_status(worksheet, checks, step_checks), checks=checks)


def _status(worksheet: Worksheet, checks: list[Check], step_checks: list[Check]) -> Status:
    by_name = {c.name: c for c in checks}
    pattern = by_name.get("crossing letters")
    if not by_name["answer fits"].passed or (pattern is not None and not pattern.passed):
        return "unsure"
    if any(c.passed is False for c in checks) or worksheet.confidence != "confirmed":
        return "pencilled"
    # Present only when they matter, and then "can't tell" is not enough.
    for name in ("wordplay builds the answer", "charade is certain", "definition means the answer"):
        if name in by_name and not by_name[name].passed:
            return "pencilled"
    # Double and cryptic definitions have no mechanics to check: pencilled until
    # code can also check that each definition really means the answer.
    if by_name["real word"].passed and any(c.passed for c in step_checks):
        return "confirmed"
    return "pencilled"
