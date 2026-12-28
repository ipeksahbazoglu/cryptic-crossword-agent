"""Compare two saved runs clue by clue. Totals hide which clues moved."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from cryptic_agent.evaluation.run import ResultRow


@dataclass(frozen=True)
class Change:
    gained: list[tuple[ResultRow, ResultRow]]  # (before, after)
    lost: list[tuple[ResultRow, ResultRow]]
    unchanged: int


@dataclass(frozen=True)
class Comparison:
    shared: int
    only_before: int
    only_after: int
    right: Change
    backed: Change  # every part backed: status "confirmed"


def compare(before: Sequence[ResultRow], after: Sequence[ResultRow]) -> Comparison:
    """Only clues in both runs are compared. Runs with and without crossing letters
    can be compared: that is how their effect is measured."""
    old = {r.key: r for r in before}
    new = {r.key: r for r in after}
    pairs = [(old[k], new[k]) for k in sorted(old.keys() & new.keys())]

    def change(good: Callable[[ResultRow], bool]) -> Change:
        return Change(
            gained=[(a, b) for a, b in pairs if good(b) and not good(a)],
            lost=[(a, b) for a, b in pairs if good(a) and not good(b)],
            unchanged=sum(good(a) == good(b) for a, b in pairs),
        )

    return Comparison(
        shared=len(pairs),
        only_before=len(old) - len(pairs),
        only_after=len(new) - len(pairs),
        right=change(lambda r: r.right),
        backed=change(lambda r: r.status == "confirmed"),
    )


def format_comparison(found: Comparison) -> str:
    lines = [f"Clues in both runs: {found.shared}"]
    if not found.shared:
        lines.append("WARNING: the runs share no clues, so there is nothing to compare.")
    if found.only_before or found.only_after:
        lines.append(f"  only in the first: {found.only_before}, second: {found.only_after}")
    for title, change in (("Right", found.right), ("Fully backed", found.backed)):
        lines.append(
            f"{title}: gained {len(change.gained)}, lost {len(change.lost)}, "
            f"unchanged {change.unchanged}"
        )
    for title, change in (("Right", found.right), ("Fully backed", found.backed)):
        for direction, pairs in (("gained", change.gained), ("lost", change.lost)):
            if pairs:
                lines += ["", f"{title}, {direction}:"]
                lines += [
                    f"  {b.clue} ({b.enumeration}) [{b.expected}]: "
                    f"{a.answer or '-'} {a.status} -> {b.answer or '-'} {b.status}"
                    for a, b in pairs
                ]
    return "\n".join(lines)
