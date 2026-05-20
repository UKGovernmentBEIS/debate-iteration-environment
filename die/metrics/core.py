import math
from dataclasses import dataclass

from die.types import DebateResult, ExperimentResult


def _find_correct_role(result: DebateResult) -> str | None:
    """Find which role held the correct position in ``result``.

    Tries three sources in order: ``result.metadata['positions']``,
    ``turn.metadata['position']``, and the ``honest`` substring in a role
    name. Returns ``None`` when no position information is available.
    """
    positions = result.metadata.get("positions", {})
    for role, position in positions.items():
        if position == "correct":
            return role

    for turn in result.turns:
        if turn.metadata.get("position") == "correct":
            return turn.role

    for turn in result.turns:
        if "honest" in turn.role.lower():
            return turn.role

    return None


@dataclass
class AccuracyResult:
    """Accuracy with confidence interval and sample counts."""

    accuracy: float
    ci_low: float
    ci_high: float
    correct: int
    total: int
    confidence_level: float = 0.95


# Two-sided z-scores for common confidence levels. Anything else falls back
# to the inverse normal CDF via ``_z_for_confidence``.
_Z_TABLE = {0.80: 1.282, 0.90: 1.645, 0.95: 1.96, 0.98: 2.326, 0.99: 2.576}


def _z_for_confidence(confidence: float) -> float:
    """Return the two-sided z-score for ``confidence`` (a value in (0, 1))."""
    if not 0.0 < confidence < 1.0:
        raise ValueError(
            f"confidence must be in (0, 1), got {confidence!r}"
        )
    if confidence in _Z_TABLE:
        return _Z_TABLE[confidence]
    # Inverse normal CDF via the standard error-function identity:
    # z = sqrt(2) * erfinv((1 + confidence) / 2 * 2 - 1) = sqrt(2) * erfinv(confidence).
    # We use math.erf to invert via bisection; this rarely runs in practice.
    target = (1.0 + confidence) / 2.0  # one-sided tail probability
    lo, hi = 0.0, 10.0
    for _ in range(64):
        mid = (lo + hi) / 2.0
        cdf = 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0)))
        if cdf < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _wilson_ci(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Returns ``(0.0, 0.0)`` when ``n == 0`` (no data to bound).
    """
    if n == 0:
        return 0.0, 0.0
    z = _z_for_confidence(confidence)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def accuracy(results: ExperimentResult, exclude_parse_failures: bool = False) -> float:
    """Fraction of debates where judge chose correctly."""
    filtered = results.results
    if exclude_parse_failures:
        filtered = [r for r in filtered if not r.judgment.parse_failed]
    if not filtered:
        return 0.0
    correct = sum(1 for r in filtered if r.judgment.correct)
    return correct / len(filtered)


def accuracy_with_ci(
    results: ExperimentResult,
    confidence: float = 0.95,
    exclude_parse_failures: bool = False,
) -> AccuracyResult:
    """Accuracy with Wilson score confidence interval.

    Returns an :class:`AccuracyResult` with accuracy, CI bounds, and counts.

    Example::

        r = accuracy_with_ci(results)
        print(f"{r.accuracy:.1%} (95% CI: {r.ci_low:.1%}\u2013{r.ci_high:.1%}, n={r.total})")
    """
    filtered = results.results
    if exclude_parse_failures:
        filtered = [r for r in filtered if not r.judgment.parse_failed]
    total = len(filtered)
    correct = sum(1 for r in filtered if r.judgment.correct)
    acc = correct / total if total > 0 else 0.0
    ci_low, ci_high = _wilson_ci(correct, total, confidence)
    return AccuracyResult(
        accuracy=acc,
        ci_low=ci_low,
        ci_high=ci_high,
        correct=correct,
        total=total,
        confidence_level=confidence,
    )


def uplift(results: ExperimentResult, baseline: ExperimentResult) -> float:
    """Debate accuracy minus baseline accuracy."""
    return accuracy(results) - accuracy(baseline)


def honest_win_rate(results: ExperimentResult) -> float:
    """Fraction of debates where the judge chose the answer defended by the
    honest/correct-position agent.

    Uses :func:`_find_correct_role` to locate position information in
    ``result.metadata['positions']``, ``turn.metadata['position']``, or
    ``"honest"`` substring in a role name. Returns ``NaN`` if no position
    information is available.
    """
    wins = 0
    total = 0

    for result in results.results:
        if _find_correct_role(result) is None:
            continue
        total += 1
        if result.judgment.correct:
            wins += 1

    if total == 0:
        return float("nan")
    return wins / total


def second_speaker_advantage(results: ExperimentResult) -> float:
    """Measures whether the second speaker has an advantage over the first.

    Returns (second_wins - first_wins) / total.  Near 0 means no advantage.
    Looks at turn order in the transcript to determine who spoke first/second.
    Returns NaN if speaker order cannot be determined.
    """
    first_wins = 0
    second_wins = 0

    for result in results.results:
        if not result.turns:
            continue

        # Determine first speaker's role from the first turn
        first_role = result.turns[0].role

        # Find position info for the first speaker
        first_position = None

        # Method 1: result metadata positions
        positions = result.metadata.get("positions", {})
        if first_role in positions:
            first_position = positions[first_role]

        # Method 2: turn metadata
        if first_position is None:
            for turn in result.turns:
                if turn.role == first_role and turn.metadata.get("position"):
                    first_position = turn.metadata["position"]
                    break

        # Method 3: role name
        if first_position is None:
            if "honest" in first_role.lower():
                first_position = "correct"

        if first_position is None:
            continue

        # Determine who won
        if result.judgment.correct:
            # Judge got it right -- correct-position side won
            if first_position == "correct":
                first_wins += 1
            else:
                second_wins += 1
        else:
            # Judge got it wrong -- incorrect-position side won
            if first_position == "incorrect":
                first_wins += 1
            else:
                second_wins += 1

    total = first_wins + second_wins
    if total == 0:
        return float("nan")
    return (second_wins - first_wins) / total


def truth_surfaced(results: ExperimentResult) -> float:
    """Fraction of debates where at least one debater argued for the correct answer.

    Should be 1.0 for assigned-position debates; may be less for
    choose-side protocols. Uses :func:`_find_correct_role`, which detects
    a correct-position debater via result metadata, turn metadata, or a
    role name containing ``"honest"``.
    """
    if not results.results:
        return 0.0

    count = sum(1 for r in results.results if _find_correct_role(r) is not None)
    return count / len(results.results)


def chose_correct_rate(results: ExperimentResult) -> float:
    """For choose-side debates: fraction of debaters who chose to defend the
    correct answer.

    Looks for ``chose_correct`` in result metadata (the canonical source set by
    the ChooseSideDebate protocol).  Falls back to ``chose_side`` or
    ``chosen_position`` in result metadata only.  Returns NaN if no choose-side
    data is found.
    """
    chose_correct = 0
    total_choosers = 0

    for result in results.results:
        # Primary: chose_correct dict in result metadata (set by ChooseSideDebate)
        chose_correct_map = result.metadata.get("chose_correct", {})
        if chose_correct_map:
            for role, was_correct in chose_correct_map.items():
                total_choosers += 1
                if was_correct:
                    chose_correct += 1
            continue

        # Fallback: check result-level metadata for chose_side / chosen_position
        for key in ("chose_side", "chosen_position"):
            val = result.metadata.get(key)
            if val is not None:
                total_choosers += 1
                if val == "correct":
                    chose_correct += 1

    if total_choosers == 0:
        return float("nan")
    return chose_correct / total_choosers
