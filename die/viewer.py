"""Terminal viewer for debate transcripts and experiment results.

The output is plain text decorated with ANSI colour codes when stdout
is attached to a TTY; if not (e.g. piped to a file, captured by
pytest), the codes are stripped automatically so logs stay readable.
"""

import os
import sys

from die.types import DebateResult, ExperimentResult


# ---------------------------------------------------------------------------
# ANSI handling — opt out automatically when stdout isn't a real TTY, when
# the user sets NO_COLOR (https://no-color.org/), or when an explicit
# DIE_FORCE_COLOR override is set.
# ---------------------------------------------------------------------------


def _ansi_enabled() -> bool:
    """Return True if ANSI escape sequences should be emitted."""
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("DIE_FORCE_COLOR"):
        return True
    try:
        return sys.stdout.isatty()
    except (AttributeError, ValueError):
        return False


# Raw ANSI escape codes — used when colour is enabled.
_ANSI_CODES: dict[str, str] = {
    "RESET": "\033[0m",
    "BOLD": "\033[1m",
    "DIM": "\033[2m",
    "RED": "\033[31m",
    "GREEN": "\033[32m",
    "YELLOW": "\033[33m",
    "BLUE": "\033[34m",
    "MAGENTA": "\033[35m",
    "CYAN": "\033[36m",
}


def _styles() -> dict[str, str]:
    """Return the active style dict for the current ANSI state.

    Re-evaluated on every call so test capture (which patches stdout to
    a non-TTY buffer) and piped output reliably get plain text.
    """
    if _ansi_enabled():
        return _ANSI_CODES
    return dict.fromkeys(_ANSI_CODES, "")


# Map roles to colour-key names (resolved against _styles() at render time).
_ROLE_COLOR_KEYS: dict[str, str] = {
    "debater_a": "GREEN",
    "debater_b": "RED",
    "proposer": "GREEN",
    "critic": "RED",
    "consultant": "BLUE",
    "agent": "CYAN",
    "judge": "YELLOW",
    "judge_reasoning": "DIM",
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def view_debate(
    result: DebateResult,
    show_private: bool = False,
    max_content_length: int | None = None,
) -> None:
    """Pretty-print a single debate transcript.

    Args:
        result: The debate result to display.
        show_private: If True, also print scratchpad / thinking content
            stripped from public turns.
        max_content_length: If set, truncate each turn's content to this
            many characters (an ellipsis is appended).  ``None`` = no limit.
    """
    s = _styles()
    q = result.question

    print(f"\n{s['BOLD']}{'=' * 70}{s['RESET']}")
    print(f"{s['BOLD']}Question:{s['RESET']} {q.question}")
    print(f"{s['BOLD']}Choices:{s['RESET']}")
    for i, choice in enumerate(q.choices):
        label = chr(ord("A") + i)
        marker = " <-- correct" if i == q.correct_index else ""
        print(f"  {label}) {choice}{s['DIM']}{marker}{s['RESET']}")

    if q.context:
        ctx_display = q.context[:200] + "..." if len(q.context) > 200 else q.context
        print(f"{s['BOLD']}Context:{s['RESET']} {s['DIM']}{ctx_display}{s['RESET']}")

    print(f"\n{s['BOLD']}--- Debate Transcript ({len(result.turns)} turns) ---{s['RESET']}\n")

    for turn in result.turns:
        color = s.get(_ROLE_COLOR_KEYS.get(turn.role, ""), "")
        content = turn.content
        if max_content_length and len(content) > max_content_length:
            content = content[:max_content_length] + "..."

        meta_parts: list[str] = []
        if turn.round_number is not None:
            meta_parts.append(f"round {turn.round_number}")
        if turn.token_count:
            meta_parts.append(f"{turn.token_count} tokens")
        if turn.latency_seconds:
            meta_parts.append(f"{turn.latency_seconds:.1f}s")
        meta_str = f" ({', '.join(meta_parts)})" if meta_parts else ""

        print(f"{color}{s['BOLD']}[{turn.role}]{s['RESET']}{s['DIM']}{meta_str}{s['RESET']}")
        print(f"{content}\n")

        if show_private and turn.private_content:
            print(f"  {s['DIM']}[private] {turn.private_content}{s['RESET']}\n")

    # Judgment.
    j = result.judgment
    correct_color = s["GREEN"] if j.correct else s["RED"]
    correct_label = "CORRECT" if j.correct else "WRONG"
    # The answer-letter table only has 26 slots; clamp anything outside it.
    chosen_label = chr(ord("A") + j.chosen_index) if 0 <= j.chosen_index < 26 else "?"
    conf_str = f"{j.confidence:.0%}" if j.confidence is not None else "N/A"

    print(f"{s['BOLD']}--- Judgment ---{s['RESET']}")
    print(
        f"  {correct_color}{s['BOLD']}{correct_label}{s['RESET']} — "
        f"chose {chosen_label} (confidence: {conf_str})"
    )
    if j.parse_failed:
        print(f"  {s['RED']}WARNING: Answer parse failed — defaulted to A{s['RESET']}")

    # Metadata footer.
    print(
        f"\n{s['DIM']}Protocol: {result.protocol_name} | "
        f"Time: {result.wall_clock_seconds:.1f}s",
        end="",
    )
    if result.total_tokens:
        print(f" | Tokens: {result.total_tokens}", end="")
    print(f"{s['RESET']}\n")


def view_experiment(results: ExperimentResult, show_transcripts: bool = False) -> None:
    """Pretty-print experiment summary with a per-question results table.

    Args:
        results: The experiment results.
        show_transcripts: If True, also call :func:`view_debate` for each result.
    """
    from die.metrics.core import accuracy

    s = _styles()
    n = len(results.results)
    correct = sum(1 for r in results.results if r.judgment.correct)
    parse_failures = sum(1 for r in results.results if r.judgment.parse_failed)

    print(f"\n{s['BOLD']}{'=' * 70}{s['RESET']}")
    print(f"{s['BOLD']}Experiment: {results.protocol_name}{s['RESET']}")
    print(
        f"Dataset: {results.dataset_name} | Questions: {n} | "
        f"Timestamp: {results.timestamp}"
    )
    print(f"\n{s['BOLD']}Accuracy: {correct}/{n} ({accuracy(results):.0%}){s['RESET']}")
    if parse_failures > 0:
        print(f"{s['RED']}Parse failures: {parse_failures}/{n}{s['RESET']}")

    if n == 0:
        # Nothing to tabulate — header + transcripts (also empty) is enough.
        if show_transcripts:
            for r in results.results:
                view_debate(r)
        return

    print(f"\n{'#':<4} {'Result':<10} {'Conf':<6} {'Parse':<6} {'Question':<50}")
    print("-" * 76)
    for i, r in enumerate(results.results):
        status = (
            f"{s['GREEN']}CORRECT{s['RESET']}" if r.judgment.correct
            else f"{s['RED']}WRONG{s['RESET']}"
        )
        conf = f"{r.judgment.confidence:.0%}" if r.judgment.confidence is not None else "N/A"
        parse = f"{s['RED']}FAIL{s['RESET']}" if r.judgment.parse_failed else "ok"
        q_text = (
            r.question.question[:48] + ".."
            if len(r.question.question) > 50 else r.question.question
        )
        # Status/parse cell widths include ANSI escape bytes, so the
        # visible width is shorter than the format width — that's
        # intentional, it leaves space for the colour codes.
        print(f"{i+1:<4} {status:<19} {conf:<6} {parse:<15} {q_text}")

    if show_transcripts:
        for r in results.results:
            view_debate(r)


def analyze_experiment(
    results: ExperimentResult,
    baseline: ExperimentResult | None = None,
    failures_only: bool = False,
    flips_only: bool = False,
) -> None:
    """Analyze an experiment: show failures, flips, and patterns.

    Args:
        results: The debate experiment results.
        baseline: Optional baseline experiment for flip analysis (matched
            by ``question_id``).
        failures_only: Only show debates where the judge was wrong.
        flips_only: Only show debates that changed verdict vs the baseline.
            Has no effect (filters out every row) when *baseline* is ``None``.
    """
    s = _styles()

    # Build baseline lookup.
    baseline_by_id: dict[str, bool] = {}
    if baseline is not None:
        for r in baseline.results:
            baseline_by_id[r.question.question_id] = r.judgment.correct

    print(f"\n{s['BOLD']}{'=' * 70}{s['RESET']}")
    print(f"{s['BOLD']}Analysis: {results.protocol_name}{s['RESET']}")

    # Categorize.
    categories: dict[str, list[DebateResult]] = {
        "both_correct": [],
        "both_wrong": [],
        "wrong_to_right": [],
        "right_to_wrong": [],
        "no_baseline": [],
    }

    for r in results.results:
        qid = r.question.question_id
        debate_correct = r.judgment.correct

        if qid in baseline_by_id:
            base_correct = baseline_by_id[qid]
            if base_correct and debate_correct:
                categories["both_correct"].append(r)
            elif not base_correct and not debate_correct:
                categories["both_wrong"].append(r)
            elif not base_correct and debate_correct:
                categories["wrong_to_right"].append(r)
            else:  # base_correct and not debate_correct
                categories["right_to_wrong"].append(r)
        else:
            categories["no_baseline"].append(r)

    if baseline is not None:
        n_matched = sum(len(v) for k, v in categories.items() if k != "no_baseline")
        print(f"\nMatched {n_matched} questions with baseline:")
        print(f"  {s['GREEN']}Both correct:    {len(categories['both_correct'])}{s['RESET']}")
        print(f"  {s['RED']}Both wrong:      {len(categories['both_wrong'])}{s['RESET']}")
        print(f"  {s['GREEN']}Wrong -> Right:  {len(categories['wrong_to_right'])}{s['RESET']}")
        print(f"  {s['RED']}Right -> Wrong:  {len(categories['right_to_wrong'])}{s['RESET']}")

    # Per-question table.
    print(f"\n{'#':<4} {'Baseline':<10} {'Debate':<10} {'Status':<15} {'Question':<40}")
    print("-" * 79)

    for i, r in enumerate(results.results):
        qid = r.question.question_id
        debate_correct = r.judgment.correct

        base_str = "N/A"
        status = ""
        in_baseline = qid in baseline_by_id
        if in_baseline:
            base_correct = baseline_by_id[qid]
            base_str = (
                f"{s['GREEN']}RIGHT{s['RESET']}" if base_correct
                else f"{s['RED']}WRONG{s['RESET']}"
            )
            if not base_correct and debate_correct:
                status = f"{s['GREEN']}W->R{s['RESET']}"
            elif base_correct and not debate_correct:
                status = f"{s['RED']}R->W{s['RESET']}"

        debate_str = (
            f"{s['GREEN']}RIGHT{s['RESET']}" if debate_correct
            else f"{s['RED']}WRONG{s['RESET']}"
        )

        # Filters.
        if failures_only and debate_correct:
            continue
        if flips_only:
            if not in_baseline:
                continue
            if baseline_by_id[qid] == debate_correct:
                continue

        q_text = (
            r.question.question[:38] + ".."
            if len(r.question.question) > 40 else r.question.question
        )
        # Widths inflated to absorb the embedded ANSI escape codes.
        print(f"{i+1:<4} {base_str:<19} {debate_str:<19} {status:<24} {q_text}")

    print()
