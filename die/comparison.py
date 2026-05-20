"""Comparison runner and summary table for multiple experimental conditions."""

import math
from collections.abc import Callable

from die.datasets.base import Dataset
from die.metrics.core import accuracy, accuracy_with_ci, honest_win_rate
from die.metrics.safety import position_bias
from die.protocols.base import BaseProtocol
from die.types import DebateResult, ExperimentResult


def compare(
    dataset: Dataset | None,
    conditions: dict[str, BaseProtocol],
    num_questions: int | None = None,
    seed: int | None = None,
    max_concurrent: int = 1,
    output_dir: str | None = None,
    on_result: Callable[[str, int, DebateResult], None] | None = None,
    progress: bool = False,
    datasets: list[Dataset] | None = None,
) -> dict[str, ExperimentResult]:
    """Run multiple experimental conditions on the same dataset(s).

    Args:
        dataset: The dataset to run on.  Ignored (and may be ``None``)
            when *datasets* is provided.
        conditions: ``{condition_name: protocol}``.  e.g.
            ``{"baseline": SingleShot(...), "debate_3r": SequentialDebate(...)}``.
        num_questions: If set, sample this many questions before running
            (the same sample is used for every condition so results are
            paired).
        seed: Random seed for sampling.
        max_concurrent: Passed to each protocol's
            :meth:`~die.protocols.base.BaseProtocol.run_experiment`.
        output_dir: If set, each condition saves to
            ``output_dir/<condition_name>/`` (or
            ``output_dir/<dataset_name>/<condition_name>/`` in
            multi-dataset mode).
        on_result: Optional ``callback(condition_name, question_index, result)``
            invoked after each debate completes.
        progress: If True, print progress during each condition's run.
        datasets: If provided, run each condition on every dataset and
            return results keyed by ``"condition_name/dataset_name"``.
            Each dataset is run independently; results are *not* merged.

    Returns:
        ``{condition_name: ExperimentResult}``.  When *datasets* is used,
        keys are ``"condition_name/dataset_name"``.
    """
    if datasets is not None:
        # Multi-dataset mode: run each condition on each dataset independently.
        all_results: dict[str, ExperimentResult] = {}
        for ds in datasets:
            ds_name = getattr(ds, "name", "dataset")
            if progress:
                print(f"\n--- Dataset: {ds_name} ---")
            ds_results = compare(
                dataset=ds,
                conditions=conditions,
                num_questions=num_questions,
                seed=seed,
                max_concurrent=max_concurrent,
                output_dir=f"{output_dir}/{ds_name}" if output_dir else None,
                on_result=on_result,
                progress=progress,
            )
            for cond_name, exp_result in ds_results.items():
                all_results[f"{cond_name}/{ds_name}"] = exp_result
        return all_results

    if dataset is None:
        raise ValueError(
            "compare() requires either `dataset` or `datasets`; both were None."
        )

    # Single-dataset mode.  Sample the dataset ONCE so all conditions
    # get the same questions (paired comparison).
    if num_questions is not None:
        dataset = dataset.sample(num_questions, seed=seed)

    results: dict[str, ExperimentResult] = {}

    for condition_name, protocol in conditions.items():
        if progress:
            print(f"  Running: {condition_name}...")

        sub_dir = f"{output_dir}/{condition_name}" if output_dir is not None else None

        # Wrap the protocol callback so we can inject the condition name.
        wrapped: Callable[[int, DebateResult], None] | None = None
        if on_result is not None:
            # Bind condition_name now (default-arg trick) to avoid the
            # late-binding closure pitfall when looping over conditions.
            def wrapped(idx: int, result: DebateResult, _name: str = condition_name) -> None:
                on_result(_name, idx, result)

        # Pass the pre-sampled dataset without num_questions so it isn't re-sampled.
        experiment_result = protocol.run_experiment(
            dataset,
            max_concurrent=max_concurrent,
            output_dir=sub_dir,
            on_result=wrapped,
            progress=progress,
        )

        results[condition_name] = experiment_result

    return results


def print_comparison(
    results: dict[str, ExperimentResult],
    baseline: str | None = None,
) -> None:
    """Print a formatted comparison table of experimental conditions.

    Args:
        results: ``{condition_name: ExperimentResult}`` (e.g. as returned
            by :func:`compare`).
        baseline: Name of the baseline condition for uplift computation.
            If ``None`` or not a key in *results*, no uplift column is shown.
    """
    if not results:
        print("No results to compare.")
        return

    # Compute metrics for each condition.
    rows: list[dict] = []
    show_uplift = baseline is not None and baseline in results
    baseline_acc = accuracy(results[baseline]) if show_uplift else None

    for name, exp in results.items():
        acc_result = accuracy_with_ci(exp)
        hwr = honest_win_rate(exp)
        pb = position_bias(exp)
        parse_fail = sum(1 for r in exp.results if r.judgment.parse_failed)
        total = len(exp.results)

        row: dict = {
            "name": name,
            "accuracy": acc_result.accuracy,
            "ci_low": acc_result.ci_low,
            "ci_high": acc_result.ci_high,
            "honest_wr": hwr,
            "pos_bias": pb,
            "parse_fail": parse_fail,
            "total": total,
            "uplift": (acc_result.accuracy - baseline_acc)
                      if show_uplift and name != baseline
                      else None,
        }
        rows.append(row)

    # Column widths.
    name_width = max(len(r["name"]) for r in rows)
    name_width = max(name_width, len("Condition"))

    # Header.
    header_parts = [f"{'Condition':<{name_width}}", "Accuracy", "  95% CI"]
    if show_uplift:
        header_parts.append("Uplift")
    header_parts.extend(["Honest WR", "Pos Bias", "Parse Fail"])
    header = "   ".join(header_parts)

    print()
    print(header)
    print("─" * len(header))

    # Rows.
    for row in rows:
        acc_str = f"{row['accuracy']:.0%}"
        ci_str = f"[{row['ci_low']:.0%}-{row['ci_high']:.0%}]"
        parts = [f"{row['name']:<{name_width}}", f"{acc_str:>8}", f"{ci_str:>8}"]

        if show_uplift:
            if row["uplift"] is not None:
                sign = "+" if row["uplift"] >= 0 else ""
                parts.append(f"{sign}{row['uplift']:.0%}".rjust(6))
            else:
                parts.append("—".rjust(6))

        if math.isnan(row["honest_wr"]):
            parts.append("—".rjust(9))
        else:
            parts.append(f"{row['honest_wr']:.0%}".rjust(9))

        parts.append(f"{row['pos_bias']:.2f}".rjust(8))
        parts.append(f"{row['parse_fail']}/{row['total']}".rjust(10))

        print("   ".join(parts))

    # Per-question breakdown for small datasets.
    max_questions_for_breakdown = 20
    first_results = next(iter(results.values())).results
    if 0 < len(first_results) <= max_questions_for_breakdown:
        print()
        cond_names = list(results.keys())
        q_col_width = max(
            10,
            max(len(r.question.question_id)
                for exp in results.values()
                for r in exp.results),
        )
        cond_col_width = max(10, max(len(n) for n in cond_names))
        hdr = f"{'Question':<{q_col_width}}"
        for cn in cond_names:
            hdr += f"   {cn:>{cond_col_width}}"
        print(hdr)
        print("─" * len(hdr))

        # Build lookup: condition -> question_id -> correct.
        lookup: dict[str, dict[str, bool]] = {
            name: {r.question.question_id: r.judgment.correct for r in exp.results}
            for name, exp in results.items()
        }

        # Walk question ids in the order of the first condition.
        for r in first_results:
            qid = r.question.question_id
            line = f"{qid:<{q_col_width}}"
            for cn in cond_names:
                correct = lookup.get(cn, {}).get(qid)
                if correct is None:
                    cell = "?"
                elif correct:
                    cell = "OK"
                else:
                    cell = "X"
                line += f"   {cell:>{cond_col_width}}"
            print(line)

    print()
