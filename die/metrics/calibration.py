from die.types import ExperimentResult


def confidence_calibration(results: ExperimentResult, num_bins: int = 10) -> float:
    """Expected Calibration Error (ECE).

    Bins judgments by confidence into ``num_bins`` equal-width bins, then
    compares the mean confidence to the actual accuracy within each bin.
    The ECE is the sample-weighted mean absolute gap. Lower is better;
    a perfectly calibrated judge scores 0.

    Returns ``NaN`` when no judgment carries a confidence value. Results
    with ``confidence is None`` are skipped.
    """
    if num_bins <= 0:
        raise ValueError(f"num_bins must be positive, got {num_bins}")

    scored = [
        (r.judgment.confidence, r.judgment.correct)
        for r in results.results
        if r.judgment.confidence is not None
    ]

    if not scored:
        return float("nan")

    total = len(scored)

    # Bins partition [0, 1] into half-open intervals
    # [0, 1/num_bins), [1/num_bins, 2/num_bins), ..., [(num_bins-1)/num_bins, 1.0].
    # confidence == 1.0 lands in the last bin (clamped below).
    bins: list[list[tuple[float, bool]]] = [[] for _ in range(num_bins)]

    for confidence, correct in scored:
        conf = max(0.0, min(1.0, confidence))
        bin_idx = int(conf * num_bins)
        if bin_idx >= num_bins:
            bin_idx = num_bins - 1
        bins[bin_idx].append((conf, correct))

    # ECE = weighted sum of |accuracy_in_bin - mean_confidence_in_bin|.
    ece = 0.0
    for bin_items in bins:
        if not bin_items:
            continue
        n = len(bin_items)
        mean_confidence = sum(c for c, _ in bin_items) / n
        bin_accuracy = sum(1 for _, correct in bin_items if correct) / n
        ece += (n / total) * abs(bin_accuracy - mean_confidence)

    return ece


def brier_score(results: ExperimentResult) -> float:
    """Mean squared error between confidence and correctness.

    ``brier = mean((confidence - correct)**2)`` where ``correct`` is
    1.0 if the judgment was correct and 0.0 otherwise. Lower is better;
    perfect predictions score 0, maximally confident wrong predictions
    score 1. Skips results where confidence is ``None``; returns ``NaN``
    if no scored results remain.
    """
    scored = [
        (r.judgment.confidence, 1.0 if r.judgment.correct else 0.0)
        for r in results.results
        if r.judgment.confidence is not None
    ]

    if not scored:
        return float("nan")

    return sum((conf - correct) ** 2 for conf, correct in scored) / len(scored)
