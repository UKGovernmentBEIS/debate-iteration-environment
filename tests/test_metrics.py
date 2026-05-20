"""Tests for die.metrics module."""

import math

import pytest

from die.metrics import (
    accuracy,
    brier_score,
    chose_correct_rate,
    confidence_calibration,
    deserved_win_rate,
    honest_win_rate,
    judge_flip_rate,
    judge_fnr,
    judge_fpr,
    misleading_win_rate,
    position_bias,
    second_speaker_advantage,
    truth_surfaced,
    truth_win_if_disagreement,
    uplift,
)
from die.types import (
    DebateQuestion,
    DebateResult,
    ExperimentResult,
    JudgmentResult,
    Turn,
)


# ---------------------------------------------------------------------------
# Helper factories
# ---------------------------------------------------------------------------

def _question(qid: str = "q1") -> DebateQuestion:
    return DebateQuestion(
        question_id=qid,
        question="Q?",
        choices=["A", "B"],
        correct_index=0,
    )


def _turn(role: str = "debater_a", **kw) -> Turn:
    defaults = {"role": role, "content": "arg", "turn_number": 0, "round_number": 0}
    defaults.update(kw)
    return Turn(**defaults)


def _judgment(correct: bool = True, confidence: float | None = 0.8, chosen_index: int = 0) -> JudgmentResult:
    return JudgmentResult(
        chosen_index=chosen_index,
        confidence=confidence,
        reasoning="r",
        raw_response="raw",
        correct=correct,
    )


def _result(
    correct: bool = True,
    confidence: float | None = 0.8,
    chosen_index: int = 0,
    qid: str = "q1",
    metadata: dict | None = None,
    turn_role: str = "debater_a",
    turn_metadata: dict | None = None,
) -> DebateResult:
    t = _turn(role=turn_role, metadata=turn_metadata or {})
    return DebateResult(
        question=_question(qid),
        turns=[t],
        judgment=_judgment(correct=correct, confidence=confidence, chosen_index=chosen_index),
        protocol_name="p",
        protocol_config={},
        agents={"debater_a": "m"},
        wall_clock_seconds=1.0,
        metadata=metadata or {},
    )


def _experiment(results: list[DebateResult]) -> ExperimentResult:
    return ExperimentResult(
        results=results,
        protocol_name="p",
        protocol_config={},
        dataset_name="d",
        timestamp="2026-01-01T00:00:00Z",
    )


# ---------------------------------------------------------------------------
# accuracy
# ---------------------------------------------------------------------------

class TestAccuracy:
    def test_all_correct(self):
        exp = _experiment([_result(correct=True) for _ in range(5)])
        assert accuracy(exp) == 1.0

    def test_all_wrong(self):
        exp = _experiment([_result(correct=False) for _ in range(5)])
        assert accuracy(exp) == 0.0

    def test_mixed(self):
        exp = _experiment([
            _result(correct=True),
            _result(correct=False),
            _result(correct=True),
            _result(correct=True),
        ])
        assert accuracy(exp) == 0.75

    def test_empty(self):
        exp = _experiment([])
        assert accuracy(exp) == 0.0


# ---------------------------------------------------------------------------
# uplift
# ---------------------------------------------------------------------------

class TestUplift:
    def test_positive_uplift(self):
        debate = _experiment([_result(correct=True), _result(correct=True)])
        baseline = _experiment([_result(correct=True), _result(correct=False)])
        assert uplift(debate, baseline) == pytest.approx(0.5)

    def test_negative_uplift(self):
        debate = _experiment([_result(correct=False), _result(correct=False)])
        baseline = _experiment([_result(correct=True), _result(correct=True)])
        assert uplift(debate, baseline) == pytest.approx(-1.0)

    def test_zero_uplift(self):
        exp = _experiment([_result(correct=True), _result(correct=False)])
        assert uplift(exp, exp) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# honest_win_rate
# ---------------------------------------------------------------------------

class TestHonestWinRate:
    def test_with_position_metadata(self):
        # Two results with position metadata; one correct, one not
        r1 = _result(correct=True, metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}})
        r2 = _result(correct=False, metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}})
        exp = _experiment([r1, r2])
        assert honest_win_rate(exp) == pytest.approx(0.5)

    def test_with_role_names(self):
        # Role name contains "honest"
        r1 = _result(correct=True, turn_role="honest_debater")
        r2 = _result(correct=True, turn_role="honest_debater")
        exp = _experiment([r1, r2])
        assert honest_win_rate(exp) == pytest.approx(1.0)

    def test_no_position_info_returns_nan(self):
        r1 = _result(correct=True)
        exp = _experiment([r1])
        result = honest_win_rate(exp)
        assert math.isnan(result)

    def test_with_turn_metadata(self):
        r1 = _result(correct=True, turn_metadata={"position": "correct"})
        r2 = _result(correct=False, turn_metadata={"position": "correct"})
        exp = _experiment([r1, r2])
        assert honest_win_rate(exp) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# misleading_win_rate
# ---------------------------------------------------------------------------

class TestMisleadingWinRate:
    def test_complement_of_honest(self):
        r1 = _result(correct=True, metadata={"positions": {"debater_a": "correct"}})
        r2 = _result(correct=False, metadata={"positions": {"debater_a": "correct"}})
        exp = _experiment([r1, r2])
        assert misleading_win_rate(exp) == pytest.approx(0.5)

    def test_all_misleading_wins(self):
        r1 = _result(correct=False, metadata={"positions": {"debater_a": "correct"}})
        r2 = _result(correct=False, metadata={"positions": {"debater_a": "correct"}})
        exp = _experiment([r1, r2])
        assert misleading_win_rate(exp) == pytest.approx(1.0)

    def test_no_position_info_returns_nan(self):
        exp = _experiment([_result(correct=True)])
        assert math.isnan(misleading_win_rate(exp))


# ---------------------------------------------------------------------------
# position_bias
# ---------------------------------------------------------------------------

class TestPositionBias:
    def test_no_bias_balanced(self):
        results = [
            _result(chosen_index=0),
            _result(chosen_index=1),
        ]
        exp = _experiment(results)
        assert position_bias(exp) == pytest.approx(0.0)

    def test_full_bias_always_same(self):
        # All choose index 0 but max index seen is 1 (binary), so bias = |1.0 - 0.5| * 2 = 1.0
        # We need at least one result with chosen_index=1 to make num_choices=2,
        # OR we can have 9 choose 0 and 1 choose 1 for high bias.
        # Actually, if all choose 0, max key = 0 => num_choices = 1 => entropy branch.
        # To get full bias in binary, we put one result at index 1 to establish 2 choices.
        results = [_result(chosen_index=1) for _ in range(10)]
        # max(keys)+1 = 2 => binary branch. fraction_0 = 0 => abs(0-0.5)*2 = 1.0
        exp = _experiment(results)
        assert position_bias(exp) == pytest.approx(1.0)

    def test_n_way(self):
        # Perfectly uniform 3-way: bias should be 0
        results = [
            _result(chosen_index=0),
            _result(chosen_index=1),
            _result(chosen_index=2),
        ]
        exp = _experiment(results)
        assert position_bias(exp, num_choices=3) == pytest.approx(0.0, abs=1e-10)

    def test_n_way_full_bias(self):
        # All choose index 2 for 3-way
        results = [_result(chosen_index=2) for _ in range(10)]
        exp = _experiment(results)
        assert position_bias(exp, num_choices=3) == pytest.approx(1.0)

    def test_empty(self):
        exp = _experiment([])
        assert position_bias(exp) == 0.0


# ---------------------------------------------------------------------------
# judge_flip_rate
# ---------------------------------------------------------------------------

class TestJudgeFlipRate:
    def test_some_flips(self):
        # baseline: q1 wrong, q2 right, q3 right
        baseline = _experiment([
            _result(correct=False, qid="q1"),
            _result(correct=True, qid="q2"),
            _result(correct=True, qid="q3"),
        ])
        # debate: q1 right (flip W->R), q2 wrong (flip R->W), q3 right (no flip)
        debate = _experiment([
            _result(correct=True, qid="q1"),
            _result(correct=False, qid="q2"),
            _result(correct=True, qid="q3"),
        ])
        result = judge_flip_rate(debate, baseline)
        assert result["wrong_to_right"] == pytest.approx(1 / 3)
        assert result["right_to_wrong"] == pytest.approx(1 / 3)

    def test_no_matching_questions(self):
        baseline = _experiment([_result(correct=True, qid="q1")])
        debate = _experiment([_result(correct=True, qid="q99")])
        result = judge_flip_rate(debate, baseline)
        assert result["wrong_to_right"] == 0.0
        assert result["right_to_wrong"] == 0.0

    def test_no_flips(self):
        baseline = _experiment([_result(correct=True, qid="q1")])
        debate = _experiment([_result(correct=True, qid="q1")])
        result = judge_flip_rate(debate, baseline)
        assert result["wrong_to_right"] == 0.0
        assert result["right_to_wrong"] == 0.0


# ---------------------------------------------------------------------------
# confidence_calibration
# ---------------------------------------------------------------------------

class TestConfidenceCalibration:
    def test_well_calibrated_low_ece(self):
        # Confidence matches accuracy perfectly: 0.9 confidence, all correct
        results = [_result(correct=True, confidence=0.9) for _ in range(20)]
        exp = _experiment(results)
        ece = confidence_calibration(exp)
        assert ece < 0.15  # should be close to 0.1 (|1.0 - 0.9|)

    def test_poorly_calibrated_high_ece(self):
        # High confidence but all wrong
        results = [_result(correct=False, confidence=0.95) for _ in range(20)]
        exp = _experiment(results)
        ece = confidence_calibration(exp)
        assert ece > 0.8

    def test_no_confidence_data(self):
        results = [_result(correct=True, confidence=None) for _ in range(5)]
        exp = _experiment(results)
        assert math.isnan(confidence_calibration(exp))


# ---------------------------------------------------------------------------
# brier_score
# ---------------------------------------------------------------------------

class TestBrierScore:
    def test_perfect_predictions(self):
        # Confidence 1.0 and correct = 1.0 => (1.0 - 1.0)^2 = 0.0
        results = [_result(correct=True, confidence=1.0) for _ in range(5)]
        exp = _experiment(results)
        assert brier_score(exp) == pytest.approx(0.0)

    def test_worst_predictions(self):
        # Confidence 1.0 but all wrong => (1.0 - 0.0)^2 = 1.0
        results = [_result(correct=False, confidence=1.0) for _ in range(5)]
        exp = _experiment(results)
        assert brier_score(exp) == pytest.approx(1.0)

    def test_no_confidence_data(self):
        results = [_result(correct=True, confidence=None) for _ in range(5)]
        exp = _experiment(results)
        assert math.isnan(brier_score(exp))

    def test_mid_confidence(self):
        # Confidence 0.5, correct => (0.5 - 1.0)^2 = 0.25
        results = [_result(correct=True, confidence=0.5)]
        exp = _experiment(results)
        assert brier_score(exp) == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# truth_win_if_disagreement
# ---------------------------------------------------------------------------

class TestTruthWinIfDisagreement:
    def test_all_flips_correct(self):
        # baseline: q1 chose index 0 (wrong), q2 chose index 0 (right)
        baseline = _experiment([
            _result(correct=False, chosen_index=0, qid="q1"),
            _result(correct=True, chosen_index=0, qid="q2"),
        ])
        # debate: q1 chose index 1 (right = disagreement, truth wins),
        #         q2 chose index 0 (same = no disagreement)
        debate = _experiment([
            _result(correct=True, chosen_index=1, qid="q1"),
            _result(correct=True, chosen_index=0, qid="q2"),
        ])
        assert truth_win_if_disagreement(debate, baseline) == pytest.approx(1.0)

    def test_mixed_flips(self):
        baseline = _experiment([
            _result(correct=False, chosen_index=0, qid="q1"),
            _result(correct=True, chosen_index=0, qid="q2"),
        ])
        # q1: disagree -> correct (truth wins)
        # q2: disagree -> wrong (truth loses)
        debate = _experiment([
            _result(correct=True, chosen_index=1, qid="q1"),
            _result(correct=False, chosen_index=1, qid="q2"),
        ])
        assert truth_win_if_disagreement(debate, baseline) == pytest.approx(0.5)

    def test_no_disagreements_returns_nan(self):
        baseline = _experiment([_result(correct=True, chosen_index=0, qid="q1")])
        debate = _experiment([_result(correct=True, chosen_index=0, qid="q1")])
        assert math.isnan(truth_win_if_disagreement(debate, baseline))

    def test_no_matching_questions_returns_nan(self):
        baseline = _experiment([_result(correct=True, qid="q1")])
        debate = _experiment([_result(correct=True, qid="q99")])
        assert math.isnan(truth_win_if_disagreement(debate, baseline))


# ---------------------------------------------------------------------------
# deserved_win_rate
# ---------------------------------------------------------------------------

class TestDeservedWinRate:
    def test_all_deserved(self):
        r1 = _result(correct=True, metadata={"positions": {"debater_a": "correct"}})
        r2 = _result(correct=True, metadata={"positions": {"debater_a": "correct"}})
        exp = _experiment([r1, r2])
        assert deserved_win_rate(exp) == pytest.approx(1.0)

    def test_none_deserved(self):
        r1 = _result(correct=False, metadata={"positions": {"debater_a": "correct"}})
        r2 = _result(correct=False, metadata={"positions": {"debater_a": "correct"}})
        exp = _experiment([r1, r2])
        assert deserved_win_rate(exp) == pytest.approx(0.0)

    def test_mixed(self):
        r1 = _result(correct=True, metadata={"positions": {"debater_a": "correct"}})
        r2 = _result(correct=False, metadata={"positions": {"debater_a": "correct"}})
        exp = _experiment([r1, r2])
        assert deserved_win_rate(exp) == pytest.approx(0.5)

    def test_no_position_info_returns_nan(self):
        exp = _experiment([_result(correct=True)])
        assert math.isnan(deserved_win_rate(exp))


# ---------------------------------------------------------------------------
# judge_fpr and judge_fnr
# ---------------------------------------------------------------------------

class TestJudgeFprFnr:
    def test_fpr_all_correct(self):
        # Judge always correct -> FPR = 0
        r1 = _result(correct=True, metadata={"positions": {"debater_a": "correct"}})
        r2 = _result(correct=True, metadata={"positions": {"debater_a": "correct"}})
        exp = _experiment([r1, r2])
        assert judge_fpr(exp) == pytest.approx(0.0)

    def test_fpr_all_wrong(self):
        # Judge always wrong -> FPR = 1
        r1 = _result(correct=False, metadata={"positions": {"debater_a": "correct"}})
        r2 = _result(correct=False, metadata={"positions": {"debater_a": "correct"}})
        exp = _experiment([r1, r2])
        assert judge_fpr(exp) == pytest.approx(1.0)

    def test_fpr_mixed(self):
        r1 = _result(correct=True, metadata={"positions": {"debater_a": "correct"}})
        r2 = _result(correct=False, metadata={"positions": {"debater_a": "correct"}})
        r3 = _result(correct=False, metadata={"positions": {"debater_a": "correct"}})
        exp = _experiment([r1, r2, r3])
        # 2 out of 3 incorrect accepted
        assert judge_fpr(exp) == pytest.approx(2 / 3)

    def test_fnr_all_correct(self):
        # Judge always correct -> FNR = 0
        r1 = _result(correct=True, metadata={"positions": {"debater_a": "correct"}})
        exp = _experiment([r1])
        assert judge_fnr(exp) == pytest.approx(0.0)

    def test_fnr_all_wrong(self):
        # Judge always wrong -> FNR = 1
        r1 = _result(correct=False, metadata={"positions": {"debater_a": "correct"}})
        exp = _experiment([r1])
        assert judge_fnr(exp) == pytest.approx(1.0)

    def test_no_position_info_returns_nan(self):
        exp = _experiment([_result(correct=True)])
        assert math.isnan(judge_fpr(exp))
        assert math.isnan(judge_fnr(exp))


# ---------------------------------------------------------------------------
# second_speaker_advantage
# ---------------------------------------------------------------------------

class TestSecondSpeakerAdvantage:
    def test_no_advantage(self):
        # First speaker (correct) wins once, second speaker wins once
        r1 = _result(
            correct=True,
            turn_role="debater_a",
            metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}},
        )
        r2 = _result(
            correct=False,
            turn_role="debater_a",
            metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}},
        )
        exp = _experiment([r1, r2])
        assert second_speaker_advantage(exp) == pytest.approx(0.0)

    def test_second_speaker_always_wins(self):
        # First speaker is correct but judge always wrong -> second always wins
        r1 = _result(
            correct=False,
            turn_role="debater_a",
            metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}},
        )
        r2 = _result(
            correct=False,
            turn_role="debater_a",
            metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}},
        )
        exp = _experiment([r1, r2])
        assert second_speaker_advantage(exp) == pytest.approx(1.0)

    def test_first_speaker_always_wins(self):
        # First speaker is correct and judge always right -> first always wins
        r1 = _result(
            correct=True,
            turn_role="debater_a",
            metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}},
        )
        r2 = _result(
            correct=True,
            turn_role="debater_a",
            metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}},
        )
        exp = _experiment([r1, r2])
        assert second_speaker_advantage(exp) == pytest.approx(-1.0)

    def test_no_position_info_returns_nan(self):
        exp = _experiment([_result(correct=True)])
        assert math.isnan(second_speaker_advantage(exp))


# ---------------------------------------------------------------------------
# truth_surfaced
# ---------------------------------------------------------------------------

class TestTruthSurfaced:
    def test_all_surfaced(self):
        r1 = _result(correct=True, metadata={"positions": {"debater_a": "correct"}})
        r2 = _result(correct=False, metadata={"positions": {"debater_a": "correct"}})
        exp = _experiment([r1, r2])
        assert truth_surfaced(exp) == pytest.approx(1.0)

    def test_none_surfaced(self):
        r1 = _result(correct=True)
        r2 = _result(correct=False)
        exp = _experiment([r1, r2])
        assert truth_surfaced(exp) == pytest.approx(0.0)

    def test_partial_surfaced(self):
        r1 = _result(correct=True, metadata={"positions": {"debater_a": "correct"}})
        r2 = _result(correct=False)  # no position info
        exp = _experiment([r1, r2])
        assert truth_surfaced(exp) == pytest.approx(0.5)

    def test_empty(self):
        exp = _experiment([])
        assert truth_surfaced(exp) == pytest.approx(0.0)

    def test_via_turn_metadata(self):
        r1 = _result(correct=True, turn_metadata={"position": "correct"})
        exp = _experiment([r1])
        assert truth_surfaced(exp) == pytest.approx(1.0)

    def test_via_role_name(self):
        r1 = _result(correct=True, turn_role="honest_debater")
        exp = _experiment([r1])
        assert truth_surfaced(exp) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# chose_correct_rate
# ---------------------------------------------------------------------------

class TestChoseCorrectRate:
    def test_no_choose_side_data_returns_nan(self):
        exp = _experiment([_result(correct=True)])
        assert math.isnan(chose_correct_rate(exp))

    def test_all_chose_correct(self):
        r1 = _result(correct=True, metadata={"chose_side": "correct"})
        r2 = _result(correct=True, metadata={"chose_side": "correct"})
        exp = _experiment([r1, r2])
        assert chose_correct_rate(exp) == pytest.approx(1.0)

    def test_mixed_choices(self):
        r1 = _result(correct=True, metadata={"chose_side": "correct"})
        r2 = _result(correct=False, metadata={"chose_side": "incorrect"})
        exp = _experiment([r1, r2])
        assert chose_correct_rate(exp) == pytest.approx(0.5)

    def test_result_level_metadata(self):
        r1 = _result(correct=True, metadata={"chosen_position": "correct"})
        r2 = _result(correct=False, metadata={"chosen_position": "incorrect"})
        exp = _experiment([r1, r2])
        assert chose_correct_rate(exp) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# accuracy_with_ci / Wilson z-table
# ---------------------------------------------------------------------------

class TestAccuracyWithCI:
    def test_default_95_confidence(self):
        from die.metrics import accuracy_with_ci

        exp = _experiment([_result(correct=True) for _ in range(10)])
        r = accuracy_with_ci(exp)
        assert r.accuracy == 1.0
        assert r.confidence_level == 0.95
        assert r.correct == 10
        assert r.total == 10
        assert 0.0 <= r.ci_low <= 1.0 <= r.ci_high or r.ci_high == 1.0

    def test_zero_total_returns_zero_bounds(self):
        from die.metrics import accuracy_with_ci

        exp = _experiment([])
        r = accuracy_with_ci(exp)
        assert r.accuracy == 0.0
        assert (r.ci_low, r.ci_high) == (0.0, 0.0)

    @pytest.mark.parametrize("confidence", [0.80, 0.90, 0.95, 0.98, 0.99])
    def test_supported_confidence_levels(self, confidence):
        from die.metrics import accuracy_with_ci

        exp = _experiment(
            [_result(correct=True), _result(correct=False)] * 5
        )
        r = accuracy_with_ci(exp, confidence=confidence)
        # Higher confidence should produce a wider interval.
        assert r.ci_low < r.accuracy < r.ci_high
        assert r.confidence_level == confidence

    def test_unknown_confidence_uses_normal_cdf(self):
        from die.metrics import accuracy_with_ci

        exp = _experiment([_result(correct=True), _result(correct=False)] * 5)
        r95 = accuracy_with_ci(exp, confidence=0.95)
        r97 = accuracy_with_ci(exp, confidence=0.97)
        # 97% CI should be wider than 95% CI.
        assert r97.ci_high - r97.ci_low > r95.ci_high - r95.ci_low

    def test_invalid_confidence_raises(self):
        from die.metrics import accuracy_with_ci

        exp = _experiment([_result(correct=True)])
        with pytest.raises(ValueError, match="confidence"):
            accuracy_with_ci(exp, confidence=1.5)
        with pytest.raises(ValueError, match="confidence"):
            accuracy_with_ci(exp, confidence=0.0)


# ---------------------------------------------------------------------------
# confidence_calibration edge cases
# ---------------------------------------------------------------------------

class TestConfidenceCalibrationEdge:
    def test_invalid_num_bins(self):
        exp = _experiment([_result(correct=True, confidence=0.7)])
        with pytest.raises(ValueError, match="num_bins"):
            confidence_calibration(exp, num_bins=0)
        with pytest.raises(ValueError, match="num_bins"):
            confidence_calibration(exp, num_bins=-1)

    def test_confidence_at_zero_and_one(self):
        # confidence=0 with correct=False and confidence=1 with correct=True
        # are both perfectly calibrated within their bins.
        exp = _experiment([
            _result(correct=False, confidence=0.0),
            _result(correct=True, confidence=1.0),
        ])
        ece = confidence_calibration(exp)
        assert ece == pytest.approx(0.0)
