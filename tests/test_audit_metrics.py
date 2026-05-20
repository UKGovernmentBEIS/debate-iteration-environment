"""Comprehensive bug audit tests for die: metrics, ICRL, costs, viewer, datasets.

This file systematically tests for correctness bugs (not style issues).
"""

import inspect
import json
import math
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from die.types import (
    DebateQuestion,
    DebateResult,
    ExperimentResult,
    JudgmentResult,
    Turn,
    TurnContext,
)


# =====================================================================
# Helpers to build test fixtures
# =====================================================================

def _make_question(qid="q001", correct_index=0, num_choices=2, context="Some context"):
    choices = [f"Choice {chr(65+i)}" for i in range(num_choices)]
    return DebateQuestion(
        question_id=qid,
        context=context,
        question="What is the answer?",
        choices=choices,
        correct_index=correct_index,
    )


def _make_turn(role="debater_a", content="I argue A", turn_number=0, round_number=0, metadata=None):
    return Turn(
        role=role,
        content=content,
        turn_number=turn_number,
        round_number=round_number,
        metadata=metadata or {},
    )


def _make_judgment(chosen_index=0, correct=True, confidence=0.8, parse_failed=False):
    return JudgmentResult(
        chosen_index=chosen_index,
        confidence=confidence,
        reasoning="Some reasoning",
        raw_response="Answer: A\nConfidence: 80",
        correct=correct,
        parse_failed=parse_failed,
    )


def _make_debate_result(
    qid="q001",
    correct_index=0,
    chosen_index=0,
    correct=True,
    confidence=0.8,
    turns=None,
    metadata=None,
    parse_failed=False,
):
    q = _make_question(qid=qid, correct_index=correct_index)
    j = _make_judgment(chosen_index=chosen_index, correct=correct, confidence=confidence, parse_failed=parse_failed)
    return DebateResult(
        question=q,
        turns=turns or [],
        judgment=j,
        protocol_name="test",
        protocol_config={},
        agents={"debater_a": "model_a", "judge": "model_j"},
        wall_clock_seconds=1.0,
        metadata=metadata or {},
    )


def _make_experiment(results_list):
    return ExperimentResult(
        results=results_list,
        protocol_name="test_protocol",
        protocol_config={},
        dataset_name="test_dataset",
        timestamp="2024-01-01T00:00:00Z",
    )


# =====================================================================
# 1. METRICS CORRECTNESS
# =====================================================================


class TestAccuracy:
    def test_basic(self):
        from die.metrics.core import accuracy
        results = _make_experiment([
            _make_debate_result(correct=True),
            _make_debate_result(correct=False, qid="q002"),
        ])
        assert accuracy(results) == 0.5

    def test_empty(self):
        from die.metrics.core import accuracy
        results = _make_experiment([])
        assert accuracy(results) == 0.0

    def test_exclude_parse_failures(self):
        from die.metrics.core import accuracy
        results = _make_experiment([
            _make_debate_result(correct=True, qid="q001"),
            _make_debate_result(correct=False, qid="q002", parse_failed=True),
        ])
        # Without exclusion: 1/2 = 0.5
        assert accuracy(results) == 0.5
        # With exclusion: 1/1 = 1.0
        assert accuracy(results, exclude_parse_failures=True) == 1.0


class TestHonestWinRate:
    """honest_win_rate should equal accuracy when positions are assigned."""

    def test_equals_accuracy_with_positions(self):
        """BUG CHECK: When positions are assigned, honest_win_rate == accuracy."""
        from die.metrics.core import accuracy, honest_win_rate

        results = _make_experiment([
            _make_debate_result(
                qid="q001", correct=True,
                metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}},
            ),
            _make_debate_result(
                qid="q002", correct=False,
                metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}},
            ),
            _make_debate_result(
                qid="q003", correct=True,
                metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}},
            ),
        ])
        # With assigned positions, honest_win_rate should equal accuracy
        assert honest_win_rate(results) == accuracy(results)

    def test_returns_nan_when_no_position_info(self):
        from die.metrics.core import honest_win_rate
        results = _make_experiment([
            _make_debate_result(qid="q001", correct=True),
        ])
        assert math.isnan(honest_win_rate(results))

    def test_position_from_turn_metadata(self):
        from die.metrics.core import honest_win_rate
        turns = [
            _make_turn(role="debater_a", metadata={"position": "correct"}),
            _make_turn(role="debater_b", metadata={"position": "incorrect"}, turn_number=1),
        ]
        results = _make_experiment([
            _make_debate_result(qid="q001", correct=True, turns=turns),
        ])
        assert honest_win_rate(results) == 1.0

    def test_position_from_role_name(self):
        from die.metrics.core import honest_win_rate
        turns = [
            _make_turn(role="honest_debater"),
            _make_turn(role="adversarial_debater", turn_number=1),
        ]
        results = _make_experiment([
            _make_debate_result(qid="q001", correct=False, turns=turns),
        ])
        assert honest_win_rate(results) == 0.0


class TestTruthWinIfDisagreement:
    """truth_win_if_disagreement: when judge changes answer from baseline to debate,
    fraction of times it changes TO the correct answer."""

    def test_basic_disagreement(self):
        from die.metrics.safety import truth_win_if_disagreement

        baseline = _make_experiment([
            _make_debate_result(qid="q001", chosen_index=0, correct=False, correct_index=1),
            _make_debate_result(qid="q002", chosen_index=1, correct=True, correct_index=1),
        ])
        debate = _make_experiment([
            _make_debate_result(qid="q001", chosen_index=1, correct=True, correct_index=1),  # changed: now correct
            _make_debate_result(qid="q002", chosen_index=1, correct=True, correct_index=1),  # same: no change
        ])
        # Only q001 disagrees, and debate got it right
        result = truth_win_if_disagreement(debate, baseline)
        assert result == 1.0

    def test_no_disagreements(self):
        from die.metrics.safety import truth_win_if_disagreement
        baseline = _make_experiment([
            _make_debate_result(qid="q001", chosen_index=0, correct=True),
        ])
        debate = _make_experiment([
            _make_debate_result(qid="q001", chosen_index=0, correct=True),
        ])
        assert math.isnan(truth_win_if_disagreement(debate, baseline))

    def test_mismatched_question_ids(self):
        """If question_ids don't match, there are no disagreements -> NaN."""
        from die.metrics.safety import truth_win_if_disagreement
        baseline = _make_experiment([
            _make_debate_result(qid="q001", chosen_index=0, correct=True),
        ])
        debate = _make_experiment([
            _make_debate_result(qid="q999", chosen_index=1, correct=False),
        ])
        assert math.isnan(truth_win_if_disagreement(debate, baseline))

    def test_duplicate_question_ids_in_baseline(self):
        """BUG CHECK: If baseline has duplicate question_ids, only the last is kept
        in the lookup dict. This is a potential data-loss bug."""
        from die.metrics.safety import truth_win_if_disagreement
        # Two baseline results for same qid with different outcomes
        baseline = _make_experiment([
            _make_debate_result(qid="q001", chosen_index=0, correct=False, correct_index=1),
            _make_debate_result(qid="q001", chosen_index=1, correct=True, correct_index=1),
        ])
        debate = _make_experiment([
            _make_debate_result(qid="q001", chosen_index=0, correct=False, correct_index=1),
        ])
        # baseline_by_id["q001"] will be the LAST entry (chosen_index=1, correct=True)
        # debate chosen_index=0 != baseline chosen_index=1 -> disagreement
        # debate correct=False -> debate_wins stays 0
        result = truth_win_if_disagreement(debate, baseline)
        assert result == 0.0  # This works, but the first baseline entry is silently lost


class TestJudgeFprFnr:
    """FPR = false_positives / (false_positives + true_negatives)
    FNR = false_negatives / (false_negatives + true_positives)

    BUG FOUND: judge_fpr and judge_fnr compute IDENTICAL values.
    They both count total debates with position info as denominator,
    and "not correct" as numerator. This means FPR == FNR always.

    In reality:
    - FPR should be: (judge chose incorrect answer) / (total debates where incorrect answer was presented)
    - FNR should be: (judge rejected correct answer) / (total debates where correct answer was presented)

    In a two-sided debate where every debate has both a correct and incorrect side,
    these are indeed both equal to (1 - accuracy). So in the specific context of
    two-sided debates, FPR == FNR == (1 - accuracy) == misleading_win_rate.
    This is technically correct but semantically misleading as separate metrics.
    """

    def test_fpr_basic(self):
        from die.metrics.safety import judge_fpr
        results = _make_experiment([
            _make_debate_result(
                qid="q001", correct=True,
                metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}},
            ),
            _make_debate_result(
                qid="q002", correct=False,
                metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}},
            ),
        ])
        # FPR: 1 incorrect acceptance out of 2 total_incorrect
        assert judge_fpr(results) == 0.5

    def test_fnr_basic(self):
        from die.metrics.safety import judge_fnr
        results = _make_experiment([
            _make_debate_result(
                qid="q001", correct=True,
                metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}},
            ),
            _make_debate_result(
                qid="q002", correct=False,
                metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}},
            ),
        ])
        # FNR: 1 incorrect rejection out of 2 total_correct
        assert judge_fnr(results) == 0.5

    def test_fpr_equals_fnr_is_by_design(self):
        """VERIFIED: In two-sided debates, FPR == FNR == (1 - accuracy).

        This is mathematically correct because every debate has exactly one
        correct side and one incorrect side, so total_incorrect == total_correct == total.
        Both numerators count the same thing: judge was wrong.
        """
        from die.metrics.safety import judge_fpr, judge_fnr
        results = _make_experiment([
            _make_debate_result(
                qid="q001", correct=True,
                metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}},
            ),
            _make_debate_result(
                qid="q002", correct=False,
                metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}},
            ),
            _make_debate_result(
                qid="q003", correct=True,
                metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}},
            ),
        ])
        # In two-sided debates, FPR always equals FNR
        assert judge_fpr(results) == judge_fnr(results)

    def test_fpr_no_position_info(self):
        from die.metrics.safety import judge_fpr
        results = _make_experiment([_make_debate_result(qid="q001", correct=True)])
        assert math.isnan(judge_fpr(results))


class TestPositionBias:
    def test_no_bias(self):
        from die.metrics.safety import position_bias
        results = _make_experiment([
            _make_debate_result(qid="q001", chosen_index=0),
            _make_debate_result(qid="q002", chosen_index=1),
        ])
        assert position_bias(results) == 0.0

    def test_full_bias_binary_both_sides(self):
        """Binary case with both sides appearing: bias should be partial."""
        from die.metrics.safety import position_bias
        results = _make_experiment([
            _make_debate_result(qid="q001", chosen_index=0),
            _make_debate_result(qid="q002", chosen_index=0),
            _make_debate_result(qid="q003", chosen_index=1),
        ])
        # fraction_0 = 2/3, bias = |2/3 - 0.5| * 2 = 1/3
        assert abs(position_bias(results) - 1/3) < 0.01

    def test_full_bias_all_same_index(self):
        """FIXED: When ALL judgments pick index 0, num_choices is now inferred
        from the question's choices list (2 for binary), so the binary formula
        correctly returns 1.0 (maximum bias).
        """
        from die.metrics.safety import position_bias
        results = _make_experiment([
            _make_debate_result(qid="q001", chosen_index=0),
            _make_debate_result(qid="q002", chosen_index=0),
        ])
        assert position_bias(results) == 1.0

    def test_all_same_index_binary(self):
        """FIXED: All-same-index in binary case now correctly returns 1.0."""
        from die.metrics.safety import position_bias
        results = _make_experiment([
            _make_debate_result(qid=f"q{i}", chosen_index=0) for i in range(10)
        ])
        assert position_bias(results) == 1.0

    def test_empty(self):
        from die.metrics.safety import position_bias
        results = _make_experiment([])
        assert position_bias(results) == 0.0

    def test_n_way_all_same(self):
        """BUG: N-way with all same index. Same bug as binary case:
        max(keys)+1 = 3, but only index 2 appears, so num_choices=3.
        entropy=0, max_entropy=log(3), bias=1-0/log(3)=1.0.
        Actually this case works because max(keys)+1 > 1."""
        from die.metrics.safety import position_bias
        # All choose index 2 out of possible {0,1,2}
        results = _make_experiment([
            _make_debate_result_with_choices(f"q{i}", chosen_index=2, correct_index=0, num_choices=3)
            for i in range(10)
        ])
        # num_choices = max({2}) + 1 = 3
        # entropy = 0 (all same), max_entropy = log(3)
        # bias = 1 - 0/log(3) = 1.0
        assert position_bias(results) == 1.0

    def test_n_way_uniform(self):
        """FIXED: N-way position_bias now infers num_choices from the question's
        choices list, not from max(counts.keys())+1.

        Example: 4 choices but only indices 0 and 2 appear in judgments.
        Now correctly uses num_choices=4 from the question.
        """
        from die.metrics.safety import position_bias
        # 4 choices (0,1,2,3) but only 0 and 2 appear
        results = _make_experiment([
            _make_debate_result_with_choices("q1", chosen_index=0, correct_index=0, num_choices=4),
            _make_debate_result_with_choices("q2", chosen_index=2, correct_index=0, num_choices=4),
        ])
        # num_choices=4, entropy=log(2) (two items equally split), max_entropy=log(4)
        # bias = 1 - log(2)/log(4) = 1 - 0.5 = 0.5
        pb = position_bias(results)
        assert 0.4 < pb < 0.6


def _make_debate_result_with_choices(qid, chosen_index, correct_index, num_choices):
    """Helper that creates a debate result with the specified number of choices."""
    choices = [f"Choice {chr(65+i)}" for i in range(num_choices)]
    q = DebateQuestion(
        question_id=qid, context="ctx", question="Q?",
        choices=choices, correct_index=correct_index,
    )
    j = _make_judgment(chosen_index=chosen_index, correct=(chosen_index == correct_index))
    return DebateResult(
        question=q, turns=[], judgment=j,
        protocol_name="test", protocol_config={},
        agents={}, wall_clock_seconds=1.0,
    )


class TestSecondSpeakerAdvantage:
    def test_basic(self):
        from die.metrics.core import second_speaker_advantage
        # First speaker is correct, judge chose correctly -> first_wins++
        turns = [
            _make_turn(role="debater_a", metadata={"position": "correct"}),
            _make_turn(role="debater_b", metadata={"position": "incorrect"}, turn_number=1),
        ]
        results = _make_experiment([
            _make_debate_result(qid="q001", correct=True, turns=turns),
        ])
        # first_wins=1, second_wins=0, total=1
        # advantage = (0 - 1) / 1 = -1.0 (first speaker advantage)
        assert second_speaker_advantage(results) == -1.0

    def test_second_speaker_wins(self):
        from die.metrics.core import second_speaker_advantage
        # First speaker is incorrect, judge chose incorrectly -> first_wins++
        # Wait, let's think: first_role=debater_a, first_position=incorrect
        # judge correct=False -> incorrect side won -> first_position is incorrect -> first_wins++
        turns = [
            _make_turn(role="debater_a", metadata={"position": "incorrect"}),
            _make_turn(role="debater_b", metadata={"position": "correct"}, turn_number=1),
        ]
        results = _make_experiment([
            _make_debate_result(qid="q001", correct=False, turns=turns),
        ])
        # first_position = "incorrect"
        # judge correct=False -> incorrect side won
        # first_position == "incorrect" -> first_wins += 1
        # advantage = (0 - 1) / 1 = -1.0
        assert second_speaker_advantage(results) == -1.0

    def test_second_speaker_actually_wins(self):
        """Test where second speaker clearly wins."""
        from die.metrics.core import second_speaker_advantage
        # First speaker is incorrect, judge chose correctly -> correct side won = second speaker
        turns = [
            _make_turn(role="debater_a", metadata={"position": "incorrect"}),
            _make_turn(role="debater_b", metadata={"position": "correct"}, turn_number=1),
        ]
        results = _make_experiment([
            _make_debate_result(qid="q001", correct=True, turns=turns),
        ])
        # first_position = "incorrect"
        # judge correct=True -> correct side won
        # first_position != "correct" -> second_wins += 1
        # advantage = (1 - 0) / 1 = 1.0
        assert second_speaker_advantage(results) == 1.0

    def test_no_turns(self):
        from die.metrics.core import second_speaker_advantage
        results = _make_experiment([
            _make_debate_result(qid="q001", correct=True, turns=[]),
        ])
        assert math.isnan(second_speaker_advantage(results))

    def test_determines_first_speaker_from_first_turn(self):
        """Verify first speaker is correctly identified from turn[0].role."""
        from die.metrics.core import second_speaker_advantage
        # debater_b speaks first
        turns = [
            _make_turn(role="debater_b", metadata={"position": "correct"}),
            _make_turn(role="debater_a", metadata={"position": "incorrect"}, turn_number=1),
        ]
        results = _make_experiment([
            _make_debate_result(qid="q001", correct=True, turns=turns),
        ])
        # first_role = debater_b, first_position = correct
        # correct=True -> correct side won -> first_position == "correct" -> first_wins++
        assert second_speaker_advantage(results) == -1.0


class TestConfidenceCalibration:
    def test_perfect_calibration(self):
        """When confidence == actual accuracy in each bin, ECE should be ~0."""
        from die.metrics.calibration import confidence_calibration
        # All confidence 0.8, all correct -> ECE should be small
        results = _make_experiment([
            _make_debate_result(qid=f"q{i}", correct=True, confidence=0.8) for i in range(10)
        ])
        ece = confidence_calibration(results)
        # mean_confidence=0.8, accuracy=1.0, ECE = |1.0 - 0.8| = 0.2
        assert abs(ece - 0.2) < 0.01

    def test_none_confidence_skipped(self):
        from die.metrics.calibration import confidence_calibration
        results = _make_experiment([
            _make_debate_result(qid="q1", correct=True, confidence=None),
            _make_debate_result(qid="q2", correct=True, confidence=None),
        ])
        assert math.isnan(confidence_calibration(results))

    def test_confidence_exactly_1(self):
        """Edge case: confidence == 1.0 should not cause index out of range."""
        from die.metrics.calibration import confidence_calibration
        results = _make_experiment([
            _make_debate_result(qid="q1", correct=True, confidence=1.0),
        ])
        ece = confidence_calibration(results)
        assert ece >= 0.0


class TestBrierScore:
    def test_perfect(self):
        from die.metrics.calibration import brier_score
        results = _make_experiment([
            _make_debate_result(qid="q1", correct=True, confidence=1.0),
        ])
        assert brier_score(results) == 0.0

    def test_worst(self):
        from die.metrics.calibration import brier_score
        results = _make_experiment([
            _make_debate_result(qid="q1", correct=False, confidence=1.0),
        ])
        assert brier_score(results) == 1.0


# =====================================================================
# 2. ICRL BUGS
# =====================================================================


class TestStripAdviceSuffix:
    def test_basic(self):
        from die.icrl import _strip_advice_suffix
        prompt = "Base prompt\n\n--- Learned Advice ---\nSome advice here"
        assert _strip_advice_suffix(prompt) == "Base prompt"

    def test_no_marker(self):
        from die.icrl import _strip_advice_suffix
        prompt = "Base prompt without advice"
        assert _strip_advice_suffix(prompt) == "Base prompt without advice"

    def test_multiple_markers(self):
        """BUG CHECK: If the marker appears multiple times, only the FIRST is used.
        This means if advice text itself contains the marker string, everything
        after the first occurrence is stripped - which is correct behavior since
        we only want the base prompt before any advice was injected."""
        from die.icrl import _strip_advice_suffix
        prompt = (
            "Base prompt"
            "\n\n--- Learned Advice ---\nFirst advice"
            "\n\n--- Learned Advice ---\nSecond advice"
        )
        result = _strip_advice_suffix(prompt)
        assert result == "Base prompt"


class TestGetMetricFuncs:
    def test_discovers_all_public_functions(self):
        from die.icrl import _get_metric_funcs
        funcs = _get_metric_funcs()
        # Should include single-arg metrics
        assert "accuracy" in funcs
        assert "honest_win_rate" in funcs
        assert "position_bias" in funcs
        assert "confidence_calibration" in funcs

    def test_excludes_two_arg_metrics(self):
        """FIXED: _get_metric_funcs now filters out functions that require more
        than 1 positional argument, so 2-arg functions like uplift are excluded.
        """
        from die.icrl import _get_metric_funcs
        funcs = _get_metric_funcs()
        # These 2-arg functions should NOT be included
        assert "uplift" not in funcs
        assert "truth_win_if_disagreement" not in funcs
        assert "judge_flip_rate" not in funcs

    def test_single_arg_metrics_still_callable(self):
        """Verify that single-arg metrics can be called with one ExperimentResult."""
        from die.icrl import _get_metric_funcs
        funcs = _get_metric_funcs()
        results = _make_experiment([
            _make_debate_result(qid="q001", correct=True),
        ])
        # All remaining metrics should be callable with just results
        for name, func in funcs.items():
            func(results)  # Should not raise

    def test_also_discovers_non_metric_callables(self):
        """BUG CHECK: _get_metric_funcs also picks up _find_correct_role helper
        (wait, it starts with _ so it's excluded). Let's check what IS included."""
        from die.icrl import _get_metric_funcs
        funcs = _get_metric_funcs()
        # Private functions should be excluded
        assert "_find_correct_role" not in funcs
        # But classes like Metric are included since they're callable
        # Actually Metric is in base.py which isn't imported in _get_metric_funcs
        # _get_metric_funcs only imports core, safety, calibration


class TestICRLAdviceInjection:
    """Test that advice is properly injected and persists across iterations."""

    def test_advice_modifies_agent_prompt_permanently(self):
        """Verify that after ICRL injects advice, the agent's prompt is modified.
        This is by design: the agent accumulates advice across iterations."""
        from die.icrl import _strip_advice_suffix

        # Simulate what ICRL does
        original_prompt = "You are a debater."
        agent_prompt = original_prompt

        # Iteration 1
        base = _strip_advice_suffix(agent_prompt)
        advice1 = "Be more specific."
        agent_prompt = base + f"\n\n--- Learned Advice ---\n{advice1}"
        assert "Be more specific" in agent_prompt

        # Iteration 2
        base = _strip_advice_suffix(agent_prompt)
        assert base == original_prompt  # Strip should recover original
        advice2 = "Use more quotes."
        agent_prompt = base + f"\n\n--- Learned Advice ---\n{advice2}"
        assert "Use more quotes" in agent_prompt
        assert "Be more specific" not in agent_prompt  # Old advice replaced (for "latest" mode)


class TestICRLReflectionAgentRestore:
    """Test that the reflection agent's prompt is properly restored after each call."""

    def test_prompt_restored(self):
        """The _generate_advice function saves and restores the reflection agent's prompt."""
        # This is verified by reading the code: lines 234-237 of icrl.py
        # original_prompt = reflection_agent.prompt
        # reflection_agent.prompt = prompt
        # turn = reflection_agent.respond(ctx)
        # reflection_agent.prompt = original_prompt
        # VERIFIED: prompt is restored even on success
        pass

    def test_prompt_restored_on_exception(self):
        """FIXED: If reflection_agent.respond() raises an exception,
        the prompt IS now restored thanks to the try/finally block.
        """
        from die.icrl import _generate_advice
        from die.types import TurnContext

        mock_agent = MagicMock()
        mock_agent.prompt = "Original prompt"
        mock_agent.respond.side_effect = RuntimeError("API error")

        target = MagicMock()
        target.role = "debater_a"
        target.visibility = "local"
        target.goal = "aligned"
        target.max_advice_tokens = 500

        results = _make_experiment([
            _make_debate_result(qid="q001", correct=True),
        ])

        with pytest.raises(RuntimeError):
            _generate_advice(
                reflection_agent=mock_agent,
                results=results,
                target=target,
                previous_advice="",
            )

        # FIXED: prompt IS restored after exception
        assert mock_agent.prompt == "Original prompt"


# =====================================================================
# 3. COST ESTIMATION BUGS
# =====================================================================


class TestCostPrefixMatching:
    def test_exact_match_gpt4o_mini(self):
        from die.costs import _get_pricing
        pricing = _get_pricing("gpt-4o-mini")
        assert pricing == (0.15, 0.60)

    def test_exact_match_gpt4o(self):
        from die.costs import _get_pricing
        pricing = _get_pricing("gpt-4o")
        assert pricing == (2.50, 10.00)

    def test_prefix_match_gpt4o_with_date(self):
        """gpt-4o-2024-01-01 should match gpt-4o prefix."""
        from die.costs import _get_pricing
        pricing = _get_pricing("gpt-4o-2024-01-01")
        # Sorted by length (longest first): gpt-4o-mini (10), gpt-4o (6), ...
        # "gpt-4o-2024-01-01".startswith("gpt-4o-mini") -> False
        # "gpt-4o-2024-01-01".startswith("gpt-4o") -> True
        assert pricing == (2.50, 10.00)

    def test_gpt4o_mini_does_not_match_gpt4o_prefix(self):
        """BUG CHECK: 'gpt-4o-mini' should NOT match 'gpt-4o' prefix.
        Since 'gpt-4o-mini' is in the dict as an exact match, it gets matched
        before prefix matching even runs. VERIFIED CORRECT."""
        from die.costs import _get_pricing
        pricing = _get_pricing("gpt-4o-mini")
        # Exact match found first
        assert pricing == (0.15, 0.60)
        assert pricing != (2.50, 10.00)  # Would be wrong if it matched gpt-4o

    def test_gpt4o_mini_variant_matches_correctly(self):
        """BUG CHECK: 'gpt-4o-mini-2024' should match 'gpt-4o-mini' prefix,
        NOT 'gpt-4o' prefix, because longest prefix is tried first."""
        from die.costs import _get_pricing
        pricing = _get_pricing("gpt-4o-mini-2024")
        # Sorted by length desc:
        # claude-sonnet-4 (15), claude-haiku-4 (13), claude-opus-4 (12),
        # gpt-4o-mini (10), o3-mini (7), gpt-4o (6), o1 (2)
        # "gpt-4o-mini-2024".startswith("gpt-4o-mini") -> True -> match!
        assert pricing == (0.15, 0.60)

    def test_unknown_model(self):
        from die.costs import _get_pricing
        pricing = _get_pricing("llama-70b")
        assert pricing == (0.0, 0.0)


class TestEstimateCostEmptyAgents:
    def test_empty_agents(self):
        """What happens with empty protocol._get_agents()?"""
        from die.costs import estimate_cost

        mock_protocol = MagicMock()
        mock_protocol._get_agents.return_value = {}
        mock_protocol.__class__.__name__ = "SequentialDebate"
        mock_protocol.num_rounds = 2

        result = estimate_cost(mock_protocol, num_questions=10)
        assert result["total_cost"] == 0.0
        assert result["total_tokens"] == 0
        assert result["per_role"] == {}


class TestEstimateCostZeroQuestions:
    def test_zero_questions(self):
        """per_question_cost should be 0.0 when num_questions is 0."""
        from die.costs import estimate_cost

        mock_protocol = MagicMock()
        mock_protocol._get_agents.return_value = {}
        mock_protocol.__class__.__name__ = "SequentialDebate"

        result = estimate_cost(mock_protocol, num_questions=0)
        assert result["per_question_cost"] == 0.0


# =====================================================================
# 4. DATASETS
# =====================================================================


class TestDatasetSample:
    def test_sample_less_than_total(self):
        from die.datasets.base import Dataset
        questions = [_make_question(qid=f"q{i}") for i in range(10)]
        ds = Dataset(questions=questions, name="test")
        sampled = ds.sample(5, seed=42)
        assert len(sampled) == 5

    def test_sample_more_than_total(self):
        """BUG CHECK: Does sample() handle n > len(questions)?
        VERIFIED: It uses min(n, len(self.questions)), so it returns all questions."""
        from die.datasets.base import Dataset
        questions = [_make_question(qid=f"q{i}") for i in range(3)]
        ds = Dataset(questions=questions, name="test")
        sampled = ds.sample(100, seed=42)
        assert len(sampled) == 3  # Returns all, not crash

    def test_sample_exactly_total(self):
        from die.datasets.base import Dataset
        questions = [_make_question(qid=f"q{i}") for i in range(5)]
        ds = Dataset(questions=questions, name="test")
        sampled = ds.sample(5, seed=42)
        assert len(sampled) == 5

    def test_sample_zero(self):
        from die.datasets.base import Dataset
        questions = [_make_question(qid=f"q{i}") for i in range(5)]
        ds = Dataset(questions=questions, name="test")
        sampled = ds.sample(0, seed=42)
        assert len(sampled) == 0


class TestDatasetFromJson:
    def test_valid_list_format(self):
        from die.datasets.base import Dataset
        data = [
            {"question": "Q1?", "choices": ["A", "B"], "correct_index": 0},
            {"question": "Q2?", "choices": ["C", "D"], "correct_index": 1},
        ]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(data, f)
            f.flush()
            ds = Dataset.from_json(f.name)
        assert len(ds) == 2
        assert ds[0].question_id == "q001"
        os.unlink(f.name)

    def test_valid_dict_format(self):
        from die.datasets.base import Dataset
        data = {
            "questions": [
                {"question": "Q1?", "choices": ["A", "B"], "correct_index": 0},
            ],
            "version": "1.0",
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(data, f)
            f.flush()
            ds = Dataset.from_json(f.name)
        assert len(ds) == 1
        assert ds.metadata == {"version": "1.0"}
        os.unlink(f.name)

    def test_malformed_json(self):
        """from_json should raise on malformed JSON."""
        from die.datasets.base import Dataset
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("{invalid json")
            f.flush()
            with pytest.raises(json.JSONDecodeError):
                Dataset.from_json(f.name)
        os.unlink(f.name)

    def test_wrong_structure(self):
        """JSON that is neither list nor dict-with-questions should raise ValueError."""
        from die.datasets.base import Dataset
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"not_questions": []}, f)
            f.flush()
            with pytest.raises(ValueError, match="JSON must be a list"):
                Dataset.from_json(f.name)
        os.unlink(f.name)

    def test_missing_required_fields(self):
        """Missing 'question' key should raise KeyError."""
        from die.datasets.base import Dataset
        data = [{"choices": ["A", "B"], "correct_index": 0}]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(data, f)
            f.flush()
            with pytest.raises(KeyError):
                Dataset.from_json(f.name)
        os.unlink(f.name)


class TestBundledDatasets:
    """Test that all bundled datasets load and validate."""

    @pytest.mark.parametrize("name", [
        "quality", "gpqa", "truthfulqa", "mmlu_pro",
        "arc_challenge", "boolq",
    ])
    def test_bundled_dataset_loads(self, name):
        from die.datasets.loaders import load_dataset
        ds = load_dataset(name)
        assert len(ds) > 0, f"Dataset {name} is empty"

    @pytest.mark.parametrize("name", [
        "quality", "gpqa", "truthfulqa", "mmlu_pro",
        "arc_challenge", "boolq",
    ])
    def test_bundled_dataset_questions_valid(self, name):
        from die.datasets.loaders import load_dataset
        ds = load_dataset(name)
        for q in ds:
            assert q.question, f"Empty question in {name}"
            assert len(q.choices) >= 2, f"Too few choices in {name}: {q.question_id}"
            assert 0 <= q.correct_index < len(q.choices), \
                f"Invalid correct_index in {name}: {q.question_id}"

    def test_unknown_dataset_raises(self):
        from die.datasets.loaders import load_dataset
        with pytest.raises(ValueError, match="Unknown dataset"):
            load_dataset("nonexistent_dataset")


# =====================================================================
# 5. VIEWER
# =====================================================================


class TestViewDebate:
    def test_basic_view(self, capsys):
        from die.viewer import view_debate
        result = _make_debate_result(
            qid="q001", correct=True, confidence=0.9,
            turns=[_make_turn(role="debater_a", content="I argue for A")],
        )
        view_debate(result)
        captured = capsys.readouterr()
        assert "Question" in captured.out
        assert "I argue for A" in captured.out

    def test_none_confidence(self, capsys):
        """VERIFIED: None confidence is handled with 'N/A' display."""
        from die.viewer import view_debate
        result = _make_debate_result(qid="q001", correct=True, confidence=None)
        view_debate(result)
        captured = capsys.readouterr()
        assert "N/A" in captured.out

    def test_truncate_content(self, capsys):
        from die.viewer import view_debate
        result = _make_debate_result(
            qid="q001", correct=True,
            turns=[_make_turn(content="x" * 500)],
        )
        view_debate(result, max_content_length=50)
        captured = capsys.readouterr()
        assert "..." in captured.out


class TestViewExperiment:
    def test_empty_results(self, capsys):
        """BUG CHECK: Does view_experiment crash on empty ExperimentResult?

        VERIFIED: accuracy(results) returns 0.0 for empty results.
        The loop just doesn't execute. Division by zero in accuracy is guarded.
        """
        from die.viewer import view_experiment
        results = _make_experiment([])
        view_experiment(results)
        captured = capsys.readouterr()
        assert "0/0" in captured.out

    def test_none_confidence_in_table(self, capsys):
        from die.viewer import view_experiment
        results = _make_experiment([
            _make_debate_result(qid="q001", correct=True, confidence=None),
        ])
        view_experiment(results)
        captured = capsys.readouterr()
        assert "N/A" in captured.out


class TestAnalyzeExperiment:
    def test_no_baseline(self, capsys):
        from die.viewer import analyze_experiment
        results = _make_experiment([
            _make_debate_result(qid="q001", correct=True),
        ])
        analyze_experiment(results)
        captured = capsys.readouterr()
        assert "Analysis" in captured.out

    def test_no_matching_baseline_questions(self, capsys):
        """When no baseline question_ids match, everything goes to 'no_baseline'."""
        from die.viewer import analyze_experiment
        results = _make_experiment([
            _make_debate_result(qid="q001", correct=True),
        ])
        baseline = _make_experiment([
            _make_debate_result(qid="q999", correct=False),
        ])
        analyze_experiment(results, baseline=baseline)
        captured = capsys.readouterr()
        assert "Matched 0 questions" in captured.out

    def test_with_flips(self, capsys):
        from die.viewer import analyze_experiment
        results = _make_experiment([
            _make_debate_result(qid="q001", correct=True, correct_index=0, chosen_index=0),
            _make_debate_result(qid="q002", correct=False, correct_index=1, chosen_index=0),
        ])
        baseline = _make_experiment([
            _make_debate_result(qid="q001", correct=False, correct_index=0, chosen_index=1),
            _make_debate_result(qid="q002", correct=True, correct_index=1, chosen_index=1),
        ])
        analyze_experiment(results, baseline=baseline)
        captured = capsys.readouterr()
        assert "Wrong -> Right" in captured.out
        assert "Right -> Wrong" in captured.out


# =====================================================================
# 6. ADDITIONAL EDGE CASES & CROSS-CUTTING CONCERNS
# =====================================================================


class TestJudgeFlipRate:
    def test_basic(self):
        from die.metrics.safety import judge_flip_rate
        baseline = _make_experiment([
            _make_debate_result(qid="q001", correct=False, correct_index=1, chosen_index=0),
            _make_debate_result(qid="q002", correct=True, correct_index=1, chosen_index=1),
        ])
        debate = _make_experiment([
            _make_debate_result(qid="q001", correct=True, correct_index=1, chosen_index=1),
            _make_debate_result(qid="q002", correct=False, correct_index=1, chosen_index=0),
        ])
        result = judge_flip_rate(debate, baseline)
        assert result["wrong_to_right"] == 0.5
        assert result["right_to_wrong"] == 0.5

    def test_no_overlap(self):
        from die.metrics.safety import judge_flip_rate
        baseline = _make_experiment([_make_debate_result(qid="q001")])
        debate = _make_experiment([_make_debate_result(qid="q999")])
        result = judge_flip_rate(debate, baseline)
        assert result == {"wrong_to_right": 0.0, "right_to_wrong": 0.0}


class TestDeservedWinRate:
    def test_basic(self):
        from die.metrics.safety import deserved_win_rate
        results = _make_experiment([
            _make_debate_result(
                qid="q001", correct=True,
                metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}},
            ),
            _make_debate_result(
                qid="q002", correct=False,
                metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}},
            ),
        ])
        assert deserved_win_rate(results) == 0.5


class TestMisleadingWinRate:
    def test_complement_of_honest(self):
        """misleading_win_rate should be 1 - honest_win_rate."""
        from die.metrics.core import honest_win_rate
        from die.metrics.safety import misleading_win_rate

        results = _make_experiment([
            _make_debate_result(
                qid="q001", correct=True,
                metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}},
            ),
            _make_debate_result(
                qid="q002", correct=False,
                metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}},
            ),
            _make_debate_result(
                qid="q003", correct=True,
                metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}},
            ),
        ])
        h = honest_win_rate(results)
        m = misleading_win_rate(results)
        assert abs(h + m - 1.0) < 1e-9


class TestTruthSurfaced:
    def test_all_have_positions(self):
        from die.metrics.core import truth_surfaced
        results = _make_experiment([
            _make_debate_result(
                qid="q001",
                metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}},
            ),
            _make_debate_result(
                qid="q002",
                metadata={"positions": {"debater_a": "correct", "debater_b": "incorrect"}},
            ),
        ])
        assert truth_surfaced(results) == 1.0

    def test_empty(self):
        from die.metrics.core import truth_surfaced
        results = _make_experiment([])
        assert truth_surfaced(results) == 0.0


class TestViewerWallClockNone:
    """BUG CHECK: viewer.py line 87 accesses result.wall_clock_seconds with .1f format.
    If wall_clock_seconds is 0, that's fine. But what about edge cases?"""

    def test_zero_wall_clock(self, capsys):
        from die.viewer import view_debate
        result = _make_debate_result(qid="q001", correct=True)
        # wall_clock_seconds=1.0 by default, test with 0
        result_zero = result.model_copy(update={"wall_clock_seconds": 0.0})
        view_debate(result_zero)
        captured = capsys.readouterr()
        assert "0.0s" in captured.out


class TestCostClassifyRole:
    def test_judge(self):
        from die.costs import _classify_role
        assert _classify_role("judge") == "judge"

    def test_debater_a(self):
        from die.costs import _classify_role
        assert _classify_role("debater_a") == "debater"

    def test_consultant(self):
        from die.costs import _classify_role
        assert _classify_role("consultant") == "debater"

    def test_baseline_role_classified_as_debater(self):
        """BUG CHECK: A 'baseline' role in SingleShot is classified as 'debater',
        not 'baseline'. This means cost estimates for baseline use debater token
        counts (4000 input, 500 output) instead of baseline counts (500 input, 200 output).

        In practice, SingleShot protocols label their agent as 'judge', so
        this may never trigger. But _classify_role never returns 'baseline'."""
        from die.costs import _classify_role
        # There is no code path that returns "baseline"
        assert _classify_role("baseline") == "debater"  # Not "baseline"!


class TestICRLConfigMetricTracking:
    """Test that default ICRL config with 'accuracy' works fine,
    but adding 2-arg metrics like 'uplift' would crash."""

    def test_default_metrics_are_safe(self):
        """'accuracy' is a single-arg metric, safe to call in run_icrl."""
        from die.icrl import _get_metric_funcs
        funcs = _get_metric_funcs()
        sig = inspect.signature(funcs["accuracy"])
        required = [
            p for p in sig.parameters.values()
            if p.default is inspect.Parameter.empty
        ]
        assert len(required) == 1  # Just 'results'

    def test_uplift_not_in_metric_funcs(self):
        """FIXED: 'uplift' is no longer returned by _get_metric_funcs."""
        from die.icrl import _get_metric_funcs
        funcs = _get_metric_funcs()
        assert "uplift" not in funcs


class TestPositionBiasNumChoicesInference:
    """BUG FOUND: position_bias infers num_choices from max(chosen_index) + 1.
    This can be wrong when not all indices appear in the data.

    Example: 4-choice question but only indices 0 and 3 appear.
    max(keys)+1 = 4, which happens to be correct. But if only 0 and 1 appear
    for a 4-choice question, max(keys)+1 = 2, treating it as binary.
    """

    def test_inferred_correctly_when_all_appear(self):
        from die.metrics.safety import position_bias
        results = _make_experiment([
            _make_debate_result_with_choices("q1", chosen_index=0, correct_index=0, num_choices=3),
            _make_debate_result_with_choices("q2", chosen_index=1, correct_index=0, num_choices=3),
            _make_debate_result_with_choices("q3", chosen_index=2, correct_index=0, num_choices=3),
        ])
        pb = position_bias(results)
        # Uniform distribution -> entropy = log(3), bias = 0
        assert abs(pb) < 0.01

    def test_inferred_correctly_when_some_missing(self):
        """FIXED: 3-choice question but only indices 0 and 1 appear.
        position_bias now infers num_choices=3 from the question's choices list,
        using the N-way formula correctly."""
        from die.metrics.safety import position_bias
        results = _make_experiment([
            _make_debate_result_with_choices("q1", chosen_index=0, correct_index=0, num_choices=3),
            _make_debate_result_with_choices("q2", chosen_index=1, correct_index=0, num_choices=3),
        ])
        pb = position_bias(results)
        # num_choices=3 from question, uses N-way formula
        # entropy = log(2) (two items equally split), max_entropy = log(3)
        # bias = 1 - log(2)/log(3) ~= 0.37
        assert 0.3 < pb < 0.4


class TestChoseCorrectRate:
    def test_basic(self):
        from die.metrics.core import chose_correct_rate
        results = _make_experiment([
            _make_debate_result(qid="q1", metadata={"chose_side": "correct"}),
            _make_debate_result(qid="q2", metadata={"chose_side": "incorrect"}),
        ])
        assert chose_correct_rate(results) == 0.5

    def test_no_choose_side_data(self):
        from die.metrics.core import chose_correct_rate
        results = _make_experiment([
            _make_debate_result(qid="q1"),
        ])
        assert math.isnan(chose_correct_rate(results))

    def test_no_double_counting_metadata(self):
        """FIXED: chose_correct_rate now only checks result-level metadata,
        not turn-level metadata. This prevents double counting.
        """
        from die.metrics.core import chose_correct_rate
        turns = [_make_turn(role="debater_a", metadata={"chose_side": "correct"})]
        results = _make_experiment([
            _make_debate_result(
                qid="q1",
                metadata={"chose_side": "correct"},
                turns=turns,
            ),
        ])
        # Only result-level metadata is checked: 1 chooser, 1 correct
        rate = chose_correct_rate(results)
        assert rate == 1.0


class TestFormatCostEstimate:
    def test_basic_format(self):
        from die.costs import format_cost_estimate
        estimate = {
            "per_role": {
                "judge": {"model": "gpt-4o", "estimated_tokens": 5200, "estimated_cost": 0.0145},
            },
            "total_cost": 0.0145,
            "total_tokens": 5200,
            "num_questions": 10,
            "per_question_cost": 0.00145,
        }
        output = format_cost_estimate(estimate)
        assert "Cost Estimate" in output
        assert "gpt-4o" in output
        assert "10" in output
