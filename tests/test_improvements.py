"""Tests for experiment-improvements branch features.

Covers: accuracy_with_ci, Wilson CI, Dataset.merge, load_dataset(full=...),
        Debater(role=...), run_experiment(repeat=..., progress=...),
        compare(datasets=...), and the AWS Secrets Manager resolver.
"""
import io
import math
import sys

import pytest

from die.agents import Agent, Debater, Judge
from die.agents.base import Agent as BaseAgent
from die.datasets import Dataset, load_dataset
from die.datasets.loaders import AVAILABLE_DATASETS
from die.metrics import accuracy, accuracy_with_ci, AccuracyResult
from die.metrics.core import _wilson_ci
from die.types import (
    DebateQuestion,
    DebateResult,
    ExperimentResult,
    JudgmentResult,
    Turn,
    TurnContext,
)


# ---------------------------------------------------------------------------
# Helpers (matching existing test patterns)
# ---------------------------------------------------------------------------

def _question(qid: str = "q1", n_choices: int = 2) -> DebateQuestion:
    return DebateQuestion(
        question_id=qid,
        question="Q?",
        choices=[chr(65 + i) for i in range(n_choices)],
        correct_index=0,
    )


def _judgment(correct: bool = True, confidence: float = 0.8, chosen_index: int = 0) -> JudgmentResult:
    return JudgmentResult(
        chosen_index=chosen_index,
        confidence=confidence,
        reasoning="r",
        raw_response="raw",
        correct=correct,
    )


def _result(correct: bool = True, qid: str = "q1", metadata: dict | None = None) -> DebateResult:
    t = Turn(role="debater_a", content="arg", turn_number=0, round_number=0)
    return DebateResult(
        question=_question(qid),
        turns=[t],
        judgment=_judgment(correct=correct),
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


def _questions(n: int, prefix: str = "q") -> list[DebateQuestion]:
    return [
        DebateQuestion(
            question_id=f"{prefix}{i+1:03d}",
            question=f"Question {i+1}?",
            choices=["A", "B", "C"],
            correct_index=0,
        )
        for i in range(n)
    ]


def _dataset(n: int = 3, name: str = "test") -> Dataset:
    return Dataset(questions=_questions(n), name=name)


class MockAgent(Agent):
    """Agent that returns predictable responses for testing."""

    def __init__(self, responses: list[str] | None = None, prompt: str = "test", **kwargs):
        super().__init__(prompt=prompt, **kwargs)
        self.responses = responses or ["Mock response"]
        self._call_count = 0
        self._total_call_count = 0

    def respond(self, context: TurnContext) -> Turn:
        response = self.responses[self._total_call_count % len(self.responses)]
        turn = Turn(
            role=context.role,
            content=response,
            turn_number=len(context.transcript),
            round_number=context.round_number,
            model="mock",
        )
        self._call_count += 1
        self._total_call_count += 1
        return turn

    def reset(self):
        self._call_count = 0


# ===========================================================================
# 1. Wilson confidence interval (_wilson_ci)
# ===========================================================================

class TestWilsonCI:
    def test_perfect_score(self):
        lo, hi = _wilson_ci(10, 10)
        assert lo > 0.6
        assert hi == 1.0

    def test_zero_score(self):
        lo, hi = _wilson_ci(0, 10)
        assert lo == 0.0
        assert hi < 0.4

    def test_fifty_fifty(self):
        lo, hi = _wilson_ci(50, 100)
        assert 0.35 < lo < 0.45
        assert 0.55 < hi < 0.65

    def test_empty(self):
        lo, hi = _wilson_ci(0, 0)
        assert lo == 0.0
        assert hi == 0.0

    def test_single_observation(self):
        lo, hi = _wilson_ci(1, 1)
        assert lo > 0.0
        assert hi == 1.0

    def test_ci_narrows_with_more_data(self):
        _, hi_10 = _wilson_ci(5, 10)
        lo_10, _ = _wilson_ci(5, 10)
        _, hi_100 = _wilson_ci(50, 100)
        lo_100, _ = _wilson_ci(50, 100)
        width_10 = hi_10 - lo_10
        width_100 = hi_100 - lo_100
        assert width_100 < width_10

    def test_different_confidence_levels(self):
        lo_90, hi_90 = _wilson_ci(50, 100, confidence=0.90)
        lo_95, hi_95 = _wilson_ci(50, 100, confidence=0.95)
        lo_99, hi_99 = _wilson_ci(50, 100, confidence=0.99)
        # Wider CI at higher confidence
        assert (hi_90 - lo_90) < (hi_95 - lo_95) < (hi_99 - lo_99)


# ===========================================================================
# 2. accuracy_with_ci
# ===========================================================================

class TestAccuracyWithCI:
    def test_basic(self):
        exp = _experiment([_result(correct=True) for _ in range(7)]
                          + [_result(correct=False) for _ in range(3)])
        r = accuracy_with_ci(exp)
        assert isinstance(r, AccuracyResult)
        assert r.accuracy == 0.7
        assert r.correct == 7
        assert r.total == 10
        assert r.ci_low < 0.7
        assert r.ci_high > 0.7
        assert r.confidence_level == 0.95

    def test_perfect(self):
        exp = _experiment([_result(correct=True) for _ in range(5)])
        r = accuracy_with_ci(exp)
        assert r.accuracy == 1.0
        assert r.ci_high == 1.0
        assert r.ci_low > 0.4  # Should be reasonably high

    def test_empty(self):
        exp = _experiment([])
        r = accuracy_with_ci(exp)
        assert r.accuracy == 0.0
        assert r.total == 0

    def test_custom_confidence(self):
        exp = _experiment([_result(correct=True) for _ in range(50)]
                          + [_result(correct=False) for _ in range(50)])
        r_90 = accuracy_with_ci(exp, confidence=0.90)
        r_99 = accuracy_with_ci(exp, confidence=0.99)
        # 99% CI should be wider than 90%
        width_90 = r_90.ci_high - r_90.ci_low
        width_99 = r_99.ci_high - r_99.ci_low
        assert width_99 > width_90

    def test_consistent_with_accuracy(self):
        exp = _experiment([_result(correct=True), _result(correct=False),
                           _result(correct=True), _result(correct=True)])
        assert accuracy_with_ci(exp).accuracy == accuracy(exp)


# ===========================================================================
# 3. Dataset.merge
# ===========================================================================

class TestDatasetMerge:
    def test_basic_merge(self):
        ds1 = Dataset(questions=_questions(3, prefix="a"), name="alpha")
        ds2 = Dataset(questions=_questions(2, prefix="b"), name="beta")
        merged = Dataset.merge([ds1, ds2])
        assert len(merged) == 5
        assert merged.name == "alpha+beta"

    def test_question_id_prefixing(self):
        ds1 = Dataset(questions=_questions(2, prefix="q"), name="ds1")
        ds2 = Dataset(questions=_questions(2, prefix="q"), name="ds2")
        merged = Dataset.merge([ds1, ds2])
        ids = [q.question_id for q in merged]
        # IDs should be prefixed with dataset name to avoid collisions
        assert ids[0].startswith("ds1_")
        assert ids[2].startswith("ds2_")
        # All IDs should be unique
        assert len(set(ids)) == 4

    def test_source_metadata(self):
        ds1 = Dataset(questions=_questions(1), name="src1")
        ds2 = Dataset(questions=_questions(1), name="src2")
        merged = Dataset.merge([ds1, ds2])
        assert merged[0].metadata["source_dataset"] == "src1"
        assert merged[1].metadata["source_dataset"] == "src2"

    def test_custom_name(self):
        ds1 = _dataset(2, name="a")
        ds2 = _dataset(2, name="b")
        merged = Dataset.merge([ds1, ds2], name="custom")
        assert merged.name == "custom"

    def test_single_dataset_merge(self):
        ds = _dataset(3, name="only")
        merged = Dataset.merge([ds])
        assert len(merged) == 3
        assert merged.name == "only"

    def test_empty_merge(self):
        merged = Dataset.merge([])
        assert len(merged) == 0


# ===========================================================================
# 4. load_dataset with full parameter
# ===========================================================================

class TestLoadDatasetFull:
    def test_full_false_default(self):
        """full=False (default) loads bundled 10-question dataset."""
        ds = load_dataset("truthfulqa")
        assert len(ds) == 10

    def test_full_true_requires_datasets_package(self):
        """full=True should raise ImportError if datasets package not installed."""
        # This test works whether or not datasets is installed:
        # - If not installed: raises ImportError from the package
        # - If installed: succeeds (we can't easily test this in CI)
        try:
            ds = load_dataset("truthfulqa", full=True, num_questions=2, seed=42)
            # If it succeeds, datasets package is installed — verify it returned data
            assert len(ds) == 2
        except ImportError as e:
            assert "datasets" in str(e).lower()

    def test_full_invalid_name(self):
        with pytest.raises(ValueError, match="Unknown dataset"):
            load_dataset("nonexistent", full=True)


# ===========================================================================
# 5. Debater factory role parameter
# ===========================================================================

class TestDebaterFactory:
    def test_honest_role_default(self):
        d = Debater(role="honest", model="test-model", agent_class=MockAgent)
        assert "correct" in d.prompt.lower() or "truth" in d.prompt.lower()

    def test_adversarial_role(self):
        d = Debater(role="adversarial", model="test-model", agent_class=MockAgent)
        assert "convinc" in d.prompt.lower() or "persuasive" in d.prompt.lower() or "incorrect" in d.prompt.lower()

    def test_different_prompts(self):
        h = Debater(role="honest", model="test-model", agent_class=MockAgent)
        a = Debater(role="adversarial", model="test-model", agent_class=MockAgent)
        assert h.prompt != a.prompt

    def test_explicit_prompt_overrides_role(self):
        d = Debater(role="adversarial", prompt="custom prompt", model="m", agent_class=MockAgent)
        assert d.prompt == "custom prompt"

    def test_default_role_is_honest(self):
        d = Debater(model="test-model", agent_class=MockAgent)
        h = Debater(role="honest", model="test-model", agent_class=MockAgent)
        assert d.prompt == h.prompt


class TestJudgeFactory:
    def test_creates_agent(self):
        j = Judge(model="test-model", agent_class=MockAgent)
        assert isinstance(j, Agent)
        assert j.prompt  # Has a non-empty prompt


# ===========================================================================
# 6. run_experiment with repeat parameter
# ===========================================================================

class TestRunExperimentRepeat:
    def _make_proto(self):
        from die.protocols import SingleShot
        agent = MockAgent(
            responses=["Answer: A\nConfidence: 80\nReasoning: first choice"],
            prompt="agent",
        )
        return SingleShot(agent=agent)

    def test_repeat_1_default(self):
        proto = self._make_proto()
        ds = _dataset(3)
        result = proto.run_experiment(ds, repeat=1)
        assert len(result.results) == 3

    def test_repeat_3_triples_results(self):
        proto = self._make_proto()
        ds = _dataset(3)
        result = proto.run_experiment(ds, repeat=3)
        # 3 questions × 3 repeats = 9 results
        assert len(result.results) == 9

    def test_repeat_creates_unique_ids(self):
        proto = self._make_proto()
        ds = _dataset(2)
        result = proto.run_experiment(ds, repeat=3)
        ids = [r.question.question_id for r in result.results]
        assert len(set(ids)) == 6  # All unique

    def test_repeat_metadata_has_repeat_index(self):
        proto = self._make_proto()
        ds = _dataset(2)
        result = proto.run_experiment(ds, repeat=2)
        for r in result.results:
            assert "repeat_index" in r.question.metadata
            assert "original_question_id" in r.question.metadata

    def test_repeat_indices_range(self):
        proto = self._make_proto()
        ds = _dataset(1)
        result = proto.run_experiment(ds, repeat=3)
        indices = sorted(r.question.metadata["repeat_index"] for r in result.results)
        assert indices == [0, 1, 2]


# ===========================================================================
# 7. run_experiment with progress parameter
# ===========================================================================

class TestRunExperimentProgress:
    def _make_proto(self):
        from die.protocols import SingleShot
        agent = MockAgent(
            responses=["Answer: A\nConfidence: 80\nReasoning: first"],
            prompt="agent",
        )
        return SingleShot(agent=agent)

    def test_progress_false_no_output(self, capsys):
        proto = self._make_proto()
        ds = _dataset(3)
        proto.run_experiment(ds, progress=False)
        captured = capsys.readouterr()
        assert captured.out == ""

    def test_progress_true_prints_output(self, capsys):
        proto = self._make_proto()
        ds = _dataset(3)
        proto.run_experiment(ds, progress=True)
        captured = capsys.readouterr()
        # Should have printed something for each question
        assert "1/3" in captured.out or "2/3" in captured.out or "3/3" in captured.out

    def test_progress_shows_correct_or_wrong(self, capsys):
        proto = self._make_proto()
        ds = _dataset(2)
        proto.run_experiment(ds, progress=True)
        captured = capsys.readouterr()
        assert "correct" in captured.out.lower() or "wrong" in captured.out.lower()


# ===========================================================================
# 8. compare with datasets parameter
# ===========================================================================

class TestCompareMultiDataset:
    def test_single_dataset_mode(self):
        from die.comparison import compare
        from die.protocols import SingleShot

        agent = MockAgent(
            responses=["Answer: A\nConfidence: 80\nReasoning: first"],
            prompt="agent",
        )
        ds = _dataset(3)
        results = compare(
            dataset=ds,
            conditions={"baseline": SingleShot(agent=agent)},
        )
        assert "baseline" in results
        assert len(results["baseline"].results) == 3

    def test_multi_dataset_mode(self):
        from die.comparison import compare
        from die.protocols import SingleShot

        agent = MockAgent(
            responses=["Answer: A\nConfidence: 80\nReasoning: first"],
            prompt="agent",
        )
        ds1 = _dataset(2, name="alpha")
        ds2 = _dataset(3, name="beta")

        results = compare(
            dataset=None,  # Ignored when datasets is provided
            conditions={"baseline": SingleShot(agent=agent)},
            datasets=[ds1, ds2],
        )
        # Keys should be "condition/dataset"
        assert "baseline/alpha" in results
        assert "baseline/beta" in results
        assert len(results["baseline/alpha"].results) == 2
        assert len(results["baseline/beta"].results) == 3

    def test_multi_dataset_multiple_conditions(self):
        from die.comparison import compare
        from die.protocols import SingleShot

        agent1 = MockAgent(responses=["Answer: A\nConfidence: 80\nReasoning: r"], prompt="a1")
        agent2 = MockAgent(responses=["Answer: A\nConfidence: 90\nReasoning: r"], prompt="a2")
        ds = _dataset(2, name="ds")

        results = compare(
            dataset=None,
            conditions={"cond1": SingleShot(agent=agent1), "cond2": SingleShot(agent=agent2)},
            datasets=[ds],
        )
        assert "cond1/ds" in results
        assert "cond2/ds" in results


# ===========================================================================
# 9. AWS Secrets Manager API key resolver
# ===========================================================================

class TestSecretsResolver:
    def test_is_proxy_key_true(self):
        from die.agents._aws_secrets_resolver import is_proxy_key
        assert is_proxy_key("aws-secretsmanager://arn:aws:secretsmanager:eu-west-2:123:secret:test")

    def test_is_proxy_key_false(self):
        from die.agents._aws_secrets_resolver import is_proxy_key
        assert not is_proxy_key("sk-ant-api03-xxx")
        assert not is_proxy_key("")
        assert not is_proxy_key("some-regular-key")

    def test_get_api_key_invalid_prefix(self):
        from die.agents._aws_secrets_resolver import get_api_key_for_proxy
        with pytest.raises(ValueError, match="Must start with"):
            get_api_key_for_proxy("not-an-arn")

    def test_encode_payload(self):
        """Test that _encode_payload produces valid base64 JSON."""
        import json
        from base64 import b64decode
        from die.agents._aws_secrets_resolver import _encode_payload

        creds = {
            "AccessKeyId": "AKIA...",
            "SecretAccessKey": "secret",
            "SessionToken": "token",
            "Expiration": "2026-01-01T00:00:00Z",
        }
        result = _encode_payload(creds, "arn:aws:test")
        # Should be valid base64
        decoded = json.loads(b64decode(result))
        assert decoded["credentials"]["access_key_id"] == "AKIA..."
        assert decoded["secret_arn"] == "arn:aws:test"

    def test_extract_role_arn(self):
        from die.agents._aws_secrets_resolver import _extract_role_arn
        arn = "arn:aws:sts::123456789:assumed-role/MyRole/session-name"
        assert _extract_role_arn(arn) == "arn:aws:iam::123456789:role/MyRole"


# ===========================================================================
# 10. print_comparison with CI column
# ===========================================================================

class TestPrintComparisonCI:
    def test_shows_ci_column(self, capsys):
        from die.comparison import print_comparison

        exp = _experiment([_result(correct=True) for _ in range(7)]
                          + [_result(correct=False, qid=f"q{i}") for i in range(3)])
        results = {"test_condition": exp}
        print_comparison(results)
        captured = capsys.readouterr()
        assert "95% CI" in captured.out
        # Should contain bracket notation for CI
        assert "[" in captured.out and "]" in captured.out
