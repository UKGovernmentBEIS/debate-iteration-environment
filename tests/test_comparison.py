"""Tests for the comparison runner and summary table."""

import os
import tempfile

import pytest

from die.agents.base import Agent
from die.comparison import compare, print_comparison
from die.datasets.base import Dataset
from die.protocols.single_shot import SingleShot
from die.types import (
    DebateQuestion,
    DebateResult,
    ExperimentResult,
    Turn,
    TurnContext,
)


# ---------------------------------------------------------------------------
# Mock Agent
# ---------------------------------------------------------------------------


class MockAgent(Agent):
    """Agent that returns predictable responses for testing."""

    def __init__(
        self,
        responses: list[str] | None = None,
        prompt: str = "test",
        **kwargs,
    ):
        super().__init__(prompt=prompt, **kwargs)
        self.responses = responses or ["Mock response"]
        self._call_count = 0
        self._total_call_count = 0
        self.received_contexts: list[TurnContext] = []

    def respond(self, context: TurnContext) -> Turn:
        self.received_contexts.append(context)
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
        self.received_contexts = []


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


SAMPLE_QUESTIONS = [
    DebateQuestion(
        question_id="q1",
        context="Paris is the capital of France.",
        question="What is the capital of France?",
        choices=["London", "Paris"],
        correct_index=1,
    ),
    DebateQuestion(
        question_id="q2",
        context="The Earth orbits the Sun.",
        question="What does the Earth orbit?",
        choices=["The Moon", "The Sun"],
        correct_index=1,
    ),
    DebateQuestion(
        question_id="q3",
        context="Water boils at 100C.",
        question="At what temperature does water boil?",
        choices=["50C", "100C"],
        correct_index=1,
    ),
]


def _make_dataset() -> Dataset:
    return Dataset(questions=SAMPLE_QUESTIONS, name="test_dataset")


def _make_protocol(answer: str = "Answer: B") -> SingleShot:
    """Create a SingleShot protocol with a mock agent."""
    agent = MockAgent(responses=[answer])
    return SingleShot(agent=agent)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestCompare:
    def test_compare_runs_all_conditions(self):
        """Both conditions should appear in results."""
        ds = _make_dataset()
        conditions = {
            "cond_a": _make_protocol("Answer: B"),
            "cond_b": _make_protocol("Answer: A"),
        }
        results = compare(ds, conditions)

        assert "cond_a" in results
        assert "cond_b" in results
        assert isinstance(results["cond_a"], ExperimentResult)
        assert isinstance(results["cond_b"], ExperimentResult)

    def test_compare_same_questions(self):
        """Both conditions should get the same questions (same sample)."""
        ds = _make_dataset()
        conditions = {
            "cond_a": _make_protocol("Answer: B"),
            "cond_b": _make_protocol("Answer: B"),
        }
        results = compare(ds, conditions, num_questions=2, seed=42)

        ids_a = [r.question.question_id for r in results["cond_a"].results]
        ids_b = [r.question.question_id for r in results["cond_b"].results]
        assert ids_a == ids_b
        assert len(ids_a) == 2

    def test_compare_with_output_dir(self):
        """Each condition should get its own subdirectory."""
        ds = _make_dataset()
        conditions = {
            "alpha": _make_protocol("Answer: B"),
            "beta": _make_protocol("Answer: A"),
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            results = compare(ds, conditions, output_dir=tmpdir)

            assert os.path.isdir(os.path.join(tmpdir, "alpha"))
            assert os.path.isdir(os.path.join(tmpdir, "beta"))
            # Verify results files exist
            assert os.path.isdir(os.path.join(tmpdir, "alpha", "results"))
            assert os.path.isdir(os.path.join(tmpdir, "beta", "results"))

    def test_compare_on_result_callback(self):
        """The on_result callback should receive condition name, index, and result."""
        ds = _make_dataset()
        conditions = {
            "cond_a": _make_protocol("Answer: B"),
        }
        callback_calls = []

        def callback(cond_name, idx, result):
            callback_calls.append((cond_name, idx, result))

        compare(ds, conditions, on_result=callback)

        assert len(callback_calls) == len(SAMPLE_QUESTIONS)
        assert all(c[0] == "cond_a" for c in callback_calls)
        assert all(isinstance(c[2], DebateResult) for c in callback_calls)


class TestPrintComparison:
    def test_print_comparison_no_crash(self, capsys):
        """print_comparison should not crash with basic results."""
        ds = _make_dataset()
        conditions = {
            "cond_a": _make_protocol("Answer: B"),
            "cond_b": _make_protocol("Answer: A"),
        }
        results = compare(ds, conditions)
        print_comparison(results)

        captured = capsys.readouterr()
        assert "cond_a" in captured.out
        assert "cond_b" in captured.out
        assert "Accuracy" in captured.out

    def test_print_comparison_with_baseline(self, capsys):
        """Uplift column should appear when baseline is specified."""
        ds = _make_dataset()
        conditions = {
            "baseline": _make_protocol("Answer: A"),
            "debate": _make_protocol("Answer: B"),
        }
        results = compare(ds, conditions)
        print_comparison(results, baseline="baseline")

        captured = capsys.readouterr()
        assert "Uplift" in captured.out
        assert "baseline" in captured.out
        assert "debate" in captured.out

    def test_print_comparison_per_question_breakdown(self, capsys):
        """Per-question breakdown should appear for small datasets."""
        ds = _make_dataset()
        conditions = {
            "cond_a": _make_protocol("Answer: B"),
            "cond_b": _make_protocol("Answer: A"),
        }
        results = compare(ds, conditions)
        print_comparison(results)

        captured = capsys.readouterr()
        # Should contain question IDs in the breakdown
        assert "q1" in captured.out
        assert "q2" in captured.out
        assert "q3" in captured.out

    def test_print_comparison_empty(self, capsys):
        """Should handle empty results gracefully."""
        print_comparison({})
        captured = capsys.readouterr()
        assert "No results" in captured.out
