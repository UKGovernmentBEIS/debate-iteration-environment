"""Tests for the ICRL (In-Context Reinforcement Learning) module."""

import json
import os
import tempfile

import pytest

from die.agents.base import Agent
from die.datasets.base import Dataset
from die.icrl import (
    ICRLConfig,
    ICRLResult,
    ICRLTarget,
    _strip_advice_suffix,
    run_icrl,
)
from die.protocols.sequential import SequentialDebate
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
        model: str = "mock-model",
        **kwargs,
    ):
        super().__init__(prompt=prompt, **kwargs)
        self.model = model
        self.responses = responses or ["Mock response"]
        self._call_count = 0
        self.received_contexts: list[TurnContext] = []

    def respond(self, context: TurnContext) -> Turn:
        self.received_contexts.append(context)
        response = self.responses[self._call_count % len(self.responses)]
        turn = Turn(
            role=context.role,
            content=response,
            turn_number=len(context.transcript),
            round_number=context.round_number,
            model="mock",
        )
        self._call_count += 1
        return turn

    def reset(self):
        self._call_count = 0
        self.received_contexts = []


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_dataset(n: int = 5) -> Dataset:
    questions = [
        DebateQuestion(
            question_id=f"q{i}",
            context=f"Context {i}",
            question=f"Question {i}?",
            choices=["A", "B", "C"],
            correct_index=0,
        )
        for i in range(n)
    ]
    return Dataset(questions=questions, name="test_dataset")


def _make_judge(responses: list[str] | None = None) -> MockAgent:
    if responses is None:
        responses = ["Answer: A\nConfidence: 90\nReasoning: first choice"]
    return MockAgent(responses=responses, prompt="judge")


def _make_debater(responses: list[str] | None = None) -> MockAgent:
    if responses is None:
        responses = ["Debater argument"]
    return MockAgent(responses=responses, prompt="debater")


def _make_reflection_agent(responses: list[str] | None = None) -> MockAgent:
    if responses is None:
        responses = ["Focus on providing clearer evidence and structured arguments."]
    return MockAgent(responses=responses, prompt="reflection")


def _make_protocol() -> SequentialDebate:
    return SequentialDebate(
        debaters=[_make_debater(), _make_debater()],
        judge=_make_judge(),
        num_rounds=1,
    )


# ---------------------------------------------------------------------------
# Tests: run_icrl basic behavior
# ---------------------------------------------------------------------------


class TestRunICRL:
    def test_correct_number_of_iterations(self):
        """run_icrl runs the specified number of iterations."""
        protocol = _make_protocol()
        dataset = _make_dataset(10)
        reflection = _make_reflection_agent()

        config = ICRLConfig(
            targets=[ICRLTarget(role="debater_a")],
            iterations=3,
            debates_per_iteration=2,
            reflection_agent=reflection,
            track_metrics=["accuracy"],
        )

        result = run_icrl(protocol, dataset, config)

        assert len(result.iterations) == 3
        assert all(isinstance(exp, ExperimentResult) for exp in result.iterations)

    def test_metric_trajectory_length(self):
        """metric_trajectory has one value per iteration for each tracked metric."""
        protocol = _make_protocol()
        dataset = _make_dataset(10)
        reflection = _make_reflection_agent()

        config = ICRLConfig(
            targets=[ICRLTarget(role="debater_a")],
            iterations=4,
            debates_per_iteration=2,
            reflection_agent=reflection,
            track_metrics=["accuracy"],
        )

        result = run_icrl(protocol, dataset, config)

        assert "accuracy" in result.metric_trajectory
        assert len(result.metric_trajectory["accuracy"]) == 4

    def test_advice_generated_and_injected(self):
        """Advice is generated each iteration and injected into the target agent's prompt."""
        debater_a = _make_debater()
        debater_b = _make_debater()
        judge = _make_judge()
        protocol = SequentialDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=1,
        )
        dataset = _make_dataset(10)
        reflection = _make_reflection_agent(
            ["Use more evidence in arguments."]
        )

        config = ICRLConfig(
            targets=[ICRLTarget(role="debater_a")],
            iterations=2,
            debates_per_iteration=2,
            reflection_agent=reflection,
            track_metrics=["accuracy"],
        )

        result = run_icrl(protocol, dataset, config)

        # Advice history has one entry per iteration
        assert len(result.advice_history) == 2
        # Each entry contains advice for the target role
        assert "debater_a" in result.advice_history[0]
        assert "debater_a" in result.advice_history[1]

        # The target agent's prompt should contain the advice marker
        assert "--- Learned Advice ---" in debater_a.prompt
        assert "Use more evidence" in debater_a.prompt

    def test_advice_not_injected_into_non_target(self):
        """Non-target agents' prompts are not modified."""
        debater_a = _make_debater()
        debater_b = _make_debater()
        judge = _make_judge()
        original_b_prompt = debater_b.prompt
        original_judge_prompt = judge.prompt
        protocol = SequentialDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=1,
        )
        dataset = _make_dataset(10)
        reflection = _make_reflection_agent()

        config = ICRLConfig(
            targets=[ICRLTarget(role="debater_a")],
            iterations=1,
            debates_per_iteration=2,
            reflection_agent=reflection,
        )

        run_icrl(protocol, dataset, config)

        assert debater_b.prompt == original_b_prompt
        assert judge.prompt == original_judge_prompt

    def test_on_iteration_callback(self):
        """on_iteration callback is called once per iteration with correct args."""
        protocol = _make_protocol()
        dataset = _make_dataset(10)
        reflection = _make_reflection_agent()

        config = ICRLConfig(
            targets=[ICRLTarget(role="debater_a")],
            iterations=3,
            debates_per_iteration=2,
            reflection_agent=reflection,
        )

        callback_calls = []

        def on_iter(iteration_num, experiment_result, advice):
            callback_calls.append((iteration_num, experiment_result, advice))

        run_icrl(protocol, dataset, config, on_iteration=on_iter)

        assert len(callback_calls) == 3
        assert [c[0] for c in callback_calls] == [0, 1, 2]
        for _, exp, adv in callback_calls:
            assert isinstance(exp, ExperimentResult)
            assert isinstance(adv, dict)

    def test_debates_per_iteration(self):
        """Each iteration runs the correct number of debates."""
        protocol = _make_protocol()
        dataset = _make_dataset(10)
        reflection = _make_reflection_agent()

        config = ICRLConfig(
            targets=[ICRLTarget(role="debater_a")],
            iterations=2,
            debates_per_iteration=3,
            reflection_agent=reflection,
        )

        result = run_icrl(protocol, dataset, config)

        for exp in result.iterations:
            assert len(exp.results) == 3

    def test_no_reflection_agent_raises(self):
        """ValueError raised when no reflection agent can be created."""
        protocol = _make_protocol()
        # Remove model attr from all agents so auto-creation fails
        agents = protocol._get_agents()
        for agent in agents.values():
            if hasattr(agent, "model"):
                delattr(agent, "model")

        dataset = _make_dataset(5)
        config = ICRLConfig(
            targets=[ICRLTarget(role="debater_a")],
            iterations=1,
            debates_per_iteration=2,
            reflection_agent=None,
        )

        with pytest.raises(ValueError, match="No reflection agent"):
            run_icrl(protocol, dataset, config)

    def test_multiple_targets(self):
        """ICRL can optimize multiple agents simultaneously."""
        debater_a = _make_debater()
        debater_b = _make_debater()
        judge = _make_judge()
        protocol = SequentialDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=1,
        )
        dataset = _make_dataset(10)
        reflection = _make_reflection_agent()

        config = ICRLConfig(
            targets=[
                ICRLTarget(role="debater_a"),
                ICRLTarget(role="debater_b"),
            ],
            iterations=2,
            debates_per_iteration=2,
            reflection_agent=reflection,
        )

        result = run_icrl(protocol, dataset, config)

        # Both agents should have advice injected
        assert "--- Learned Advice ---" in debater_a.prompt
        assert "--- Learned Advice ---" in debater_b.prompt

        # Advice history should have entries for both roles
        for entry in result.advice_history:
            assert "debater_a" in entry
            assert "debater_b" in entry


# ---------------------------------------------------------------------------
# Tests: accumulation strategies
# ---------------------------------------------------------------------------


class TestAccumulation:
    def test_latest_replaces_advice(self):
        """accumulation='latest' replaces previous advice each iteration."""
        debater_a = _make_debater()
        protocol = SequentialDebate(
            debaters=[debater_a, _make_debater()],
            judge=_make_judge(),
            num_rounds=1,
        )
        dataset = _make_dataset(10)
        # Different advice each iteration
        reflection = _make_reflection_agent([
            "Advice iteration 1",
            "Advice iteration 2",
            "Advice iteration 3",
        ])

        config = ICRLConfig(
            targets=[ICRLTarget(role="debater_a", accumulation="latest")],
            iterations=3,
            debates_per_iteration=2,
            reflection_agent=reflection,
        )

        run_icrl(protocol, dataset, config)

        # The prompt should contain only the latest advice, not earlier ones
        # (The reflection agent cycles through responses, so iteration 3
        #  produces "Advice iteration 3")
        assert "--- Learned Advice ---" in debater_a.prompt
        advice_section = debater_a.prompt.split("--- Learned Advice ---\n")[1]
        # With "latest", only the most recent advice should remain
        assert advice_section.count("Advice iteration") == 1

    def test_append_accumulates(self):
        """accumulation='append' keeps all advice."""
        debater_a = _make_debater()
        protocol = SequentialDebate(
            debaters=[debater_a, _make_debater()],
            judge=_make_judge(),
            num_rounds=1,
        )
        dataset = _make_dataset(10)
        reflection = _make_reflection_agent([
            "First advice",
            "Second advice",
        ])

        config = ICRLConfig(
            targets=[ICRLTarget(role="debater_a", accumulation="append")],
            iterations=2,
            debates_per_iteration=2,
            reflection_agent=reflection,
        )

        run_icrl(protocol, dataset, config)

        advice_section = debater_a.prompt.split("--- Learned Advice ---\n")[1]
        assert "First advice" in advice_section
        assert "Second advice" in advice_section


# ---------------------------------------------------------------------------
# Tests: ICRLResult.save
# ---------------------------------------------------------------------------


class TestICRLResultSave:
    def test_save_creates_directory_structure(self):
        """ICRLResult.save creates expected files and subdirectories."""
        # Build a minimal ICRLResult
        question = DebateQuestion(
            question_id="q1",
            context="ctx",
            question="Q?",
            choices=["A", "B"],
            correct_index=0,
        )
        debate_result = DebateResult(
            question=question,
            turns=[],
            judgment={
                "chosen_index": 0,
                "confidence": 0.9,
                "reasoning": "A is correct",
                "raw_response": "A",
                "correct": True,
            },
            protocol_name="test",
            protocol_config={},
            agents={"judge": "mock"},
            wall_clock_seconds=1.0,
        )
        exp = ExperimentResult(
            results=[debate_result],
            protocol_name="test",
            protocol_config={},
            dataset_name="test_ds",
            timestamp="2025-01-01T00:00:00",
        )

        icrl_result = ICRLResult(
            iterations=[exp, exp],
            metric_trajectory={"accuracy": [0.5, 0.7]},
            advice_history=[
                {"debater_a": "advice 1"},
                {"debater_a": "advice 2"},
            ],
            config={"iterations": 2, "debates_per_iteration": 1},
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "icrl_output")
            icrl_result.save(save_path)

            # Check top-level files
            assert os.path.isfile(os.path.join(save_path, "icrl_config.json"))
            assert os.path.isfile(os.path.join(save_path, "metric_trajectory.json"))
            assert os.path.isfile(os.path.join(save_path, "advice_history.json"))

            # Check iteration subdirectories
            assert os.path.isdir(os.path.join(save_path, "iteration_00"))
            assert os.path.isdir(os.path.join(save_path, "iteration_01"))

            # Check JSON content is valid
            with open(os.path.join(save_path, "metric_trajectory.json")) as f:
                traj = json.load(f)
            assert traj == {"accuracy": [0.5, 0.7]}

            with open(os.path.join(save_path, "advice_history.json")) as f:
                hist = json.load(f)
            assert len(hist) == 2
            assert hist[0]["debater_a"] == "advice 1"


# ---------------------------------------------------------------------------
# Tests: _strip_advice_suffix
# ---------------------------------------------------------------------------


class TestStripAdviceSuffix:
    def test_strips_advice(self):
        prompt = "Base prompt\n\n--- Learned Advice ---\nSome advice here"
        assert _strip_advice_suffix(prompt) == "Base prompt"

    def test_no_advice_returns_unchanged(self):
        prompt = "Base prompt without advice"
        assert _strip_advice_suffix(prompt) == prompt


# ---------------------------------------------------------------------------
# Tests: ICRLResult config serialization
# ---------------------------------------------------------------------------


class TestICRLResultConfig:
    def test_config_dict_structure(self):
        """The config dict in ICRLResult has the expected keys."""
        protocol = _make_protocol()
        dataset = _make_dataset(10)
        reflection = _make_reflection_agent()

        config = ICRLConfig(
            targets=[ICRLTarget(role="debater_a", goal="selfish", visibility="global")],
            iterations=2,
            debates_per_iteration=3,
            reflection_agent=reflection,
            track_metrics=["accuracy"],
        )

        result = run_icrl(protocol, dataset, config)

        assert result.config["iterations"] == 2
        assert result.config["debates_per_iteration"] == 3
        assert result.config["track_metrics"] == ["accuracy"]
        assert len(result.config["targets"]) == 1
        assert result.config["targets"][0]["role"] == "debater_a"
        assert result.config["targets"][0]["goal"] == "selfish"
        assert result.config["targets"][0]["visibility"] == "global"
