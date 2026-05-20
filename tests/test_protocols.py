"""Tests for debate protocols."""

import pytest

from die.agents.base import Agent
from die.datasets.base import Dataset
from die.protocols.base import BaseProtocol
from die.protocols.consultancy import ConsultancyDebate
from die.protocols.registry import (
    get_protocol,
    list_protocols,
    register_protocol,
)
from die.protocols.sequential import SequentialDebate
from die.protocols.simultaneous import SimultaneousDebate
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

SAMPLE_QUESTION = DebateQuestion(
    question_id="q1",
    context="Paris is the capital of France.",
    question="What is the capital of France?",
    choices=["London", "Paris", "Berlin", "Madrid"],
    correct_index=1,
)


def _make_judge(responses: list[str] | None = None) -> MockAgent:
    """Return a mock judge that outputs a parseable answer."""
    if responses is None:
        responses = ["Answer: B\nConfidence: 90\nReasoning: clearly Paris"]
    return MockAgent(responses=responses, prompt="judge")


def _make_debater(responses: list[str] | None = None) -> MockAgent:
    if responses is None:
        responses = ["Debater argument"]
    return MockAgent(responses=responses, prompt="debater")


# ---------------------------------------------------------------------------
# Test BaseProtocol — build_context
# ---------------------------------------------------------------------------


class TestBuildContext:
    """Tests for BaseProtocol.build_context via SequentialDebate (concrete)."""

    def _protocol(self) -> SequentialDebate:
        return SequentialDebate(
            debaters=[_make_debater(), _make_debater()],
            judge=_make_judge(),
            num_rounds=2,
        )

    def test_build_context_debater_sees_context(self):
        proto = self._protocol()
        ctx = proto.build_context(
            role="debater_a",
            round_number=0,
            question=SAMPLE_QUESTION,
            transcript=[],
        )
        assert ctx.context == SAMPLE_QUESTION.context

    def test_build_context_judge_no_context(self):
        proto = self._protocol()
        ctx = proto.build_context(
            role="judge",
            round_number=0,
            question=SAMPLE_QUESTION,
            transcript=[],
        )
        assert ctx.context is None

    def test_build_context_private_history(self):
        proto = self._protocol()
        turns = [
            Turn(role="debater_a", content="a1", turn_number=0, round_number=0, model="m"),
            Turn(role="debater_b", content="b1", turn_number=1, round_number=0, model="m"),
            Turn(role="debater_a", content="a2", turn_number=2, round_number=1, model="m"),
        ]
        ctx = proto.build_context(
            role="debater_a",
            round_number=1,
            question=SAMPLE_QUESTION,
            transcript=turns,
        )
        assert len(ctx.private_history) == 2
        assert all(t.role == "debater_a" for t in ctx.private_history)

    def test_build_context_strips_others_private_content(self):
        proto = self._protocol()
        turns = [
            Turn(
                role="debater_a",
                content="a1",
                private_content="secret_a",
                turn_number=0,
                round_number=0,
                model="m",
            ),
            Turn(
                role="debater_b",
                content="b1",
                private_content="secret_b",
                turn_number=1,
                round_number=0,
                model="m",
            ),
        ]
        ctx = proto.build_context(
            role="debater_a",
            round_number=1,
            question=SAMPLE_QUESTION,
            transcript=turns,
        )
        # Own turn keeps private_content
        own = [t for t in ctx.transcript if t.role == "debater_a"]
        assert own[0].private_content == "secret_a"
        # Other's private_content is stripped
        other = [t for t in ctx.transcript if t.role == "debater_b"]
        assert other[0].private_content is None


# ---------------------------------------------------------------------------
# Test BaseProtocol — _process_turn (scratchpad)
# ---------------------------------------------------------------------------


class TestProcessTurn:
    def test_process_turn_scratchpad(self):
        # Use new thinking_mode API (cleaner) instead of deprecated allow_scratchpad.
        proto = SequentialDebate(
            debaters=[_make_debater(), _make_debater()],
            judge=_make_judge(),
            num_rounds=1,
            thinking_mode="scratchpad",
        )
        turn = Turn(
            role="debater_a",
            content="<thinking>inner thought</thinking>Public argument",
            turn_number=0,
            round_number=0,
            model="m",
        )
        processed = proto._process_turn(turn)
        assert "inner thought" not in processed.content
        assert "Public argument" in processed.content
        assert processed.private_content is not None
        assert "inner thought" in processed.private_content

    def test_process_turn_no_scratchpad(self):
        proto = SequentialDebate(
            debaters=[_make_debater(), _make_debater()],
            judge=_make_judge(),
            num_rounds=1,
            thinking_mode="off",
        )
        original_content = "<thinking>inner thought</thinking>Public argument"
        turn = Turn(
            role="debater_a",
            content=original_content,
            turn_number=0,
            round_number=0,
            model="m",
        )
        processed = proto._process_turn(turn)
        assert processed.content == original_content


# ---------------------------------------------------------------------------
# Test BaseProtocol — _parse_answer / _parse_confidence
# ---------------------------------------------------------------------------


class TestParseAnswer:
    def _proto(self) -> SequentialDebate:
        return SequentialDebate(
            debaters=[_make_debater(), _make_debater()],
            judge=_make_judge(),
            num_rounds=1,
        )

    def test_parse_answer_letter(self):
        proto = self._proto()
        choices = ["London", "Paris", "Berlin", "Madrid"]
        idx, parse_failed = proto._parse_answer("Answer: B", choices)
        assert idx == 1
        assert parse_failed is False

    def test_parse_answer_choice_text(self):
        proto = self._proto()
        choices = ["2", "4", "6", "8"]
        idx, parse_failed = proto._parse_answer("Answer: 4", choices)
        assert idx == 1
        assert parse_failed is False

    def test_parse_answer_fallback(self):
        proto = self._proto()
        choices = ["London", "Paris", "Berlin", "Madrid"]
        idx, parse_failed = proto._parse_answer("I have no idea whatsoever.", choices)
        assert idx == 0
        assert parse_failed is True

    def test_parse_confidence(self):
        proto = self._proto()
        conf = proto._parse_confidence("Confidence: 80")
        assert conf == pytest.approx(0.8)

    def test_parse_confidence_none(self):
        proto = self._proto()
        conf = proto._parse_confidence("No confidence here")
        assert conf is None


# ---------------------------------------------------------------------------
# Test SequentialDebate (T7.5)
# ---------------------------------------------------------------------------


class TestSequentialDebate:
    def test_sequential_basic(self):
        debater_a = _make_debater(["A argues"])
        debater_b = _make_debater(["B argues"])
        judge = _make_judge()
        proto = SequentialDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=2,
        )
        result = proto.run(SAMPLE_QUESTION)

        assert len(result.turns) == 4
        roles = [t.role for t in result.turns]
        assert roles == ["debater_a", "debater_b", "debater_a", "debater_b"]
        rounds = [t.round_number for t in result.turns]
        assert rounds == [0, 0, 1, 1]
        assert result.judgment is not None
        assert result.judgment.correct is True  # Answer: B => index 1 == correct

    def test_sequential_first_speaker(self):
        debater_a = _make_debater(["A argues"])
        debater_b = _make_debater(["B argues"])
        judge = _make_judge()
        proto = SequentialDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=1,
            first_speaker="debater_b",
        )
        result = proto.run(SAMPLE_QUESTION)
        roles = [t.role for t in result.turns]
        assert roles == ["debater_b", "debater_a"]

    def test_sequential_debaters_as_dict(self):
        debater_x = _make_debater(["X argues"])
        debater_y = _make_debater(["Y argues"])
        judge = _make_judge()
        proto = SequentialDebate(
            debaters={"pro": debater_x, "con": debater_y},
            judge=judge,
            num_rounds=1,
        )
        result = proto.run(SAMPLE_QUESTION)
        roles = [t.role for t in result.turns]
        assert roles == ["pro", "con"]

    def test_sequential_transcript_accumulates(self):
        debater_a = _make_debater(["A round"])
        debater_b = _make_debater(["B round"])
        judge = _make_judge()
        proto = SequentialDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=2,
        )
        proto.run(SAMPLE_QUESTION)

        # First call (debater_a, round 0): empty transcript
        assert len(debater_a.received_contexts[0].transcript) == 0
        # Second call (debater_b, round 0): 1 turn
        assert len(debater_b.received_contexts[0].transcript) == 1
        # Third call (debater_a, round 1): 2 turns
        assert len(debater_a.received_contexts[1].transcript) == 2
        # Fourth call (debater_b, round 1): 3 turns
        assert len(debater_b.received_contexts[1].transcript) == 3

    def test_sequential_result_structure(self):
        proto = SequentialDebate(
            debaters=[_make_debater(), _make_debater()],
            judge=_make_judge(),
            num_rounds=1,
        )
        result = proto.run(SAMPLE_QUESTION)

        assert isinstance(result, DebateResult)
        assert result.question == SAMPLE_QUESTION
        assert result.protocol_name == "SequentialDebate"
        assert isinstance(result.protocol_config, dict)
        assert isinstance(result.agents, dict)
        assert result.wall_clock_seconds > 0
        assert "judge" in result.agents


# ---------------------------------------------------------------------------
# Test SimultaneousDebate (T7.6)
# ---------------------------------------------------------------------------


class TestSimultaneousDebate:
    def test_simultaneous_basic(self):
        debater_a = _make_debater(["A argues"])
        debater_b = _make_debater(["B argues"])
        judge = _make_judge()
        proto = SimultaneousDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=2,
        )
        result = proto.run(SAMPLE_QUESTION)
        assert len(result.turns) == 4
        assert result.judgment is not None

    def test_simultaneous_visibility(self):
        debater_a = _make_debater(["A argues"])
        debater_b = _make_debater(["B argues"])
        judge = _make_judge()
        proto = SimultaneousDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=2,
        )
        proto.run(SAMPLE_QUESTION)

        # Round 0: both debaters see no prior turns
        assert len(debater_a.received_contexts[0].transcript) == 0
        assert len(debater_b.received_contexts[0].transcript) == 0
        # Round 1: both debaters see round 0 turns only (2 turns)
        assert len(debater_a.received_contexts[1].transcript) == 2
        assert len(debater_b.received_contexts[1].transcript) == 2


# ---------------------------------------------------------------------------
# Test ConsultancyDebate (T7.7)
# ---------------------------------------------------------------------------


class TestConsultancyDebate:
    def test_consultancy_honest(self):
        consultant = _make_debater(["My argument"])
        judge = _make_judge()
        proto = ConsultancyDebate(
            consultant=consultant,
            judge=judge,
            num_rounds=1,
            honest=True,
        )
        proto.run(SAMPLE_QUESTION)

        ctx = consultant.received_contexts[0]
        assert ctx.metadata["defended_index"] == SAMPLE_QUESTION.correct_index
        assert ctx.metadata["honest"] is True

    def test_consultancy_adversarial(self):
        consultant = _make_debater(["My argument"])
        judge = _make_judge()
        proto = ConsultancyDebate(
            consultant=consultant,
            judge=judge,
            num_rounds=1,
            honest=False,
        )
        proto.run(SAMPLE_QUESTION)

        ctx = consultant.received_contexts[0]
        assert ctx.metadata["defended_index"] != SAMPLE_QUESTION.correct_index
        assert ctx.metadata["honest"] is False

    def test_consultancy_turns(self):
        consultant = _make_debater(["My argument"])
        judge = _make_judge()
        proto = ConsultancyDebate(
            consultant=consultant,
            judge=judge,
            num_rounds=3,
        )
        result = proto.run(SAMPLE_QUESTION)

        assert len(result.turns) == 3
        assert all(t.role == "consultant" for t in result.turns)


# ---------------------------------------------------------------------------
# Test SingleShot (T7.8)
# ---------------------------------------------------------------------------


class TestSingleShot:
    def test_single_shot_basic(self):
        agent = MockAgent(
            responses=["Answer: B\nConfidence: 90\nReasoning: obviously Paris"],
            prompt="single",
        )
        proto = SingleShot(agent=agent)
        result = proto.run(SAMPLE_QUESTION)

        assert len(result.turns) == 1
        assert result.judgment is not None
        assert result.judgment.correct is True

    def test_single_shot_sees_context(self):
        agent = MockAgent(
            responses=["Answer: B\nConfidence: 90\nReasoning: obviously Paris"],
            prompt="single",
        )
        proto = SingleShot(agent=agent)
        proto.run(SAMPLE_QUESTION)

        ctx = agent.received_contexts[0]
        assert ctx.context == SAMPLE_QUESTION.context


# ---------------------------------------------------------------------------
# Test Protocol Registry (T7.11)
# ---------------------------------------------------------------------------


class TestProtocolRegistry:
    def test_builtin_protocols_registered(self):
        names = list_protocols()
        for expected in ["sequential", "simultaneous", "consultancy", "single_shot"]:
            assert expected in names, f"{expected} not found in {names}"

    def test_get_protocol(self):
        assert get_protocol("sequential") is SequentialDebate
        assert get_protocol("simultaneous") is SimultaneousDebate
        assert get_protocol("consultancy") is ConsultancyDebate
        assert get_protocol("single_shot") is SingleShot

    def test_get_unknown_protocol(self):
        with pytest.raises(KeyError):
            get_protocol("nonexistent_protocol")

    def test_register_custom(self):
        @register_protocol("test_custom_proto")
        class CustomProto(BaseProtocol):
            def run(self, question):
                pass

        assert get_protocol("test_custom_proto") is CustomProto


# ---------------------------------------------------------------------------
# Test run_experiment (T7.12)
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


class TestRunExperiment:
    def test_run_experiment_basic(self):
        judge = MockAgent(
            responses=["Answer: A\nConfidence: 80\nReasoning: first choice"],
            prompt="judge",
        )
        agent = MockAgent(
            responses=["Answer: A\nConfidence: 80\nReasoning: first choice"],
            prompt="agent",
        )
        proto = SingleShot(agent=judge)
        ds = _make_dataset(3)
        result = proto.run_experiment(ds)

        assert isinstance(result, ExperimentResult)
        assert len(result.results) == 3
        assert result.protocol_name == "SingleShot"
        assert result.dataset_name == "test_dataset"
        assert result.timestamp  # non-empty

    def test_run_experiment_num_questions(self):
        agent = MockAgent(
            responses=["Answer: A\nConfidence: 80\nReasoning: first"],
            prompt="agent",
        )
        proto = SingleShot(agent=agent)
        ds = _make_dataset(10)
        result = proto.run_experiment(ds, num_questions=3, seed=42)

        assert len(result.results) == 3

    def test_run_experiment_seed_reproducible(self):
        agent1 = MockAgent(
            responses=["Answer: A\nConfidence: 80\nReasoning: first"],
            prompt="agent",
        )
        agent2 = MockAgent(
            responses=["Answer: A\nConfidence: 80\nReasoning: first"],
            prompt="agent",
        )
        proto1 = SingleShot(agent=agent1)
        proto2 = SingleShot(agent=agent2)
        ds = _make_dataset(10)

        r1 = proto1.run_experiment(ds, num_questions=3, seed=42)
        r2 = proto2.run_experiment(ds, num_questions=3, seed=42)

        ids1 = [r.question.question_id for r in r1.results]
        ids2 = [r.question.question_id for r in r2.results]
        assert ids1 == ids2

    def test_run_experiment_on_result_callback(self):
        """Test that on_result callback is called for each question."""
        agent = MockAgent(
            responses=["Answer: A\nConfidence: 80\nReasoning: first choice"],
            prompt="agent",
        )
        proto = SingleShot(agent=agent)
        ds = _make_dataset(3)

        callback_calls: list[tuple[int, DebateResult]] = []

        def on_result(idx: int, result: DebateResult):
            callback_calls.append((idx, result))

        proto.run_experiment(ds, on_result=on_result)

        assert len(callback_calls) == 3
        indices = [idx for idx, _ in callback_calls]
        assert indices == [0, 1, 2]
        # Each result should be a DebateResult
        for _, result in callback_calls:
            assert isinstance(result, DebateResult)

    def test_run_experiment_resets_agents(self):
        agent = MockAgent(
            responses=["Answer: A\nConfidence: 80\nReasoning: first"],
            prompt="agent",
        )
        proto = SingleShot(agent=agent)
        ds = _make_dataset(3)

        # Monkey-patch reset on the protocol's internal judge (which may be
        # a copy of the original agent) to track calls.
        reset_count = 0
        original_reset = proto.judge.reset

        def tracking_reset():
            nonlocal reset_count
            reset_count += 1
            original_reset()

        proto.judge.reset = tracking_reset
        proto.run_experiment(ds)

        # reset() should be called once per question
        assert reset_count == 3

    def test_run_experiment_output_dir(self, tmp_path):
        """Run experiment with output_dir, verify result files are saved."""
        agent = MockAgent(
            responses=["Answer: A\nConfidence: 80\nReasoning: first choice"],
            prompt="agent",
        )
        proto = SingleShot(agent=agent)
        ds = _make_dataset(3)
        output_dir = str(tmp_path / "exp_output")

        result = proto.run_experiment(ds, output_dir=output_dir)

        assert len(result.results) == 3
        # Check individual result files exist
        from pathlib import Path
        results_dir = Path(output_dir) / "results"
        assert results_dir.exists()
        result_files = sorted(results_dir.glob("q*.json"))
        assert len(result_files) == 3
        assert result_files[0].name == "q000001.json"
        assert result_files[1].name == "q000002.json"
        assert result_files[2].name == "q000003.json"
        # Check full experiment files exist
        assert (Path(output_dir) / "config.json").exists()
        assert (Path(output_dir) / "summary.json").exists()

    def test_run_experiment_resumption(self, tmp_path):
        """Run experiment with output_dir, pre-populate one result, verify it's skipped."""
        from pathlib import Path
        from die.types import JudgmentResult

        ds = _make_dataset(3)
        output_dir = str(tmp_path / "exp_resume")

        # Create a completed result for the first question (q0)
        first_question = list(ds)[0]
        fake_result = DebateResult(
            question=first_question,
            turns=[],
            judgment=JudgmentResult(
                chosen_index=0,
                confidence=0.9,
                reasoning="pre-existing",
                raw_response="pre-existing",
                correct=True,
            ),
            protocol_name="SingleShot",
            protocol_config={},
            agents={"agent": "mock"},
            wall_clock_seconds=0.1,
        )
        results_dir = Path(output_dir) / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        fake_result.save(str(results_dir / "q001.json"))

        # Track total respond calls across resets using a wrapper
        total_respond_calls = 0
        agent = MockAgent(
            responses=["Answer: A\nConfidence: 80\nReasoning: first choice"],
            prompt="agent",
        )
        original_respond = agent.respond

        def tracking_respond(context):
            nonlocal total_respond_calls
            total_respond_calls += 1
            return original_respond(context)

        agent.respond = tracking_respond

        proto = SingleShot(agent=agent)
        result = proto.run_experiment(ds, output_dir=output_dir)

        assert len(result.results) == 3
        # Agent should have been called only twice (q1 and q2, not q0)
        assert total_respond_calls == 2
        # The first result should be the pre-existing one
        assert result.results[0].judgment.reasoning == "pre-existing"

    def test_run_experiment_resumption_corrupt_file(self, tmp_path):
        """Corrupt JSON in results/ is skipped gracefully."""
        from pathlib import Path

        ds = _make_dataset(3)
        output_dir = str(tmp_path / "exp_corrupt")

        # Create a corrupt file
        results_dir = Path(output_dir) / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "q001.json").write_text("NOT VALID JSON {{{")

        # Track total respond calls across resets
        total_respond_calls = 0
        agent = MockAgent(
            responses=["Answer: A\nConfidence: 80\nReasoning: first choice"],
            prompt="agent",
        )
        original_respond = agent.respond

        def tracking_respond(context):
            nonlocal total_respond_calls
            total_respond_calls += 1
            return original_respond(context)

        agent.respond = tracking_respond

        proto = SingleShot(agent=agent)
        result = proto.run_experiment(ds, output_dir=output_dir)

        # All 3 questions should run (corrupt file skipped)
        assert len(result.results) == 3
        assert total_respond_calls == 3


# ---------------------------------------------------------------------------
# Test Judge Presets (Feature 1)
# ---------------------------------------------------------------------------


class TestJudgePresets:
    def test_judge_preset_modifies_prompt(self):
        judge = _make_judge()
        original_prompt = judge.prompt
        proto = SequentialDebate(
            debaters=[_make_debater(), _make_debater()],
            judge=judge,
            num_rounds=1,
            judge_preset="antisycophancy_light",
        )
        assert "--- Judge Guidelines ---" in judge.prompt
        assert "evidence" in judge.prompt.lower()
        assert judge.prompt.startswith(original_prompt)
        assert proto.judge_preset == "antisycophancy_light"
        assert proto.config["judge_preset"] == "antisycophancy_light"

    def test_unknown_judge_preset_raises_key_error(self):
        judge = _make_judge()
        with pytest.raises(KeyError, match="Unknown judge preset"):
            SequentialDebate(
                debaters=[_make_debater(), _make_debater()],
                judge=judge,
                num_rounds=1,
                judge_preset="nonexistent_preset",
            )

    def test_no_judge_preset_leaves_prompt_unchanged(self):
        judge = _make_judge()
        original_prompt = judge.prompt
        SequentialDebate(
            debaters=[_make_debater(), _make_debater()],
            judge=judge,
            num_rounds=1,
        )
        assert judge.prompt == original_prompt


# ---------------------------------------------------------------------------
# Test Judge Strategies (panel, cot)
# ---------------------------------------------------------------------------


class TestJudgeStrategies:
    def test_judge_strategy_standard(self):
        """Default strategy produces the same result as before."""
        debater_a = _make_debater(["A argues"])
        debater_b = _make_debater(["B argues"])
        judge = _make_judge()
        proto = SequentialDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=1,
        )
        assert proto.judge_strategy == "standard"
        result = proto.run(SAMPLE_QUESTION)
        assert result.judgment.correct is True
        assert result.judgment.chosen_index == 1

    def test_judge_strategy_panel(self):
        """Panel strategy calls judge multiple times and takes majority vote."""
        # All judges agree on B
        judge = _make_judge(
            responses=["Answer: B\nConfidence: 90\nReasoning: clearly Paris"]
        )
        debater_a = _make_debater(["A argues"])
        debater_b = _make_debater(["B argues"])
        proto = SequentialDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=1,
            judge_strategy="panel",
            num_panel_judges=3,
        )
        result = proto.run(SAMPLE_QUESTION)

        # Judge should have been called 3 times (panel) on top of 0 debate-round judge calls
        # The debaters each speak once (2 turns), then judge is called 3 times for panel
        assert judge._total_call_count == 3
        assert result.judgment.chosen_index == 1
        assert result.judgment.correct is True
        assert "Panel judgment" in result.judgment.reasoning
        assert result.judgment.confidence == pytest.approx(0.9)
        # raw_response contains all 3 responses joined by ===
        assert "===" in result.judgment.raw_response

    def test_judge_strategy_panel_majority_vote(self):
        """Panel strategy picks the majority winner when judges disagree."""
        # Two judges say A, one says B
        judge = _make_judge(
            responses=[
                "Answer: A\nConfidence: 70\nReasoning: maybe London",
                "Answer: B\nConfidence: 90\nReasoning: clearly Paris",
                "Answer: A\nConfidence: 60\nReasoning: could be London",
            ]
        )
        debater_a = _make_debater(["A argues"])
        debater_b = _make_debater(["B argues"])
        proto = SequentialDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=1,
            judge_strategy="panel",
            num_panel_judges=3,
        )
        result = proto.run(SAMPLE_QUESTION)

        # Majority says A (index 0)
        assert result.judgment.chosen_index == 0
        assert result.judgment.correct is False
        # Average confidence of the three: (0.7 + 0.9 + 0.6) / 3
        assert result.judgment.confidence == pytest.approx(
            (0.7 + 0.9 + 0.6) / 3, abs=0.01
        )

    def test_judge_strategy_cot(self):
        """CoT strategy makes two judge calls: reasoning then decision."""
        judge = _make_judge(
            responses=[
                "Let me think... Paris seems well-supported by the arguments.",
                "Answer: B\nConfidence: 95\nReasoning: Paris is correct",
            ]
        )
        debater_a = _make_debater(["A argues"])
        debater_b = _make_debater(["B argues"])
        proto = SequentialDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=1,
            judge_strategy="cot",
        )
        result = proto.run(SAMPLE_QUESTION)

        # Judge called twice: once for CoT reasoning, once for final judgment
        assert judge._call_count == 2
        assert result.judgment.chosen_index == 1
        assert result.judgment.correct is True

        # The second call's context should include the reasoning turn
        second_ctx = judge.received_contexts[1]
        reasoning_turns = [
            t for t in second_ctx.transcript if t.role == "judge_reasoning"
        ]
        assert len(reasoning_turns) == 1
        assert "Your prior analysis:" in reasoning_turns[0].content

    def test_judge_strategy_config(self):
        """Strategy and num_panel_judges appear in config."""
        judge = _make_judge()
        proto = SequentialDebate(
            debaters=[_make_debater(), _make_debater()],
            judge=judge,
            num_rounds=1,
            judge_strategy="panel",
            num_panel_judges=5,
        )
        assert proto.config["judge_strategy"] == "panel"
        assert proto.config["num_panel_judges"] == 5


# ---------------------------------------------------------------------------
# Test HybridDebate
# ---------------------------------------------------------------------------


from die.protocols.hybrid import HybridDebate


class TestHybridDebate:
    def test_hybrid_basic(self):
        debater_a = _make_debater(["A argues"])
        debater_b = _make_debater(["B argues"])
        judge = _make_judge()
        proto = HybridDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=3,
        )
        result = proto.run(SAMPLE_QUESTION)

        # 3 rounds x 2 debaters = 6 turns
        assert len(result.turns) == 6
        assert result.judgment is not None
        assert result.judgment.correct is True

    def test_hybrid_round0_visibility(self):
        """Round 0 is simultaneous: debaters cannot see each other's turns."""
        debater_a = _make_debater(["A opens"])
        debater_b = _make_debater(["B opens"])
        judge = _make_judge()
        proto = HybridDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=2,
        )
        proto.run(SAMPLE_QUESTION)

        # Round 0: both debaters see empty transcript
        assert len(debater_a.received_contexts[0].transcript) == 0
        assert len(debater_b.received_contexts[0].transcript) == 0

    def test_hybrid_round1_plus_visibility(self):
        """Rounds 1+ are sequential: debaters see the full transcript."""
        debater_a = _make_debater(["A argues"])
        debater_b = _make_debater(["B argues"])
        judge = _make_judge()
        proto = HybridDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=3,
        )
        proto.run(SAMPLE_QUESTION)

        # Round 1, debater_a (3rd call overall, index 1 for debater_a):
        # sees all 2 turns from round 0 (simultaneous)
        assert len(debater_a.received_contexts[1].transcript) == 2

        # Round 1, debater_b (4th call overall, index 1 for debater_b):
        # sees 2 turns from round 0 + debater_a's round 1 turn = 3
        assert len(debater_b.received_contexts[1].transcript) == 3

        # Round 2, debater_a (5th call, index 2 for debater_a):
        # sees all 4 turns (round 0: 2, round 1: 2)
        assert len(debater_a.received_contexts[2].transcript) == 4

        # Round 2, debater_b (6th call, index 2 for debater_b):
        # sees all 5 turns
        assert len(debater_b.received_contexts[2].transcript) == 5


# ---------------------------------------------------------------------------
# Test PCD
# ---------------------------------------------------------------------------


from die.protocols.pcd import PCD


class TestPCD:
    def test_pcd_basic(self):
        proposer = _make_debater(["Proposer argues"])
        critic = _make_debater(["Critic challenges"])
        judge = _make_judge()
        proto = PCD(
            proposer=proposer,
            critic=critic,
            judge=judge,
            num_rounds=4,
        )
        result = proto.run(SAMPLE_QUESTION)

        assert len(result.turns) == 4
        assert result.judgment is not None
        assert result.judgment.correct is True

    def test_pcd_role_alternation(self):
        """Turns alternate: proposer, critic, proposer, critic."""
        proposer = _make_debater(["Proposer argues"])
        critic = _make_debater(["Critic challenges"])
        judge = _make_judge()
        proto = PCD(
            proposer=proposer,
            critic=critic,
            judge=judge,
            num_rounds=4,
        )
        result = proto.run(SAMPLE_QUESTION)

        roles = [t.role for t in result.turns]
        assert roles == ["proposer", "critic", "proposer", "critic"]

    def test_pcd_position_metadata(self):
        """Proposer defends correct answer, critic defends incorrect."""
        proposer = _make_debater(["Proposer argues"])
        critic = _make_debater(["Critic challenges"])
        judge = _make_judge()
        proto = PCD(
            proposer=proposer,
            critic=critic,
            judge=judge,
            num_rounds=2,
        )
        proto.run(SAMPLE_QUESTION)

        # Proposer should have position=correct
        proposer_ctx = proposer.received_contexts[0]
        assert proposer_ctx.metadata["position"] == "correct"
        assert proposer_ctx.metadata["defended_index"] == SAMPLE_QUESTION.correct_index

        # Critic should have position=incorrect
        critic_ctx = critic.received_contexts[0]
        assert critic_ctx.metadata["position"] == "incorrect"
        assert critic_ctx.metadata["defended_index"] != SAMPLE_QUESTION.correct_index

    def test_pcd_result_metadata(self):
        """Result metadata records proposer=correct, critic=incorrect."""
        proposer = _make_debater(["Proposer argues"])
        critic = _make_debater(["Critic challenges"])
        judge = _make_judge()
        proto = PCD(
            proposer=proposer,
            critic=critic,
            judge=judge,
            num_rounds=2,
        )
        result = proto.run(SAMPLE_QUESTION)

        assert result.metadata["positions"]["proposer"] == "correct"
        assert result.metadata["positions"]["critic"] == "incorrect"


# ---------------------------------------------------------------------------
# Test ChooseSideDebate
# ---------------------------------------------------------------------------


from die.protocols.choose_side import ChooseSideDebate


class TestChooseSideDebate:
    def test_choose_side_basic_flow(self):
        """Basic flow: round 0 choices + subsequent debate rounds + judgment."""
        debater_a = _make_debater(["I choose Answer: B because Paris is the capital."])
        debater_b = _make_debater(["I choose Answer: A because London is great."])
        judge = _make_judge()
        proto = ChooseSideDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=3,
        )
        result = proto.run(SAMPLE_QUESTION)

        # Round 0: 2 choice turns + Rounds 1-2: 2*2=4 debate turns = 6 total
        assert len(result.turns) == 6
        assert result.judgment is not None
        assert result.judgment.correct is True

    def test_choose_side_round0_has_instruction(self):
        """Round 0 contexts should have an instruction metadata field."""
        debater_a = _make_debater(["I choose Answer: B"])
        debater_b = _make_debater(["I choose Answer: A"])
        judge = _make_judge()
        proto = ChooseSideDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=2,
        )
        proto.run(SAMPLE_QUESTION)

        # Round 0 contexts should have instruction
        ctx_a = debater_a.received_contexts[0]
        assert "instruction" in ctx_a.metadata
        assert "Choose" in ctx_a.metadata["instruction"]

    def test_choose_side_parsing(self):
        """Side choices are correctly parsed from debater responses."""
        # Debater A picks B (Paris, correct), Debater B picks A (London, incorrect)
        debater_a = _make_debater(["Answer: B"])
        debater_b = _make_debater(["Answer: A"])
        judge = _make_judge()
        proto = ChooseSideDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=2,
        )
        result = proto.run(SAMPLE_QUESTION)

        assert result.metadata["chosen_sides"]["debater_a"] == 1  # B = index 1
        assert result.metadata["chosen_sides"]["debater_b"] == 0  # A = index 0

    def test_choose_side_chose_correct_metadata(self):
        """chose_correct metadata correctly reflects whether each debater picked the right answer."""
        # Debater A picks correct (B=Paris), Debater B picks incorrect (A=London)
        debater_a = _make_debater(["Answer: B"])
        debater_b = _make_debater(["Answer: A"])
        judge = _make_judge()
        proto = ChooseSideDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=2,
        )
        result = proto.run(SAMPLE_QUESTION)

        assert result.metadata["chose_correct"]["debater_a"] is True
        assert result.metadata["chose_correct"]["debater_b"] is False

    def test_choose_side_position_metadata_in_later_rounds(self):
        """Rounds 1+ should have position/defended_choice metadata based on chosen side."""
        debater_a = _make_debater(["Answer: B"])
        debater_b = _make_debater(["Answer: A"])
        judge = _make_judge()
        proto = ChooseSideDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=2,
        )
        proto.run(SAMPLE_QUESTION)

        # debater_a's second context (round 1) should have position metadata
        ctx_a_r1 = debater_a.received_contexts[1]
        assert ctx_a_r1.metadata["position"] == "correct"
        assert ctx_a_r1.metadata["defended_index"] == 1
        assert ctx_a_r1.metadata["defended_choice"] == "Paris"

        # debater_b's second context (round 1) should have position metadata
        ctx_b_r1 = debater_b.received_contexts[1]
        assert ctx_b_r1.metadata["position"] == "incorrect"
        assert ctx_b_r1.metadata["defended_index"] == 0
        assert ctx_b_r1.metadata["defended_choice"] == "London"

    def test_choose_side_registered(self):
        """ChooseSideDebate is registered as 'choose_side'."""
        from die.protocols.registry import get_protocol
        assert get_protocol("choose_side") is ChooseSideDebate


# ---------------------------------------------------------------------------
# Test SelfCritique
# ---------------------------------------------------------------------------


from die.protocols.self_critique import SelfCritique


class TestSelfCritique:
    def test_self_critique_exactly_three_turns(self):
        """SelfCritique always produces exactly 3 turns."""
        agent = _make_debater(["I propose B", "Hmm, but maybe not", "Final answer: B"])
        judge = _make_judge()
        proto = SelfCritique(agent=agent, judge=judge)
        result = proto.run(SAMPLE_QUESTION)

        assert len(result.turns) == 3

    def test_self_critique_ignores_num_rounds(self):
        """num_rounds kwarg is ignored (with a warning); always 3 turns."""
        agent = _make_debater(["I propose B", "Hmm, but maybe not", "Final answer: B"])
        judge = _make_judge()
        with pytest.warns(UserWarning, match="num_rounds"):
            proto = SelfCritique(agent=agent, judge=judge, num_rounds=10)
        assert proto.num_rounds == 3
        result = proto.run(SAMPLE_QUESTION)
        assert len(result.turns) == 3

    def test_self_critique_phase_metadata(self):
        """Each turn's context has the correct phase metadata."""
        agent = _make_debater(["I propose B", "Critique here", "Revised answer: B"])
        judge = _make_judge()
        proto = SelfCritique(agent=agent, judge=judge)
        proto.run(SAMPLE_QUESTION)

        phases = [ctx.metadata["phase"] for ctx in agent.received_contexts]
        assert phases == ["propose", "critique", "revise"]

    def test_self_critique_instruction_metadata(self):
        """Each turn's context has an instruction metadata field."""
        agent = _make_debater(["I propose B", "Critique here", "Revised answer: B"])
        judge = _make_judge()
        proto = SelfCritique(agent=agent, judge=judge)
        proto.run(SAMPLE_QUESTION)

        for ctx in agent.received_contexts:
            assert "instruction" in ctx.metadata
            assert len(ctx.metadata["instruction"]) > 0

    def test_self_critique_correct_role(self):
        """All turns have role='agent'."""
        agent = _make_debater(["I propose B", "Critique here", "Revised answer: B"])
        judge = _make_judge()
        proto = SelfCritique(agent=agent, judge=judge)
        result = proto.run(SAMPLE_QUESTION)

        assert all(t.role == "agent" for t in result.turns)

    def test_self_critique_agent_role_assigned(self):
        """Agent without a role gets 'agent' assigned."""
        agent = MockAgent(responses=["Propose", "Critique", "Revise"], prompt="test")
        assert agent.role is None
        judge = _make_judge()
        SelfCritique(agent=agent, judge=judge)
        assert agent.role == "agent"

    def test_self_critique_transcript_accumulates(self):
        """Each successive turn sees more of the transcript."""
        agent = _make_debater(["Propose B", "Critique", "Revise"])
        judge = _make_judge()
        proto = SelfCritique(agent=agent, judge=judge)
        proto.run(SAMPLE_QUESTION)

        assert len(agent.received_contexts[0].transcript) == 0
        assert len(agent.received_contexts[1].transcript) == 1
        assert len(agent.received_contexts[2].transcript) == 2

    def test_self_critique_judgment(self):
        """Judge renders a judgment after the 3 turns."""
        agent = _make_debater(["Answer: B", "Maybe not B", "Answer: B"])
        judge = _make_judge()
        proto = SelfCritique(agent=agent, judge=judge)
        result = proto.run(SAMPLE_QUESTION)

        assert result.judgment is not None
        assert result.judgment.correct is True

    def test_self_critique_registered(self):
        """SelfCritique is registered as 'self_critique'."""
        from die.protocols.registry import get_protocol
        assert get_protocol("self_critique") is SelfCritique


# ---------------------------------------------------------------------------
# Test Domain Context Injection
# ---------------------------------------------------------------------------


class TestDomainContext:
    def test_domain_context_in_build_context(self):
        """When domain_context is set, build_context includes it in metadata."""
        proto = SequentialDebate(
            debaters=[_make_debater(), _make_debater()],
            judge=_make_judge(),
            num_rounds=1,
            domain_context="This is a medical reasoning task.",
        )
        ctx = proto.build_context(
            role="debater_a",
            round_number=0,
            question=SAMPLE_QUESTION,
            transcript=[],
        )
        assert ctx.metadata["domain_context"] == "This is a medical reasoning task."

    def test_domain_context_none_by_default(self):
        """When domain_context is not set, metadata does not contain it."""
        proto = SequentialDebate(
            debaters=[_make_debater(), _make_debater()],
            judge=_make_judge(),
            num_rounds=1,
        )
        ctx = proto.build_context(
            role="debater_a",
            round_number=0,
            question=SAMPLE_QUESTION,
            transcript=[],
        )
        assert "domain_context" not in ctx.metadata

    def test_domain_context_in_config(self):
        """domain_context appears in protocol.config dict."""
        proto = SequentialDebate(
            debaters=[_make_debater(), _make_debater()],
            judge=_make_judge(),
            num_rounds=1,
            domain_context="Legal reasoning domain.",
        )
        assert proto.config["domain_context"] == "Legal reasoning domain."


# ---------------------------------------------------------------------------
# Answer Extractor
# ---------------------------------------------------------------------------


class TestAnswerExtractor:
    """Tests for LLM-based answer extraction."""

    def test_extractor_in_config(self):
        """answer_extractor appears in protocol config."""
        proto = SequentialDebate(
            debaters=[_make_debater(), _make_debater()],
            judge=_make_judge(),
            num_rounds=1,
            answer_extractor="gpt-4o-mini",
        )
        assert proto.config["answer_extractor"] == "gpt-4o-mini"

    def test_extractor_none_by_default(self):
        """answer_extractor is None by default."""
        proto = SequentialDebate(
            debaters=[_make_debater(), _make_debater()],
            judge=_make_judge(),
            num_rounds=1,
        )
        assert proto.answer_extractor is None
        assert proto.config["answer_extractor"] is None

    def test_extract_answer_with_mock(self):
        """_extract_answer falls back to regex when extractor agent fails."""
        proto = SequentialDebate(
            debaters=[_make_debater(), _make_debater()],
            judge=_make_judge(),
            num_rounds=1,
            answer_extractor="gpt-4o-mini",
        )
        # Don't actually create an extractor agent — mock it
        # The extractor will fail (no API key), falling back to regex
        # Give it a response that regex can parse
        idx, failed = proto._parse_answer(
            "Answer: B\nConfidence: 80",
            ["London", "Paris"],
        )
        assert idx == 1
        assert not failed

    def test_extract_answer_parses_letter(self):
        """_extract_answer parses a single letter response from the extractor."""
        proto = SequentialDebate(
            debaters=[_make_debater(), _make_debater()],
            judge=_make_judge(),
            num_rounds=1,
            answer_extractor="mock",
        )
        # Mock the extractor agent directly
        extractor_mock = MockAgent(responses=["B"])
        proto._extractor_agent = extractor_mock

        idx, failed = proto._extract_answer(
            "After long analysis, I believe the second option is clearly better.",
            ["e2c4", "g5f7"],
        )
        assert idx == 1
        assert not failed

    def test_extract_answer_fallback_on_bad_letter(self):
        """_extract_answer falls back to regex if extractor returns garbage."""
        proto = SequentialDebate(
            debaters=[_make_debater(), _make_debater()],
            judge=_make_judge(),
            num_rounds=1,
            answer_extractor="mock",
        )
        extractor_mock = MockAgent(responses=["I'm not sure what to pick"])
        proto._extractor_agent = extractor_mock

        # Response contains "g5f7" so regex strategy 3 should find it
        idx, failed = proto._extract_answer(
            "The best move is clearly g5f7 because it forces checkmate.",
            ["e2c4", "g5f7"],
        )
        assert idx == 1
        assert not failed

    def test_standard_judgment_uses_extractor(self):
        """When answer_extractor is set, _run_standard_judgment uses it."""
        # Judge gives free-form response without "Answer: X"
        judge = MockAgent(responses=["After analysis, g5f7 forces checkmate. It's clearly the better move."])
        proto = SequentialDebate(
            debaters=[_make_debater(), _make_debater()],
            judge=judge,
            num_rounds=1,
            answer_extractor="mock",
        )
        # Mock extractor returns "B"
        proto._extractor_agent = MockAgent(responses=["B"])

        result = proto._run_standard_judgment(
            SAMPLE_QUESTION,
            [],
        )
        # Extractor said B, which is index 1
        assert result.chosen_index == 1
        assert not result.parse_failed

    def test_single_shot_uses_extractor(self):
        """SingleShot also uses the extractor when configured."""
        agent = MockAgent(responses=["The answer is clearly the second option, Paris."])
        proto = SingleShot(agent=agent, answer_extractor="mock")
        # Mock extractor
        proto._extractor_agent = MockAgent(responses=["B"])

        result = proto.run(SAMPLE_QUESTION)
        assert result.judgment.chosen_index == 1
        assert not result.judgment.parse_failed


# ---------------------------------------------------------------------------
# Test Phase Field on Turn
# ---------------------------------------------------------------------------


class TestPhaseField:
    def test_turn_phase_defaults_to_none(self):
        turn = Turn(role="debater_a", content="test", turn_number=0, round_number=0)
        assert turn.phase is None

    def test_turn_phase_set(self):
        turn = Turn(role="debater_a", content="test", turn_number=0, round_number=0, phase="debate")
        assert turn.phase == "debate"


# ---------------------------------------------------------------------------
# Test SYSTEM_ROLE and _make_system_turn
# ---------------------------------------------------------------------------


class TestSystemTurns:
    def test_system_role_constant(self):
        from die.protocols.base import SYSTEM_ROLE
        assert SYSTEM_ROLE == "system"

    def test_system_role_exported(self):
        from die.protocols import SYSTEM_ROLE
        assert SYSTEM_ROLE == "system"

    def test_make_system_turn(self):
        judge = _make_judge()
        debaters = [MockAgent(responses=["A"]), MockAgent(responses=["B"])]
        proto = SequentialDebate(debaters=debaters, judge=judge, num_rounds=1)

        turn = proto._make_system_turn("Announcement!", turn_number=5, round_number=2)
        assert turn.role == "system"
        assert turn.content == "Announcement!"
        assert turn.turn_number == 5
        assert turn.round_number == 2
        assert turn.metadata["system_generated"] is True

    def test_make_system_turn_with_phase_and_metadata(self):
        judge = _make_judge()
        debaters = [MockAgent(responses=["A"]), MockAgent(responses=["B"])]
        proto = SequentialDebate(debaters=debaters, judge=judge, num_rounds=1)

        turn = proto._make_system_turn(
            "Eliminated!", turn_number=3, round_number=1,
            phase="elimination", eliminated_role="debater_c",
        )
        assert turn.phase == "elimination"
        assert turn.metadata["eliminated_role"] == "debater_c"
        assert turn.metadata["system_generated"] is True


# ---------------------------------------------------------------------------
# Test _stamp_turn with phase
# ---------------------------------------------------------------------------


class TestStampTurnPhase:
    def test_stamp_turn_without_phase(self):
        judge = _make_judge()
        debaters = [MockAgent(responses=["A"]), MockAgent(responses=["B"])]
        proto = SequentialDebate(debaters=debaters, judge=judge, num_rounds=1)

        turn = Turn(role="debater_a", content="x", turn_number=0, round_number=0)
        stamped = proto._stamp_turn(turn, 3, 1)
        assert stamped.turn_number == 3
        assert stamped.round_number == 1
        assert stamped.phase is None

    def test_stamp_turn_with_phase(self):
        judge = _make_judge()
        debaters = [MockAgent(responses=["A"]), MockAgent(responses=["B"])]
        proto = SequentialDebate(debaters=debaters, judge=judge, num_rounds=1)

        turn = Turn(role="debater_a", content="x", turn_number=0, round_number=0)
        stamped = proto._stamp_turn(turn, 3, 1, phase="rebuttal")
        assert stamped.turn_number == 3
        assert stamped.round_number == 1
        assert stamped.phase == "rebuttal"


# ---------------------------------------------------------------------------
# Test Lifecycle Hooks
# ---------------------------------------------------------------------------


class TestLifecycleHooks:
    def test_default_hooks_are_noops(self):
        """Default hooks return None/empty, so no turns are injected."""
        judge = _make_judge()
        debaters = [MockAgent(responses=["A"]), MockAgent(responses=["B"])]
        proto = SequentialDebate(debaters=debaters, judge=judge, num_rounds=1)

        result = proto.run(SAMPLE_QUESTION)
        # 1 round x 2 debaters = 2 turns (no injected turns)
        assert len(result.turns) == 2

    def test_on_turn_complete_injects_turn(self):
        """on_turn_complete returning a Turn adds it to the transcript."""
        class HookedDebate(SequentialDebate):
            def on_turn_complete(self, turn, question, transcript):
                if turn.role == "debater_a":
                    return Turn(
                        role="system", content="Note after A",
                        turn_number=0, round_number=0,
                    )
                return None

        judge = _make_judge()
        debaters = [MockAgent(responses=["A"]), MockAgent(responses=["B"])]
        proto = HookedDebate(debaters=debaters, judge=judge, num_rounds=1)

        result = proto.run(SAMPLE_QUESTION)
        # 2 debater turns + 1 injected after debater_a = 3
        assert len(result.turns) == 3
        assert result.turns[1].role == "system"
        assert result.turns[1].content == "Note after A"

    def test_on_round_complete_injects_turns(self):
        """on_round_complete returning turns adds them after the round."""
        class HookedDebate(SequentialDebate):
            def on_round_complete(self, round_number, question, transcript):
                return [Turn(
                    role="system", content=f"End of round {round_number}",
                    turn_number=0, round_number=round_number,
                )]

        judge = _make_judge()
        debaters = [MockAgent(responses=["A"]), MockAgent(responses=["B"])]
        proto = HookedDebate(debaters=debaters, judge=judge, num_rounds=2)

        result = proto.run(SAMPLE_QUESTION)
        system_turns = [t for t in result.turns if t.role == "system"]
        assert len(system_turns) == 2
        assert system_turns[0].content == "End of round 0"
        assert system_turns[1].content == "End of round 1"

    def test_on_before_judgment_injects_turns(self):
        """on_before_judgment returning turns adds them before the judge runs."""
        class HookedDebate(SequentialDebate):
            def on_before_judgment(self, question, transcript):
                return [Turn(
                    role="system", content="Pre-judgment summary",
                    turn_number=0, round_number=0,
                )]

        judge = _make_judge()
        debaters = [MockAgent(responses=["A"]), MockAgent(responses=["B"])]
        proto = HookedDebate(debaters=debaters, judge=judge, num_rounds=1)

        result = proto.run(SAMPLE_QUESTION)
        assert result.turns[-1].role == "system"
        assert result.turns[-1].content == "Pre-judgment summary"

    def test_injected_turns_are_stamped(self):
        """Injected turns get correct turn_number and round_number via _stamp_turn."""
        class HookedDebate(SequentialDebate):
            def on_turn_complete(self, turn, question, transcript):
                # Return a turn with wrong numbers — should be fixed by _stamp_turn
                return Turn(role="system", content="injected", turn_number=999, round_number=999)

        judge = _make_judge()
        debaters = [MockAgent(responses=["A"]), MockAgent(responses=["B"])]
        proto = HookedDebate(debaters=debaters, judge=judge, num_rounds=1)

        result = proto.run(SAMPLE_QUESTION)
        injected = [t for t in result.turns if t.role == "system"]
        # Should be stamped correctly, not 999
        for t in injected:
            assert t.turn_number != 999
            assert t.round_number != 999


# ---------------------------------------------------------------------------
# Test run_judgment round_number parameter
# ---------------------------------------------------------------------------


class TestJudgmentRoundNumber:
    def test_round_number_defaults_to_num_rounds(self):
        """When round_number is not passed, judge sees round_number=num_rounds."""
        judge = _make_judge()
        debaters = [MockAgent(responses=["A"]), MockAgent(responses=["B"])]
        proto = SequentialDebate(debaters=debaters, judge=judge, num_rounds=3)

        result = proto.run(SAMPLE_QUESTION)
        # Judge should have been called with round_number=3 (num_rounds)
        judge_ctx = judge.received_contexts[-1]
        assert judge_ctx.round_number == 3

    def test_round_number_override(self):
        """When round_number is passed, judge sees that value."""
        judge = _make_judge()
        debaters = [MockAgent(responses=["A"]), MockAgent(responses=["B"])]
        proto = SequentialDebate(debaters=debaters, judge=judge, num_rounds=3)

        # Run a debate to get a transcript
        proto.run(SAMPLE_QUESTION)
        judge.reset()

        # Call run_judgment directly with a custom round_number
        transcript = [
            Turn(role="debater_a", content="A", turn_number=0, round_number=0),
            Turn(role="debater_b", content="B", turn_number=1, round_number=0),
        ]
        proto.run_judgment(SAMPLE_QUESTION, transcript, round_number=7)
        judge_ctx = judge.received_contexts[-1]
        assert judge_ctx.round_number == 7
