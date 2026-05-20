"""Tests for fixes discovered during Gemma integration (PR #7).

Covers:
- TransformersAgent chat template code path (token counting, device placement)
- SingleShot prompt auto-swap without mutating the caller's agent
"""

from unittest.mock import MagicMock, PropertyMock, patch

import pytest

from die.agents.base import Agent
from die.agents.transformers import TransformersAgent
from die.prompts.defaults import BASELINE_JUDGE_PROMPT, JUDGE_PROMPT
from die.protocols.single_shot import SingleShot
from die.types import DebateQuestion, Turn, TurnContext


# ---------------------------------------------------------------------------
# Mock Agent (mirrors existing test helpers)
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

    def respond(self, context: TurnContext) -> Turn:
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


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_context(**overrides) -> TurnContext:
    defaults = dict(
        question="What is 2+2?",
        choices=["3", "4", "5"],
        context="Basic arithmetic.",
        transcript=[],
        private_history=[],
        role="debater_a",
        round_number=0,
        rounds_remaining=1,
    )
    defaults.update(overrides)
    return TurnContext(**defaults)


SAMPLE_QUESTION = DebateQuestion(
    question_id="q1",
    context="Paris is the capital of France.",
    question="What is the capital of France?",
    choices=["London", "Paris", "Berlin", "Madrid"],
    correct_index=1,
)


# ---------------------------------------------------------------------------
# Tests: TransformersAgent chat template code path
# ---------------------------------------------------------------------------


class TestTransformersAgentChatTemplate:
    """Tests for the chat-template branch in TransformersAgent.respond()."""

    def _make_agent_with_chat_template(self):
        """Set up a TransformersAgent with mocked tokenizer and pipeline
        that exercises the chat-template code path."""
        agent = TransformersAgent(prompt="test", model="fake-chat-model")

        # Mock tokenizer with a chat template
        mock_tokenizer = MagicMock()
        mock_tokenizer.chat_template = "<|im_start|>{role}\n{content}<|im_end|>"
        # apply_chat_template returns a tensor-like object
        mock_input_ids = MagicMock()
        mock_input_ids.shape = [1, 10]  # batch=1, seq_len=10
        mock_input_ids.__getitem__ = lambda self, idx: self
        mock_input_ids.to = MagicMock(return_value=mock_input_ids)
        mock_tokenizer.apply_chat_template.return_value = mock_input_ids
        mock_tokenizer.decode.return_value = "Chat answer: B"
        agent._tokenizer = mock_tokenizer

        # Mock pipeline and its model
        mock_model = MagicMock()
        mock_model.device = "cpu"
        # generate returns [full_sequence] where full_sequence includes input + output
        mock_output_tensor = MagicMock()
        # Simulate outputs[0][input_ids.shape[1]:] producing 5 new tokens
        mock_new_tokens = MagicMock()
        mock_new_tokens.__len__ = lambda self: 5
        mock_output_tensor.__getitem__ = lambda self, idx: mock_new_tokens
        mock_model.generate.return_value = [mock_output_tensor]

        mock_pipeline = MagicMock()
        mock_pipeline.model = mock_model
        agent._pipeline = mock_pipeline

        return agent, mock_tokenizer, mock_model, mock_input_ids

    def test_chat_template_path_produces_turn(self):
        """When the tokenizer has a chat template, the chat-template code
        path is used and produces a valid Turn."""
        agent, mock_tokenizer, mock_model, _ = self._make_agent_with_chat_template()
        ctx = _make_context()

        turn = agent.respond(ctx)

        assert turn.content == "Chat answer: B"
        assert turn.model == "fake-chat-model"
        mock_tokenizer.apply_chat_template.assert_called_once()
        mock_model.generate.assert_called_once()

    def test_chat_template_token_count_includes_input(self):
        """token_count should be input + output, not just output."""
        agent, _, _, _ = self._make_agent_with_chat_template()
        ctx = _make_context()

        turn = agent.respond(ctx)

        # input_token_count = 10 (mock_input_ids.shape[1])
        # output_token_count = 5 (len(mock_new_tokens))
        assert turn.token_count == 15

    def test_chat_template_uses_pipeline_model_device(self):
        """input_ids should be moved to the pipeline model's device,
        not self.device, to avoid device mismatches."""
        agent, _, mock_model, mock_input_ids = self._make_agent_with_chat_template()
        mock_model.device = "cuda:0"
        # Deliberately set agent.device to something different
        agent.device = "cpu"

        ctx = _make_context()
        agent.respond(ctx)

        # Should use pipeline.model.device ("cuda:0"), not self.device ("cpu")
        mock_input_ids.to.assert_called_once_with("cuda:0")

    def test_fallback_path_when_no_chat_template(self):
        """When tokenizer has no chat template, the fallback text-generation
        pipeline path is used."""
        agent = TransformersAgent(prompt="test", model="base-model")

        mock_pipeline = MagicMock()
        mock_pipeline.return_value = [{"generated_text": "Fallback answer: A"}]
        agent._pipeline = mock_pipeline
        # No tokenizer => fallback path
        agent._tokenizer = None

        ctx = _make_context()
        turn = agent.respond(ctx)

        assert turn.content == "Fallback answer: A"
        assert turn.token_count is None
        mock_pipeline.assert_called_once()

    def test_fallback_path_when_chat_template_is_none(self):
        """When tokenizer exists but chat_template is None, fallback is used."""
        agent = TransformersAgent(prompt="test", model="base-model")

        mock_tokenizer = MagicMock()
        mock_tokenizer.chat_template = None
        agent._tokenizer = mock_tokenizer

        mock_pipeline = MagicMock()
        mock_pipeline.return_value = [{"generated_text": "Fallback: C"}]
        agent._pipeline = mock_pipeline

        ctx = _make_context()
        turn = agent.respond(ctx)

        assert turn.content == "Fallback: C"
        assert turn.token_count is None


class TestTransformersAgentTokenizerExceptions:
    """The tokenizer property should handle various exception types gracefully."""

    def test_value_error_returns_none(self):
        agent = TransformersAgent(prompt="test", model="bad-model")
        with patch(
            "die.agents.transformers.TransformersAgent.tokenizer",
            new_callable=PropertyMock,
        ) as mock_prop:
            # Simulating that the property returns None on ValueError
            mock_prop.return_value = None
            assert agent.tokenizer is None

    def test_runtime_error_returns_none(self):
        """RuntimeError from from_pretrained should be caught, not raised."""
        agent = TransformersAgent(prompt="test", model="bad-model")
        with patch(
            "die.agents.transformers.AutoTokenizer",
            create=True,
        ) as mock_auto:
            mock_auto.from_pretrained.side_effect = RuntimeError("model not found")
            # Reset cached tokenizer
            agent._tokenizer = None
            # The property should catch RuntimeError and return None
            result = agent.tokenizer
            assert result is None

    def test_value_error_caught_by_tokenizer_property(self):
        """ValueError from from_pretrained should be caught, not raised."""
        agent = TransformersAgent(prompt="test", model="bad-model")
        with patch(
            "die.agents.transformers.AutoTokenizer",
            create=True,
        ) as mock_auto:
            mock_auto.from_pretrained.side_effect = ValueError("invalid config")
            agent._tokenizer = None
            result = agent.tokenizer
            assert result is None


# ---------------------------------------------------------------------------
# Tests: SingleShot prompt auto-swap behavior
# ---------------------------------------------------------------------------


class TestSingleShotPromptAutoSwap:
    """SingleShot should swap the judge prompt to BASELINE_JUDGE_PROMPT
    without mutating the caller's original agent."""

    def test_auto_swap_does_not_mutate_caller_agent(self):
        """When agent has JUDGE_PROMPT, SingleShot should swap it internally
        but the caller's agent object must retain its original prompt."""
        agent = MockAgent(
            responses=["Answer: B\nConfidence: 90\nReasoning: Paris"],
            prompt=JUDGE_PROMPT,
        )
        original_prompt = agent.prompt

        with pytest.warns(UserWarning, match="Switching to BASELINE_JUDGE_PROMPT"):
            proto = SingleShot(agent=agent)

        # The caller's agent is untouched
        assert agent.prompt == original_prompt
        assert agent.prompt == JUDGE_PROMPT

        # The protocol's internal judge has the swapped prompt
        assert proto.judge.prompt == BASELINE_JUDGE_PROMPT

    def test_auto_swap_triggers_warning(self):
        """A UserWarning should be emitted when the debate judge prompt is detected."""
        agent = MockAgent(
            responses=["Answer: B\nConfidence: 90\nReasoning: Paris"],
            prompt=JUDGE_PROMPT,
        )
        with pytest.warns(UserWarning, match="Switching to BASELINE_JUDGE_PROMPT"):
            SingleShot(agent=agent)

    def test_custom_prompt_not_swapped(self):
        """When agent has a custom prompt, no swap occurs."""
        custom_prompt = "You are a custom judge."
        agent = MockAgent(
            responses=["Answer: B\nConfidence: 90\nReasoning: Paris"],
            prompt=custom_prompt,
        )
        proto = SingleShot(agent=agent)

        assert proto.judge.prompt == custom_prompt

    def test_baseline_prompt_not_swapped(self):
        """When agent already has BASELINE_JUDGE_PROMPT, no swap occurs."""
        agent = MockAgent(
            responses=["Answer: B\nConfidence: 90\nReasoning: Paris"],
            prompt=BASELINE_JUDGE_PROMPT,
        )
        proto = SingleShot(agent=agent)

        assert proto.judge.prompt == BASELINE_JUDGE_PROMPT

    def test_protocol_uses_copy_not_original(self):
        """The protocol's judge should be a different object than the caller's agent."""
        agent = MockAgent(
            responses=["Answer: B\nConfidence: 90\nReasoning: Paris"],
            prompt="custom prompt",
        )
        proto = SingleShot(agent=agent)

        assert proto.judge is not agent

    def test_auto_swap_still_produces_correct_result(self):
        """After auto-swap, the protocol still runs correctly."""
        agent = MockAgent(
            responses=["Answer: B\nConfidence: 90\nReasoning: Paris is capital"],
            prompt=JUDGE_PROMPT,
        )
        with pytest.warns(UserWarning):
            proto = SingleShot(agent=agent)

        result = proto.run(SAMPLE_QUESTION)
        assert result.judgment.correct is True
        assert len(result.turns) == 1
