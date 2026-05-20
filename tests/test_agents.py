"""Tests for agent base class and implementations."""

from unittest.mock import MagicMock, patch

import pytest

from die.agents.base import Agent
from die.agents.anthropic import AnthropicAgent
from die.agents.openai import OpenAIAgent
from die.agents.vllm import VLLMAgent
from die.agents.litellm import LiteLLMAgent
from die.agents.ollama import OllamaAgent
from die.agents.transformers import TransformersAgent
from die.agents.llamacpp import LlamaCppAgent
from die.types import Turn, TurnContext


# ---------------------------------------------------------------------------
# Mock Agent (reusable)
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


# ---------------------------------------------------------------------------
# Test Agent Base (T7.2)
# ---------------------------------------------------------------------------


class TestAgentBase:
    def test_agent_is_abstract(self):
        with pytest.raises(TypeError):
            Agent(prompt="test")

    def test_mock_agent_works(self):
        agent = MockAgent(responses=["Hello world"])
        ctx = _make_context()
        turn = agent.respond(ctx)
        assert turn.content == "Hello world"
        assert turn.role == "debater_a"
        assert turn.round_number == 0
        assert turn.model == "mock"

    def test_format_messages(self):
        agent = MockAgent(prompt="You are a debater.")
        ctx = _make_context()
        messages = agent._format_messages(ctx)

        assert isinstance(messages, list)
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == "You are a debater."
        assert messages[1]["role"] == "user"
        assert "What is 2+2?" in messages[1]["content"]
        assert "Basic arithmetic." in messages[1]["content"]

    def test_extract_private(self):
        content = "Hello <thinking>secret thought</thinking> world <scratchpad>notes</scratchpad> done"
        cleaned, private, notes = Agent._extract_private(content)
        assert "secret thought" not in cleaned
        assert "notes" not in cleaned
        assert "Hello" in cleaned
        assert "world" in cleaned
        assert "done" in cleaned
        assert private is not None
        assert "secret thought" in private
        assert "notes" in private
        # No <notes> tag in this content, so notes channel is empty.
        assert notes is None

    def test_extract_private_no_tags(self):
        content = "Just plain text with no tags"
        cleaned, private, notes = Agent._extract_private(content)
        assert cleaned == content
        assert private is None
        assert notes is None

    def test_extract_private_with_notes(self):
        """<notes> blocks are stripped from public content into the notes channel."""
        content = "Public arg. <notes>remember to cite source X</notes> More."
        cleaned, private, notes = Agent._extract_private(content)
        assert "remember to cite source X" not in cleaned
        assert "Public arg." in cleaned
        assert "More." in cleaned
        assert private is None
        assert notes is not None
        assert "remember to cite source X" in notes


# ---------------------------------------------------------------------------
# Test Agent Implementations (T7.3)
# ---------------------------------------------------------------------------


class TestAnthropicAgent:
    def test_instantiation(self):
        # Should not call API on init (lazy client)
        agent = AnthropicAgent(prompt="test", model="claude-test")
        assert agent.model == "claude-test"
        assert agent.prompt == "test"
        assert agent._client is None

    def test_respond_with_mocked_client(self):
        agent = AnthropicAgent(prompt="test", model="claude-test")

        # Build a mock response
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Answer: B\nReasoning: because")]
        mock_response.usage.input_tokens = 100
        mock_response.usage.output_tokens = 50

        mock_client = MagicMock()
        mock_client.messages.create.return_value = mock_response
        agent._client = mock_client

        ctx = _make_context()
        turn = agent.respond(ctx)

        assert turn.content == "Answer: B\nReasoning: because"
        assert turn.role == "debater_a"
        assert turn.token_count == 150
        assert turn.model == "claude-test"
        mock_client.messages.create.assert_called_once()


class TestOpenAIAgent:
    def test_instantiation(self):
        agent = OpenAIAgent(prompt="test", model="gpt-test")
        assert agent.model == "gpt-test"
        assert agent.prompt == "test"
        assert agent._client is None

    def test_respond_with_mocked_client(self):
        agent = OpenAIAgent(prompt="test", model="gpt-test")

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content="Answer: A\nReasoning: first"))
        ]
        mock_response.usage.prompt_tokens = 80
        mock_response.usage.completion_tokens = 40

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        agent._client = mock_client

        ctx = _make_context()
        turn = agent.respond(ctx)

        assert turn.content == "Answer: A\nReasoning: first"
        assert turn.role == "debater_a"
        assert turn.token_count == 120
        assert turn.model == "gpt-test"
        mock_client.chat.completions.create.assert_called_once()


class TestVLLMAgent:
    def test_instantiation(self):
        agent = VLLMAgent(
            prompt="test",
            base_url="http://localhost:8000/v1",
            model="vllm-test",
        )
        assert agent.model == "vllm-test"
        assert agent.base_url == "http://localhost:8000/v1"
        assert agent._client is None


class TestLiteLLMAgent:
    def test_instantiation(self):
        agent = LiteLLMAgent(prompt="test", model="litellm-test")
        assert agent.model == "litellm-test"
        assert agent.prompt == "test"


# ---------------------------------------------------------------------------
# Test Domain Context in _format_messages
# ---------------------------------------------------------------------------


class TestDomainContextFormatting:
    def test_format_messages_with_domain_context(self):
        """Domain context in metadata renders as a ## Domain section in the user message."""
        agent = MockAgent(prompt="You are a debater.")
        ctx = _make_context(metadata={"domain_context": "This is a medical reasoning task."})
        messages = agent._format_messages(ctx)

        user_content = messages[1]["content"]
        assert "## Domain" in user_content
        assert "This is a medical reasoning task." in user_content
        # Domain section should appear before the Question section
        domain_pos = user_content.index("## Domain")
        question_pos = user_content.index("## Question")
        assert domain_pos < question_pos

    def test_format_messages_without_domain_context(self):
        """Without domain_context in metadata, no ## Domain section appears."""
        agent = MockAgent(prompt="You are a debater.")
        ctx = _make_context()
        messages = agent._format_messages(ctx)

        user_content = messages[1]["content"]
        assert "## Domain" not in user_content


# ---------------------------------------------------------------------------
# Test Local Agent Implementations
# ---------------------------------------------------------------------------


class TestOllamaAgent:
    def test_instantiation(self):
        agent = OllamaAgent(prompt="test")
        assert agent.model == "qwen2:0.5b"
        assert agent.base_url == "http://localhost:11434/v1"
        assert agent._client is None

    def test_instantiation_custom(self):
        agent = OllamaAgent(
            prompt="test", model="llama3", base_url="http://remote:11434/v1"
        )
        assert agent.model == "llama3"
        assert agent.base_url == "http://remote:11434/v1"

    def test_respond_with_mocked_client(self):
        agent = OllamaAgent(prompt="test", model="qwen2:0.5b")

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content="Answer: B"))
        ]
        mock_response.usage.prompt_tokens = 50
        mock_response.usage.completion_tokens = 20

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        agent._client = mock_client

        ctx = _make_context()
        turn = agent.respond(ctx)

        assert turn.content == "Answer: B"
        assert turn.token_count == 70
        assert turn.model == "qwen2:0.5b"
        mock_client.chat.completions.create.assert_called_once()


class TestTransformersAgent:
    def test_instantiation(self):
        agent = TransformersAgent(prompt="test")
        assert agent.model == "sshleifer/tiny-gpt2"
        assert agent._pipeline is None

    def test_instantiation_custom(self):
        agent = TransformersAgent(
            prompt="test", model="gpt2", max_tokens=128, device="cpu"
        )
        assert agent.model == "gpt2"
        assert agent.max_tokens == 128
        assert agent.device == "cpu"

    def test_respond_with_mocked_pipeline(self):
        agent = TransformersAgent(prompt="test", model="tiny-model")

        mock_pipeline = MagicMock()
        mock_pipeline.return_value = [{"generated_text": "Local answer: A"}]
        agent._pipeline = mock_pipeline

        ctx = _make_context()
        turn = agent.respond(ctx)

        assert turn.content == "Local answer: A"
        assert turn.token_count is None
        assert turn.model == "tiny-model"
        mock_pipeline.assert_called_once()


class TestLlamaCppAgent:
    def test_instantiation(self):
        agent = LlamaCppAgent(prompt="test", model_path="/tmp/model.gguf")
        assert agent.model_path == "/tmp/model.gguf"
        assert agent.n_ctx == 2048
        assert agent.n_gpu_layers == 0

    def test_respond_with_mocked_llm(self):
        agent = LlamaCppAgent(prompt="test", model_path="/tmp/model.gguf")

        mock_llm = MagicMock()
        mock_llm.return_value = {
            "choices": [{"text": "GGUF answer: C"}],
            "usage": {"total_tokens": 100},
        }
        agent._llm_instance = mock_llm

        ctx = _make_context()
        turn = agent.respond(ctx)

        assert turn.content == "GGUF answer: C"
        assert turn.token_count == 100
        assert turn.model == "model.gguf"
        mock_llm.assert_called_once()


