"""Tests for cost estimation."""

import pytest

from die.agents.base import Agent
from die.costs import (
    MODEL_PRICING,
    TOKEN_ESTIMATES,
    _get_pricing,
    estimate_cost,
    format_cost_estimate,
)
from die.protocols.sequential import SequentialDebate
from die.protocols.single_shot import SingleShot
from die.types import Turn, TurnContext


# ---------------------------------------------------------------------------
# Mock agent with a model attribute
# ---------------------------------------------------------------------------


class MockAgent(Agent):
    """Minimal agent for cost-estimation tests."""

    def __init__(self, model: str = "claude-sonnet-4", **kwargs):
        super().__init__(prompt="test", **kwargs)
        self.model = model

    def respond(self, context: TurnContext) -> Turn:
        return Turn(
            role=context.role,
            content="mock",
            turn_number=0,
            round_number=context.round_number,
        )


# ---------------------------------------------------------------------------
# Price lookup
# ---------------------------------------------------------------------------


class TestGetPricing:
    def test_exact_match(self):
        assert _get_pricing("claude-sonnet-4") == (3.00, 15.00)
        assert _get_pricing("gpt-4o") == (2.50, 10.00)
        assert _get_pricing("o3-mini") == (1.10, 4.40)

    def test_prefix_match(self):
        """A dated model string should match its prefix."""
        assert _get_pricing("claude-sonnet-4-20250514") == (3.00, 15.00)
        assert _get_pricing("claude-opus-4-20250514") == (15.00, 75.00)
        assert _get_pricing("gpt-4o-2024-08-06") == (2.50, 10.00)

    def test_prefix_specificity(self):
        """gpt-4o-mini-xxx should match gpt-4o-mini, not gpt-4o."""
        assert _get_pricing("gpt-4o-mini-2024-07-18") == (0.15, 0.60)

    def test_unknown_model(self):
        assert _get_pricing("some-unknown-model") == (0.0, 0.0)

    def test_claude_4_5_family(self):
        """Anthropic's 4.5 family resolves to current published pricing."""
        assert _get_pricing("claude-haiku-4-5") == (1.00, 5.00)
        assert _get_pricing("claude-sonnet-4-5") == (3.00, 15.00)
        assert _get_pricing("claude-opus-4-5") == (5.00, 25.00)
        # Dated variants resolve via prefix match.
        assert _get_pricing("claude-haiku-4-5-20251001") == (1.00, 5.00)
        assert _get_pricing("claude-sonnet-4-5-20251022") == (3.00, 15.00)


# ---------------------------------------------------------------------------
# estimate_cost — SequentialDebate
# ---------------------------------------------------------------------------


class TestEstimateCostSequential:
    def test_basic_structure(self):
        debaters = [MockAgent(model="claude-sonnet-4"), MockAgent(model="claude-sonnet-4")]
        judge = MockAgent(model="claude-haiku-4")
        protocol = SequentialDebate(debaters=debaters, judge=judge, num_rounds=2)

        est = estimate_cost(protocol, num_questions=10)

        assert "per_role" in est
        assert "total_cost" in est
        assert "total_tokens" in est
        assert "num_questions" in est
        assert "per_question_cost" in est
        assert est["num_questions"] == 10

    def test_roles_present(self):
        debaters = [MockAgent(model="claude-sonnet-4"), MockAgent(model="claude-sonnet-4")]
        judge = MockAgent(model="claude-haiku-4")
        protocol = SequentialDebate(debaters=debaters, judge=judge, num_rounds=3)

        est = estimate_cost(protocol, num_questions=5)

        assert "debater_a" in est["per_role"]
        assert "debater_b" in est["per_role"]
        assert "judge" in est["per_role"]

    def test_token_count(self):
        """Verify token arithmetic for a sequential debate."""
        debaters = [MockAgent(model="claude-sonnet-4"), MockAgent(model="claude-sonnet-4")]
        judge = MockAgent(model="claude-haiku-4")
        num_rounds = 2
        num_questions = 10
        protocol = SequentialDebate(debaters=debaters, judge=judge, num_rounds=num_rounds)

        est = estimate_cost(protocol, num_questions=num_questions)

        # Each debater: num_rounds * num_questions calls
        # Tokens per debater call: 4000 input + 500 output = 4500
        debater_tokens = num_rounds * num_questions * (
            TOKEN_ESTIMATES["debater_input"] + TOKEN_ESTIMATES["debater_output"]
        )
        assert est["per_role"]["debater_a"]["estimated_tokens"] == debater_tokens
        assert est["per_role"]["debater_b"]["estimated_tokens"] == debater_tokens

        # Judge: 1 * num_questions calls
        judge_tokens = num_questions * (
            TOKEN_ESTIMATES["judge_input"] + TOKEN_ESTIMATES["judge_output"]
        )
        assert est["per_role"]["judge"]["estimated_tokens"] == judge_tokens

        assert est["total_tokens"] == 2 * debater_tokens + judge_tokens

    def test_cost_calculation(self):
        """Verify dollar cost for a known setup."""
        debaters = [MockAgent(model="gpt-4o"), MockAgent(model="gpt-4o")]
        judge = MockAgent(model="gpt-4o-mini")
        protocol = SequentialDebate(debaters=debaters, judge=judge, num_rounds=1)

        est = estimate_cost(protocol, num_questions=1)

        # Debater: 1 call, 4000 input tokens, 500 output tokens
        # gpt-4o pricing: $2.50/M input, $10/M output
        debater_cost = (4000 * 2.50 + 500 * 10.00) / 1_000_000
        assert est["per_role"]["debater_a"]["estimated_cost"] == round(debater_cost, 4)

        # Judge: 1 call, 5000 input tokens, 200 output tokens
        # gpt-4o-mini pricing: $0.15/M input, $0.60/M output
        judge_cost = (5000 * 0.15 + 200 * 0.60) / 1_000_000
        assert est["per_role"]["judge"]["estimated_cost"] == round(judge_cost, 4)


# ---------------------------------------------------------------------------
# estimate_cost — SingleShot
# ---------------------------------------------------------------------------


class TestEstimateCostSingleShot:
    def test_single_shot(self):
        agent = MockAgent(model="claude-sonnet-4")
        protocol = SingleShot(agent=agent)

        est = estimate_cost(protocol, num_questions=100)

        # SingleShot has one role: "judge" (the agent doubles as judge).
        assert "judge" in est["per_role"]
        assert len(est["per_role"]) == 1

        # 1 call per question, judge token estimates
        expected_tokens = 100 * (TOKEN_ESTIMATES["judge_input"] + TOKEN_ESTIMATES["judge_output"])
        assert est["per_role"]["judge"]["estimated_tokens"] == expected_tokens

    def test_per_question_cost(self):
        agent = MockAgent(model="claude-sonnet-4")
        protocol = SingleShot(agent=agent)

        est = estimate_cost(protocol, num_questions=50)

        assert est["per_question_cost"] == pytest.approx(
            est["total_cost"] / 50, abs=1e-6
        )


# ---------------------------------------------------------------------------
# Unknown model
# ---------------------------------------------------------------------------


class TestUnknownModel:
    def test_unknown_model_zero_cost_with_note(self):
        agent = MockAgent(model="totally-unknown-model-v9")
        protocol = SingleShot(agent=agent)

        est = estimate_cost(protocol, num_questions=10)

        assert est["per_role"]["judge"]["estimated_cost"] == 0.0
        assert est["total_cost"] == 0.0
        assert "note" in est
        assert "totally-unknown-model-v9" in est["note"]


# ---------------------------------------------------------------------------
# format_cost_estimate
# ---------------------------------------------------------------------------


class TestFormatCostEstimate:
    def test_returns_string(self):
        agent = MockAgent(model="claude-sonnet-4")
        protocol = SingleShot(agent=agent)
        est = estimate_cost(protocol, num_questions=10)

        text = format_cost_estimate(est)

        assert isinstance(text, str)
        assert "Cost Estimate" in text
        assert "TOTAL" in text
        assert "claude-sonnet-4" in text

    def test_note_included_for_unknown(self):
        agent = MockAgent(model="mystery-model")
        protocol = SingleShot(agent=agent)
        est = estimate_cost(protocol, num_questions=1)

        text = format_cost_estimate(est)

        assert "Note:" in text
        assert "mystery-model" in text
