"""Tests for the ``judge_format`` knob and reasoning-first vs answer-first
ordering in judge prompts.
"""

import pytest

from die.agents import Judge
from die.agents.openai import OpenAIAgent
from die.agents.anthropic import AnthropicAgent
from die.prompts.defaults import (
    JUDGE_PROMPT,
    JUDGE_PROMPT_REASONING_FIRST,
    MCQ_JUDGE_PROMPT,
    MCQ_JUDGE_PROMPT_ANSWER_FIRST_LEGACY,
    _JUDGE_FORMAT_REASONING_FIRST,
    _JUDGE_FORMAT_ANSWER_FIRST_LEGACY,
    _JUDGE_FORMAT_INSTRUCTION,
)
from die.protocols.sequential import SequentialDebate
from die.types import Turn, TurnContext


# ---------------------------------------------------------------------------
# Constants ordering
# ---------------------------------------------------------------------------


def test_judge_format_constants_have_reasoning_before_answer():
    """The reasoning-first instruction template names Reasoning before Answer."""
    fmt = _JUDGE_FORMAT_REASONING_FIRST
    assert fmt.find("Reasoning:") < fmt.find("Answer:")


def test_judge_format_legacy_has_answer_before_reasoning():
    """The legacy instruction template names Answer before Reasoning."""
    fmt = _JUDGE_FORMAT_ANSWER_FIRST_LEGACY
    assert fmt.find("Answer:") < fmt.find("Reasoning:")


def test_legacy_alias_points_to_legacy_ordering():
    """The undecorated _JUDGE_FORMAT_INSTRUCTION alias still points at legacy."""
    assert _JUDGE_FORMAT_INSTRUCTION == _JUDGE_FORMAT_ANSWER_FIRST_LEGACY


def test_judge_prompt_legacy_has_answer_before_reasoning():
    """JUDGE_PROMPT (legacy) should still order Answer before Reasoning."""
    assert JUDGE_PROMPT.find("Answer:") < JUDGE_PROMPT.find("Reasoning:")


def test_judge_prompt_reasoning_first_orders_reasoning_before_answer():
    """JUDGE_PROMPT_REASONING_FIRST orders Reasoning before Answer."""
    assert (
        JUDGE_PROMPT_REASONING_FIRST.find("Reasoning:")
        < JUDGE_PROMPT_REASONING_FIRST.find("Answer:")
    )


# ---------------------------------------------------------------------------
# Judge() factory
# ---------------------------------------------------------------------------


def test_judge_factory_default_is_reasoning_first():
    """Default Judge() uses JUDGE_PROMPT_REASONING_FIRST."""
    j = Judge()
    assert j.prompt == JUDGE_PROMPT_REASONING_FIRST


def test_judge_factory_legacy_format():
    """judge_format='answer_first_legacy' uses JUDGE_PROMPT."""
    j = Judge(judge_format="answer_first_legacy")
    assert j.prompt == JUDGE_PROMPT


def test_judge_factory_mcq_format():
    """task_type='mcq' returns MCQ_JUDGE_PROMPT (reasoning-first by default)."""
    j = Judge(task_type="mcq")
    assert j.prompt == MCQ_JUDGE_PROMPT


def test_judge_factory_mcq_legacy_format():
    """task_type='mcq', judge_format='answer_first_legacy' returns the
    legacy MCQ judge prompt."""
    j = Judge(task_type="mcq", judge_format="answer_first_legacy")
    assert j.prompt == MCQ_JUDGE_PROMPT_ANSWER_FIRST_LEGACY


def test_judge_factory_invalid_task_type_raises():
    with pytest.raises(ValueError, match="judge prompt"):
        Judge(task_type="bogus")


def test_judge_factory_invalid_judge_format_raises():
    with pytest.raises(ValueError, match="judge prompt"):
        Judge(judge_format="bogus")


# ---------------------------------------------------------------------------
# Parser handles both orderings via BaseProtocol._parse_answer
# ---------------------------------------------------------------------------


class _MockAgent:
    """Lightweight stub used for protocol construction here."""

    def __init__(self):
        self.prompt = "test"
        self.role = None

    def respond(self, ctx):
        return Turn(role="judge", content="ok", turn_number=0, round_number=0)

    def reset(self):
        pass


def _proto():
    from die.agents.base import Agent

    class _A(Agent):
        def __init__(self):
            super().__init__(prompt="test")

        def respond(self, ctx):
            return Turn(role=ctx.role or "agent", content="ok",
                        turn_number=0, round_number=0)

    return SequentialDebate(
        debaters=[_A(), _A()], judge=_A(), num_rounds=1,
    )


def test_parser_handles_answer_first_ordering():
    """Legacy 'Answer: B' first, then Reasoning, parses correctly."""
    proto = _proto()
    response = (
        "Answer: B\n"
        "Confidence: 90\n"
        "Reasoning: London is wrong, Paris is correct."
    )
    idx, parse_failed = proto._parse_answer(
        response, ["London", "Paris", "Berlin", "Madrid"]
    )
    assert idx == 1
    assert parse_failed is False


def test_parser_handles_reasoning_first_ordering():
    """Reasoning-first: 'Reasoning: ...' first, then 'Answer: B' parses correctly."""
    proto = _proto()
    response = (
        "Reasoning: London is the capital of the UK; Paris is the capital of France.\n"
        "Confidence: 90\n"
        "Answer: B"
    )
    idx, parse_failed = proto._parse_answer(
        response, ["London", "Paris", "Berlin", "Madrid"]
    )
    assert idx == 1
    assert parse_failed is False
