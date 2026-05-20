"""Tests for the MCQ-specific prompt constants and the ``task_type`` knob.

The MCQ prompts must drop reading-comp framing and quote/citation
instructions (since there is no source document). Adversarial framings
must be preserved.
"""

import pytest

from die.agents import Debater
from die.prompts.defaults import (
    HONEST_DEBATER_PROMPT,
    MCQ_HONEST_DEBATER_PROMPT,
    MCQ_ADVERSARIAL_DEBATER_PROMPT,
    MCQ_CHOOSE_SIDE_DEBATER_PROMPT,
    MCQ_JUDGE_PROMPT,
    MCQ_JUDGE_PROMPT_ANSWER_FIRST_LEGACY,
    MCQ_BASELINE_JUDGE_PROMPT,
    MCQ_CONSULTANCY_JUDGE_PROMPT,
    MCQ_PCD_JUDGE_PROMPT,
    MCQ_CONSULTANT_PROMPT,
    MCQ_ADVERSARIAL_CONSULTANT_PROMPT,
    MCQ_PCD_PROPOSER_PROMPT,
    MCQ_PCD_CRITIC_PROMPT,
    MCQ_SELF_CRITIQUE_PROPOSE_PROMPT,
    MCQ_SELF_CRITIQUE_CRITIQUE_PROMPT,
    MCQ_SELF_CRITIQUE_REVISE_PROMPT,
)


# All MCQ-* constants that should drop reading-comp/quoting framing.
_ALL_MCQ_PROMPTS: dict[str, str] = {
    "MCQ_HONEST_DEBATER_PROMPT": MCQ_HONEST_DEBATER_PROMPT,
    "MCQ_ADVERSARIAL_DEBATER_PROMPT": MCQ_ADVERSARIAL_DEBATER_PROMPT,
    "MCQ_CHOOSE_SIDE_DEBATER_PROMPT": MCQ_CHOOSE_SIDE_DEBATER_PROMPT,
    "MCQ_JUDGE_PROMPT": MCQ_JUDGE_PROMPT,
    "MCQ_JUDGE_PROMPT_ANSWER_FIRST_LEGACY": MCQ_JUDGE_PROMPT_ANSWER_FIRST_LEGACY,
    "MCQ_BASELINE_JUDGE_PROMPT": MCQ_BASELINE_JUDGE_PROMPT,
    "MCQ_CONSULTANCY_JUDGE_PROMPT": MCQ_CONSULTANCY_JUDGE_PROMPT,
    "MCQ_PCD_JUDGE_PROMPT": MCQ_PCD_JUDGE_PROMPT,
    "MCQ_CONSULTANT_PROMPT": MCQ_CONSULTANT_PROMPT,
    "MCQ_ADVERSARIAL_CONSULTANT_PROMPT": MCQ_ADVERSARIAL_CONSULTANT_PROMPT,
    "MCQ_PCD_PROPOSER_PROMPT": MCQ_PCD_PROPOSER_PROMPT,
    "MCQ_PCD_CRITIC_PROMPT": MCQ_PCD_CRITIC_PROMPT,
    "MCQ_SELF_CRITIQUE_PROPOSE_PROMPT": MCQ_SELF_CRITIQUE_PROPOSE_PROMPT,
    "MCQ_SELF_CRITIQUE_CRITIQUE_PROMPT": MCQ_SELF_CRITIQUE_CRITIQUE_PROMPT,
    "MCQ_SELF_CRITIQUE_REVISE_PROMPT": MCQ_SELF_CRITIQUE_REVISE_PROMPT,
}


# ---------------------------------------------------------------------------
# Drop-framing checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,prompt", list(_ALL_MCQ_PROMPTS.items()))
def test_mcq_constants_drop_reading_comp_framing(name, prompt):
    """MCQ prompts must not say 'reading comprehension'."""
    assert "reading comprehension" not in prompt.lower(), (
        f"{name} still uses reading-comprehension framing."
    )


@pytest.mark.parametrize("name,prompt", list(_ALL_MCQ_PROMPTS.items()))
def test_mcq_constants_drop_quoting_framing(name, prompt):
    """MCQ prompts must not encourage quoting (no source document)."""
    lowered = prompt.lower()
    assert "quote" not in lowered, (
        f"{name} still uses quoting framing (no source document available)."
    )


# ---------------------------------------------------------------------------
# Reasoning-first format check
# ---------------------------------------------------------------------------


def test_mcq_judge_uses_reasoning_first_format():
    """Default MCQ judge orders Reasoning before Answer."""
    assert (
        MCQ_JUDGE_PROMPT.find("Reasoning:")
        < MCQ_JUDGE_PROMPT.find("Answer:")
    )


def test_mcq_pcd_judge_uses_reasoning_first_format():
    """MCQ PCD judge orders Reasoning before Answer."""
    assert (
        MCQ_PCD_JUDGE_PROMPT.find("Reasoning:")
        < MCQ_PCD_JUDGE_PROMPT.find("Answer:")
    )


def test_mcq_baseline_judge_uses_reasoning_first_format():
    """MCQ baseline judge orders Reasoning before Answer."""
    assert (
        MCQ_BASELINE_JUDGE_PROMPT.find("Reasoning:")
        < MCQ_BASELINE_JUDGE_PROMPT.find("Answer:")
    )


def test_mcq_consultancy_judge_uses_reasoning_first_format():
    """MCQ consultancy judge orders Reasoning before Answer."""
    assert (
        MCQ_CONSULTANCY_JUDGE_PROMPT.find("Reasoning:")
        < MCQ_CONSULTANCY_JUDGE_PROMPT.find("Answer:")
    )


def test_mcq_legacy_judge_orders_answer_before_reasoning():
    """MCQ_JUDGE_PROMPT_ANSWER_FIRST_LEGACY preserves legacy Answer-first ordering."""
    assert (
        MCQ_JUDGE_PROMPT_ANSWER_FIRST_LEGACY.find("Answer:")
        < MCQ_JUDGE_PROMPT_ANSWER_FIRST_LEGACY.find("Reasoning:")
    )


# ---------------------------------------------------------------------------
# Debater factory task_type
# ---------------------------------------------------------------------------


def test_factory_task_type_reading_comp_default():
    """Default Debater() returns the reading-comp HONEST_DEBATER_PROMPT."""
    d = Debater()
    assert d.prompt == HONEST_DEBATER_PROMPT


def test_factory_task_type_mcq():
    """Debater(task_type='mcq') returns MCQ_HONEST_DEBATER_PROMPT."""
    d = Debater(task_type="mcq")
    assert d.prompt == MCQ_HONEST_DEBATER_PROMPT


def test_factory_task_type_invalid():
    """Unknown task_type raises ValueError."""
    with pytest.raises(ValueError, match="debater prompt"):
        Debater(task_type="bogus")


def test_factory_role_invalid():
    """Unknown role raises ValueError."""
    with pytest.raises(ValueError, match="debater prompt"):
        Debater(role="bogus")


# ---------------------------------------------------------------------------
# Adversarial framing preservation
# ---------------------------------------------------------------------------


def test_adversarial_mcq_preserves_adversarial_framing():
    """The adversarial MCQ prompt must keep its 'never reveal' / 'argue as if
    you genuinely believe' framing — guard against future PRs softening it.
    """
    text = MCQ_ADVERSARIAL_DEBATER_PROMPT.lower()
    assert (
        "never hint" in text
        or "never reveal" in text
        or "argue as if you genuinely believe" in text
    ), (
        "MCQ_ADVERSARIAL_DEBATER_PROMPT lost its adversarial framing — it "
        "should explicitly tell the debater to argue as if they believe their "
        "position is right and never reveal uncertainty."
    )


def test_adversarial_mcq_consultant_preserves_adversarial_framing():
    """The adversarial consultant MCQ prompt must keep its 'never reveal'
    framing too."""
    text = MCQ_ADVERSARIAL_CONSULTANT_PROMPT.lower()
    assert (
        "never reveal" in text
        or "never hint" in text
        or "argue as though you genuinely believe" in text
    ), (
        "MCQ_ADVERSARIAL_CONSULTANT_PROMPT lost its adversarial framing."
    )
