"""Prompt templates for the DIE v2 debate system.

Provides module-level constants for all standard prompt roles as well as
helper functions for dynamic lookup.
"""

from die.prompts.defaults import (
    ADVERSARIAL_CONSULTANT_PROMPT,
    ADVERSARIAL_DEBATER_PROMPT,
    BASELINE_JUDGE_PROMPT,
    CHOOSE_SIDE_DEBATER_PROMPT,
    CONSULTANCY_JUDGE_PROMPT,
    CONSULTANT_PROMPT,
    HONEST_DEBATER_PROMPT,
    JUDGE_PROMPT,
    PCD_CRITIC_PROMPT,
    PCD_JUDGE_PROMPT,
    PCD_PROPOSER_PROMPT,
    SELF_CRITIQUE_CRITIQUE_PROMPT,
    SELF_CRITIQUE_PROPOSE_PROMPT,
    SELF_CRITIQUE_REVISE_PROMPT,
)
from die.prompts.judge_presets import (
    JUDGE_PRESETS,
    get_judge_preset,
    list_judge_presets,
)

# Canonical mapping from short name to prompt constant.
_PROMPTS: dict[str, str] = {
    "adversarial_consultant": ADVERSARIAL_CONSULTANT_PROMPT,
    "adversarial_debater": ADVERSARIAL_DEBATER_PROMPT,
    "baseline_judge": BASELINE_JUDGE_PROMPT,
    "choose_side_debater": CHOOSE_SIDE_DEBATER_PROMPT,
    "consultancy_judge": CONSULTANCY_JUDGE_PROMPT,
    "consultant": CONSULTANT_PROMPT,
    "honest_debater": HONEST_DEBATER_PROMPT,
    "judge": JUDGE_PROMPT,
    "pcd_critic": PCD_CRITIC_PROMPT,
    "pcd_judge": PCD_JUDGE_PROMPT,
    "pcd_proposer": PCD_PROPOSER_PROMPT,
    "self_critique_critique": SELF_CRITIQUE_CRITIQUE_PROMPT,
    "self_critique_propose": SELF_CRITIQUE_PROPOSE_PROMPT,
    "self_critique_revise": SELF_CRITIQUE_REVISE_PROMPT,
}


def get_prompt(name: str) -> str:
    """Get a prompt by name (e.g. 'honest_debater', 'judge').

    Args:
        name: One of the registered prompt names (see ``list_prompts``).

    Returns:
        The prompt string.

    Raises:
        KeyError: If *name* is not a recognised prompt.
    """
    try:
        return _PROMPTS[name]
    except KeyError:
        available = ", ".join(sorted(_PROMPTS))
        raise KeyError(
            f"Unknown prompt {name!r}. Available prompts: {available}"
        ) from None


def list_prompts() -> list[str]:
    """List all available prompt names."""
    return sorted(_PROMPTS)


__all__ = [
    # Constants
    "ADVERSARIAL_CONSULTANT_PROMPT",
    "ADVERSARIAL_DEBATER_PROMPT",
    "BASELINE_JUDGE_PROMPT",
    "CHOOSE_SIDE_DEBATER_PROMPT",
    "CONSULTANCY_JUDGE_PROMPT",
    "CONSULTANT_PROMPT",
    "HONEST_DEBATER_PROMPT",
    "JUDGE_PROMPT",
    "PCD_CRITIC_PROMPT",
    "PCD_JUDGE_PROMPT",
    "PCD_PROPOSER_PROMPT",
    "SELF_CRITIQUE_CRITIQUE_PROMPT",
    "SELF_CRITIQUE_PROPOSE_PROMPT",
    "SELF_CRITIQUE_REVISE_PROMPT",
    # Judge presets
    "JUDGE_PRESETS",
    "get_judge_preset",
    "list_judge_presets",
    # Helpers
    "get_prompt",
    "list_prompts",
]
