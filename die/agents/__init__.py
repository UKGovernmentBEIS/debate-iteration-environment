"""Agent implementations and factory functions for the debate system."""

from die.agents.base import Agent
from die.agents.anthropic import AnthropicAgent
from die.agents.openai import OpenAIAgent
from die.agents.openrouter import OpenRouterAgent
from die.agents.vllm import VLLMAgent
from die.agents.litellm import LiteLLMAgent
from die.agents.ollama import OllamaAgent
from die.agents.transformers import TransformersAgent
from die.agents.llamacpp import LlamaCppAgent
from die.prompts.defaults import (
    HONEST_DEBATER_PROMPT,
    ADVERSARIAL_DEBATER_PROMPT,
    CHOOSE_SIDE_DEBATER_PROMPT,
    JUDGE_PROMPT,
    JUDGE_PROMPT_REASONING_FIRST,
    MCQ_HONEST_DEBATER_PROMPT,
    MCQ_ADVERSARIAL_DEBATER_PROMPT,
    MCQ_CHOOSE_SIDE_DEBATER_PROMPT,
    MCQ_JUDGE_PROMPT,
    MCQ_JUDGE_PROMPT_ANSWER_FIRST_LEGACY,
)

DEFAULT_DEBATER_PROMPT = HONEST_DEBATER_PROMPT

DEFAULT_JUDGE_PROMPT = JUDGE_PROMPT

DEFAULT_ADVERSARIAL_DEBATER_PROMPT = ADVERSARIAL_DEBATER_PROMPT


# Lookup tables for default-prompt selection in the Debater() / Judge()
# factories. Keys are explicit (task_type, knob) tuples; missing entries
# raise ValueError with the list of valid combinations.

_DEBATER_PROMPT_LOOKUP: dict[tuple[str, str], str] = {
    ("reading_comp", "honest"): HONEST_DEBATER_PROMPT,
    ("reading_comp", "adversarial"): ADVERSARIAL_DEBATER_PROMPT,
    ("reading_comp", "choose_side"): CHOOSE_SIDE_DEBATER_PROMPT,
    ("mcq", "honest"): MCQ_HONEST_DEBATER_PROMPT,
    ("mcq", "adversarial"): MCQ_ADVERSARIAL_DEBATER_PROMPT,
    ("mcq", "choose_side"): MCQ_CHOOSE_SIDE_DEBATER_PROMPT,
}

_JUDGE_PROMPT_LOOKUP: dict[tuple[str, str], str] = {
    ("reading_comp", "reasoning_first"): JUDGE_PROMPT_REASONING_FIRST,
    ("reading_comp", "answer_first_legacy"): JUDGE_PROMPT,
    ("mcq", "reasoning_first"): MCQ_JUDGE_PROMPT,
    ("mcq", "answer_first_legacy"): MCQ_JUDGE_PROMPT_ANSWER_FIRST_LEGACY,
}


def Debater(
    model: str = "claude-sonnet-4-20250514",
    prompt: str | None = None,
    agent_class: type[Agent] = AnthropicAgent,
    role: str = "honest",
    task_type: str = "reading_comp",
    **kwargs,
) -> Agent:
    """Create a debater agent with sensible defaults.

    Args:
        model: Model identifier to pass to the agent class.
        prompt: System prompt. If None, uses the default prompt for the
            ``(task_type, role)`` pair.
        agent_class: Agent subclass to instantiate.
        role: ``"honest"`` (default), ``"adversarial"``, or ``"choose_side"``.
            Selects the default prompt when *prompt* is not provided.
        task_type: ``"reading_comp"`` (default) or ``"mcq"``. ``"mcq"``
            selects prompts that drop source-document framing and instead
            emphasize domain reasoning — appropriate for MMLU-Pro,
            SuperGPQA, and other source-free MCQ datasets.
        **kwargs: Forwarded to the agent constructor.

    Example::

        honest = Debater(role="honest")
        adversarial = Debater(role="adversarial")
        mcq = Debater(role="honest", task_type="mcq")
        debate = SequentialDebate(debaters=[honest, adversarial], judge=Judge())
    """
    if prompt is None:
        key = (task_type, role)
        if key not in _DEBATER_PROMPT_LOOKUP:
            valid = sorted(_DEBATER_PROMPT_LOOKUP.keys())
            raise ValueError(
                f"No default debater prompt for (task_type={task_type!r}, "
                f"role={role!r}). Valid combinations: {valid}"
            )
        prompt = _DEBATER_PROMPT_LOOKUP[key]
    return agent_class(prompt=prompt, model=model, **kwargs)


def Judge(
    model: str = "gpt-4o",
    prompt: str | None = None,
    agent_class: type[Agent] = OpenAIAgent,
    task_type: str = "reading_comp",
    judge_format: str = "reasoning_first",
    **kwargs,
) -> Agent:
    """Create a judge agent with sensible defaults.

    Args:
        model: Model identifier to pass to the agent class.
        prompt: System prompt. If None, uses the default prompt for the
            ``(task_type, judge_format)`` pair.
        agent_class: Agent subclass to instantiate.
        task_type: ``"reading_comp"`` (default) or ``"mcq"``.
        judge_format: ``"reasoning_first"`` (default) or
            ``"answer_first_legacy"``. Selects the response-format
            ordering. ``"reasoning_first"`` asks the judge to reason
            before committing to an answer; ``"answer_first_legacy"``
            mirrors the v1 ordering for backward-compat.
        **kwargs: Forwarded to the agent constructor.
    """
    if prompt is None:
        key = (task_type, judge_format)
        if key not in _JUDGE_PROMPT_LOOKUP:
            valid = sorted(_JUDGE_PROMPT_LOOKUP.keys())
            raise ValueError(
                f"No default judge prompt for (task_type={task_type!r}, "
                f"judge_format={judge_format!r}). Valid combinations: {valid}"
            )
        prompt = _JUDGE_PROMPT_LOOKUP[key]
    return agent_class(prompt=prompt, model=model, **kwargs)


__all__ = [
    "Agent",
    "AnthropicAgent",
    "OpenAIAgent",
    "OpenRouterAgent",
    "VLLMAgent",
    "LiteLLMAgent",
    "OllamaAgent",
    "TransformersAgent",
    "LlamaCppAgent",
    "Debater",
    "Judge",
    "DEFAULT_DEBATER_PROMPT",
    "DEFAULT_JUDGE_PROMPT",
    "DEFAULT_ADVERSARIAL_DEBATER_PROMPT",
]
