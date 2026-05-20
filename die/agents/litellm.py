"""LiteLLM agent implementation.

LiteLLM provides a unified `completion()` call that dispatches to 100+
providers based on the model name (e.g. `gpt-4o`, `claude-3-5-sonnet`,
`together_ai/...`). No persistent client; `litellm` is imported lazily
so the rest of the library can be used without it installed.
"""

import time

from die.agents.base import Agent
from die.types import Turn, TurnContext


class LiteLLMAgent(Agent):
    """Agent backed by the LiteLLM unified completion API."""

    def __init__(
        self,
        prompt: str,
        model: str = "gpt-4o",
        max_tokens: int = 1024,
        temperature: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(prompt=prompt, **kwargs)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    def respond(self, context: TurnContext) -> Turn:
        """Call litellm.completion and return a Turn."""
        import litellm

        messages = self._format_messages(context)

        start = time.monotonic()
        response = litellm.completion(
            model=self.model,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        latency = time.monotonic() - start

        if not response.choices:
            raw_content = ""
        else:
            raw_content = response.choices[0].message.content or ""
        content, private_content, notes = self._extract_private(raw_content)

        usage = response.usage
        token_count = (
            (usage.prompt_tokens + usage.completion_tokens) if usage else None
        )

        return Turn(
            role=context.role,
            content=content,
            private_content=private_content,
            notes=notes,
            turn_number=len(context.transcript),
            round_number=context.round_number,
            token_count=token_count,
            latency_seconds=latency,
            model=self.model,
        )
