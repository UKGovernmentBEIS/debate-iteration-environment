"""Anthropic Claude agent implementation."""

import threading
import time

from die.agents._aws_secrets_resolver import get_client_kwargs
from die.agents.base import Agent
from die.types import Turn, TurnContext


class AnthropicAgent(Agent):
    """Agent backed by the Anthropic Messages API.

    Reads `ANTHROPIC_BASE_URL` and `ANTHROPIC_API_KEY` from the
    environment; if the key is an `aws-secretsmanager://` URI it is
    resolved automatically (see `die.agents._aws_secrets_resolver`).
    Plain API keys are picked up by the Anthropic SDK directly.

    The `anthropic` package is imported lazily so the rest of the
    library can be used without it installed.
    """

    def __init__(
        self,
        prompt: str,
        model: str = "claude-sonnet-4-20250514",
        max_tokens: int = 1024,
        temperature: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(prompt=prompt, **kwargs)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._client = None
        self._client_lock = threading.Lock()

    @property
    def client(self):
        """Lazily initialise the Anthropic client. Thread-safe."""
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    from anthropic import Anthropic

                    self._client = Anthropic(**get_client_kwargs("ANTHROPIC"))
        return self._client

    def respond(self, context: TurnContext) -> Turn:
        """Call the Anthropic API and return a Turn."""
        messages = self._format_messages(context)
        system_msg = messages[0]["content"]
        user_msgs = messages[1:]

        start = time.monotonic()
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=system_msg,
            messages=user_msgs,
        )
        latency = time.monotonic() - start

        if not response.content:
            raw_content = ""
        else:
            raw_content = response.content[0].text or ""
        content, private_content, notes = self._extract_private(raw_content)

        usage = getattr(response, "usage", None)
        token_count = (
            (usage.input_tokens + usage.output_tokens) if usage else None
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
