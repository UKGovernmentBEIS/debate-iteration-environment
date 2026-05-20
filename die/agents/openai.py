"""OpenAI agent implementation."""

import threading
import time

from die.agents._aws_secrets_resolver import get_client_kwargs
from die.agents.base import Agent
from die.types import Turn, TurnContext


class OpenAIAgent(Agent):
    """Agent backed by the OpenAI Chat Completions API.

    Reads `OPENAI_BASE_URL` and `OPENAI_API_KEY` from the environment;
    if the key is an `aws-secretsmanager://` URI it is resolved
    automatically (see `die.agents._aws_secrets_resolver`). Plain API
    keys are picked up by the OpenAI SDK directly.

    The `openai` package is imported lazily so the rest of the library
    can be used without it installed.
    """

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
        self._client = None
        self._client_lock = threading.Lock()

    @property
    def client(self):
        """Lazily initialise the OpenAI client. Thread-safe."""
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    from openai import OpenAI

                    self._client = OpenAI(**get_client_kwargs("OPENAI"))
        return self._client

    def respond(self, context: TurnContext) -> Turn:
        """Call the OpenAI API and return a Turn."""
        messages = self._format_messages(context)

        start = time.monotonic()
        response = self.client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=messages,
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
