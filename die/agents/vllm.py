"""vLLM agent implementation using the OpenAI-compatible API.

Points the OpenAI Python SDK at a local or remote vLLM server. No
authentication; `api_key` is set to a placeholder. The `openai`
package is imported lazily so the rest of the library can be used
without it installed.
"""

import threading
import time

from die.agents.base import Agent
from die.types import Turn, TurnContext


class VLLMAgent(Agent):
    """Agent backed by a vLLM server exposing an OpenAI-compatible API."""

    def __init__(
        self,
        prompt: str,
        base_url: str,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(prompt=prompt, **kwargs)
        self.base_url = base_url
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._client = None
        self._client_lock = threading.Lock()

    @property
    def client(self):
        """Lazily initialise the OpenAI-compatible client pointed at vLLM. Thread-safe."""
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    from openai import OpenAI

                    self._client = OpenAI(base_url=self.base_url, api_key="not-needed")
        return self._client

    def respond(self, context: TurnContext) -> Turn:
        """Call the vLLM server and return a Turn."""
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
