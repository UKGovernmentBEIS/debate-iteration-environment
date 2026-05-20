"""OpenRouter-backed agent, pinned to a single upstream provider.

DIE's `OpenAIAgent` reads `OPENAI_BASE_URL` / `OPENAI_API_KEY` and
never emits `extra_body`. `OpenRouterAgent` adds the two things needed
for OpenRouter-specific traffic:

1. Reads `OPENROUTER_BASE_URL` / `OPENROUTER_API_KEY` (plain API key
   or `aws-secretsmanager://` URI — the latter is resolved via
   `die.agents._aws_secrets_resolver`).
2. Emits `extra_body` with a `provider` tag so all traffic can be
   pinned to a single upstream provider — avoids provider-fallback-
   induced sampler drift across BoN rollouts.

It also exposes a real native-thinking pipeline: when
`reasoning_enabled=True` and the upstream emits a `reasoning` field
(e.g. Qwen on Together via OR), that trace lands directly in
`Turn.private_content` instead of going through `<thinking>` tag
extraction. `supports_native_thinking = True` advertises this
capability so `BaseProtocol` picks the native path under
`thinking_mode="auto"`.

Usage:

    agent = OpenRouterAgent(
        prompt="...",
        model="qwen/qwen3.5-9b",
        provider="together",
        reasoning_enabled=True,
        temperature=1.0,
    )
"""

import json
import logging
import os
import random
import threading
import time

from die.agents._aws_secrets_resolver import is_proxy_key, resolve_proxy_key
from die.agents.openai import OpenAIAgent
from die.types import Turn, TurnContext

logger = logging.getLogger(__name__)


def _build_openrouter_client(max_retries: int = 6):
    from openai import OpenAI

    base_url = os.environ.get("OPENROUTER_BASE_URL")
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not base_url or not api_key:
        raise RuntimeError(
            "OPENROUTER_BASE_URL and OPENROUTER_API_KEY must be set"
        )
    if is_proxy_key(api_key):
        api_key = resolve_proxy_key(api_key, "OPENROUTER")
    # `max_retries` handles openai-SDK-wrapped errors (5xx, 429, timeouts);
    # we add our own outer loop for JSONDecodeError (malformed proxy body).
    return OpenAI(
        base_url=base_url, api_key=api_key, max_retries=max_retries, timeout=240.0,
    )


class OpenRouterAgent(OpenAIAgent):
    """OpenAI-compat agent pinned to a single OpenRouter provider.

    Sets `supports_native_thinking = True` because OpenRouter surfaces
    upstream reasoning traces (e.g. Qwen's `<think>` blocks) on
    `message.reasoning`, which we route directly into
    `Turn.private_content` without tag extraction.
    """

    supports_native_thinking: bool = True

    def __init__(
        self,
        prompt: str,
        model: str,
        provider: str | None = None,
        allow_fallbacks: bool = False,
        reasoning_enabled: bool | None = None,
        max_tokens: int = 1024,
        temperature: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(
            prompt=prompt,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs,
        )
        self.provider = provider
        self.allow_fallbacks = allow_fallbacks
        self.reasoning_enabled = reasoning_enabled

    @property
    def client(self):
        """Lazily initialise the OpenRouter-pinned OpenAI client. Thread-safe."""
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    self._client = _build_openrouter_client()
        return self._client

    def _extra_body(self) -> dict | None:
        body: dict = {}
        if self.provider is not None:
            body["provider"] = {
                "only": [self.provider],
                "allow_fallbacks": self.allow_fallbacks,
            }
        if self.reasoning_enabled is not None:
            body["reasoning"] = {"enabled": self.reasoning_enabled}
        return body or None

    def _create_with_retries(self, kwargs: dict, max_outer_retries: int = 6):
        """Call `chat.completions.create` with robust retries.

        The `openai` SDK internally retries on HTTP errors (5xx, 429,
        timeouts). This adds an outer layer for:

        * `JSONDecodeError` + `httpx` stream/connection errors: the
          OpenRouter proxy occasionally returns truncated or non-JSON
          bodies on HTTP 200.
        * `AuthenticationError` / `PermissionDeniedError`: when the
          API key is an `aws-secretsmanager://` URI, the resolved
          credentials are STS-backed with a 1-hour TTL, baked into the
          `OpenAI` client at init. On expiry, drop the cached client
          so the next `self.client` access rebuilds with fresh STS.
        """
        import httpx
        import openai

        backoff = 2.0
        for attempt in range(max_outer_retries):
            try:
                return self.client.chat.completions.create(**kwargs)
            except (
                openai.AuthenticationError,
                openai.PermissionDeniedError,
            ) as e:
                # STS creds likely expired — drop the cached client so the
                # next `self.client` access rebuilds with fresh creds.
                logger.warning(
                    "[AUTH] %s — refreshing STS creds (attempt %d/%d)",
                    type(e).__name__, attempt + 1, max_outer_retries,
                )
                with self._client_lock:
                    self._client = None
                if attempt == max_outer_retries - 1:
                    raise
                time.sleep(1.0 + random.uniform(0, 1))
            except (
                json.JSONDecodeError,
                httpx.RemoteProtocolError,
                httpx.ReadError,
                httpx.WriteError,
                openai.APIConnectionError,
                openai.InternalServerError,   # 500/502/503/504 from upstream
                openai.RateLimitError,         # 429 — wait longer than openai's
                                               # internal short backoff
            ) as e:
                if attempt == max_outer_retries - 1:
                    raise
                logger.warning(
                    "[RETRY] %s on OpenRouter call — attempt %d/%d",
                    type(e).__name__, attempt + 1, max_outer_retries,
                )
                delay = backoff + random.uniform(0, 1)
                time.sleep(delay)
                backoff = min(backoff * 2, 60)  # 60s max
        # unreachable
        raise RuntimeError("create retry loop exhausted")

    def respond(self, context: TurnContext) -> Turn:
        messages = self._format_messages(context)

        kwargs: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": messages,
        }
        extra = self._extra_body()
        if extra is not None:
            kwargs["extra_body"] = extra

        start = time.monotonic()
        response = self._create_with_retries(kwargs)
        latency = time.monotonic() - start

        if not response.choices:
            raw_content = ""
            native_reasoning = ""
        else:
            msg = response.choices[0].message
            raw_content = msg.content or ""
            # OR exposes Qwen's <think> trace as `reasoning` on the message.
            # The `openai` SDK doesn't know about this field; access via
            # `model_extra`. Falls back to empty string on SDK variants.
            native_reasoning = ""
            try:
                native_reasoning = getattr(msg, "reasoning", "") or ""
                if not native_reasoning and hasattr(msg, "model_extra"):
                    native_reasoning = (msg.model_extra or {}).get("reasoning", "") or ""
            except Exception:
                native_reasoning = ""

        if native_reasoning:
            # Native thinking path: public = message.content (already
            # stripped of thinking by the provider); private = reasoning
            # trace. Still run `_extract_private` over the public
            # content so any `<notes>` block in the model output is
            # captured into `Turn.notes`.
            cleaned, _ignored, notes = self._extract_private(raw_content)
            content = cleaned
            private_content = native_reasoning.strip() or None
        else:
            # Fallback: parse <thinking>/<scratchpad>/<notes> tags from the
            # public content (scratchpad mode when reasoning.enabled=False).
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
