"""llama.cpp agent implementation using llama-cpp-python.

Loads a local GGUF model and runs CPU/GPU inference via the
`llama_cpp` Python bindings. Imported lazily so the rest of the
library can be used without `llama-cpp-python` installed.
"""

import threading
import time
from pathlib import Path

from die.agents.base import Agent
from die.types import Turn, TurnContext


class LlamaCppAgent(Agent):
    """Agent backed by a local GGUF model via llama-cpp-python."""

    def __init__(
        self,
        prompt: str,
        model_path: str,
        n_ctx: int = 2048,
        max_tokens: int = 256,
        temperature: float = 1.0,
        n_gpu_layers: int = 0,
        **kwargs,
    ) -> None:
        super().__init__(prompt=prompt, **kwargs)
        self.model_path = model_path
        self.n_ctx = n_ctx
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.n_gpu_layers = n_gpu_layers
        self._llm_instance = None
        self._llm_lock = threading.Lock()

    @property
    def _llm(self):
        """Lazily initialise the Llama model. Thread-safe."""
        if self._llm_instance is None:
            with self._llm_lock:
                if self._llm_instance is None:
                    from llama_cpp import Llama

                    self._llm_instance = Llama(
                        model_path=self.model_path,
                        n_ctx=self.n_ctx,
                        n_gpu_layers=self.n_gpu_layers,
                    )
        return self._llm_instance

    def respond(self, context: TurnContext) -> Turn:
        """Run inference on the local GGUF model and return a Turn."""
        messages = self._format_messages(context)

        system_content = messages[0]["content"]
        user_content = messages[1]["content"]
        prompt_text = f"System: {system_content}\n\nUser: {user_content}\n\nAssistant:"

        start = time.monotonic()
        response = self._llm(
            prompt_text,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        latency = time.monotonic() - start

        raw_content = response["choices"][0]["text"] if response["choices"] else ""
        content, private_content, notes = self._extract_private(raw_content)

        usage = response.get("usage")
        token_count = usage["total_tokens"] if usage else None

        return Turn(
            role=context.role,
            content=content,
            private_content=private_content,
            notes=notes,
            turn_number=len(context.transcript),
            round_number=context.round_number,
            token_count=token_count,
            latency_seconds=latency,
            model=Path(self.model_path).name,
        )
