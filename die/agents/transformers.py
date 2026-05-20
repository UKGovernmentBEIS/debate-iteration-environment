"""Transformers agent implementation using HuggingFace Transformers for local inference.

Wraps a `transformers.pipeline("text-generation", ...)`. Instruction-tuned
models with a chat template use `apply_chat_template`; base models fall
back to a plain "System: ... User: ... Assistant:" string. The
`transformers` package is imported lazily so the rest of the library
can be used without it installed.
"""

import threading
import time

from die.agents.base import Agent
from die.types import Turn, TurnContext


class TransformersAgent(Agent):
    """Agent backed by HuggingFace Transformers for local inference."""

    def __init__(
        self,
        prompt: str,
        model: str = "sshleifer/tiny-gpt2",
        max_tokens: int = 256,
        temperature: float = 1.0,
        device: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(prompt=prompt, **kwargs)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.device = device
        self._pipeline = None
        self._tokenizer = None
        self._init_lock = threading.Lock()

    @property
    def pipeline(self):
        """Lazily initialise the text-generation pipeline. Thread-safe."""
        if self._pipeline is None:
            with self._init_lock:
                if self._pipeline is None:
                    import transformers

                    self._pipeline = transformers.pipeline(
                        "text-generation", model=self.model, device=self.device
                    )
        return self._pipeline

    @property
    def tokenizer(self):
        """Lazily initialise the tokenizer. Returns None when transformers is not installed
        or the tokenizer can't be loaded."""
        if self._tokenizer is None:
            with self._init_lock:
                if self._tokenizer is None:
                    try:
                        from transformers import AutoTokenizer

                        self._tokenizer = AutoTokenizer.from_pretrained(self.model)
                    except (ImportError, OSError, ValueError, RuntimeError) as exc:
                        import logging

                        logging.getLogger(__name__).debug(
                            "Failed to load tokenizer for %s: %s", self.model, exc
                        )
                        return None
        return self._tokenizer

    def respond(self, context: TurnContext) -> Turn:
        """Generate a response using the local Transformers pipeline."""
        messages = self._format_messages(context)

        start = time.monotonic()

        tokenizer = self.tokenizer
        if (
            tokenizer is not None
            and hasattr(tokenizer, "apply_chat_template")
            and tokenizer.chat_template is not None
        ):
            # Use the model's chat template for instruction-tuned models
            input_ids = tokenizer.apply_chat_template(
                messages, return_tensors="pt", add_generation_prompt=True
            )
            # Use the device where the pipeline placed the model to avoid
            # mismatches when self.device is None or differs from the actual
            # model placement.
            input_ids = input_ids.to(self.pipeline.model.device)

            outputs = self.pipeline.model.generate(
                input_ids,
                max_new_tokens=self.max_tokens,
                temperature=self.temperature,
                do_sample=True,
            )
            new_tokens = outputs[0][input_ids.shape[1] :]
            raw_content = tokenizer.decode(
                new_tokens, skip_special_tokens=True
            )
            input_token_count = input_ids.shape[1]
            output_token_count = len(new_tokens)
        else:
            # Fallback for base models without chat templates
            system = ""
            user = ""
            for msg in messages:
                if msg["role"] == "system":
                    system = msg["content"]
                elif msg["role"] == "user":
                    user = msg["content"]
            text_prompt = f"System: {system}\n\nUser: {user}\n\nAssistant:"

            outputs = self.pipeline(
                text_prompt,
                max_new_tokens=self.max_tokens,
                temperature=self.temperature,
                do_sample=True,
                return_full_text=False,
            )
            raw_content = outputs[0]["generated_text"] if outputs else ""
            input_token_count = None
            output_token_count = None

        latency = time.monotonic() - start

        content, private_content, notes = self._extract_private(raw_content)

        if input_token_count is not None and output_token_count is not None:
            total_token_count = input_token_count + output_token_count
        else:
            total_token_count = None

        return Turn(
            role=context.role,
            content=content,
            private_content=private_content,
            notes=notes,
            turn_number=len(context.transcript),
            round_number=context.round_number,
            token_count=total_token_count,
            latency_seconds=latency,
            model=self.model,
        )
