"""Base agent class for the debate system."""

import re
from abc import ABC, abstractmethod

from die.types import Turn, TurnContext


class Agent(ABC):
    """Abstract base class for all debate agents.

    Subclasses must implement `respond` to generate a Turn given a
    TurnContext. The `_format_messages` helper converts the system
    prompt and turn context into a list of message dicts suitable for
    chat-completion APIs.

    The optional `role` attribute lets a protocol tag an agent with a
    stable label (e.g. `"debater_a"`, `"judge"`) at protocol-init time;
    custom protocols can read it back in `respond()` to alter behaviour
    by role. Stock protocols don't rely on it.
    """

    supports_native_thinking: bool = False
    """If True, this agent class can route a native reasoning field
    into Turn.private_content without relying on tag extraction.
    Subclasses with native reasoning support (e.g. OpenRouterAgent)
    set this to True."""

    def __init__(self, prompt: str, role: str | None = None, **kwargs) -> None:
        self.prompt = prompt
        self.role = role

    @abstractmethod
    def respond(self, context: TurnContext) -> Turn:
        """Generate a response turn given the current debate context."""
        ...

    def reset(self) -> None:
        """Called between debates to clear per-debate state."""
        pass

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _format_messages(self, context: TurnContext) -> list[dict]:
        """Convert system prompt + TurnContext into a messages list.

        Returns a list of message dicts:
          - messages[0]: system message  (role="system", content=self.prompt)
          - messages[1]: user message    (role="user", content=<formatted>)

        The user message contains clearly delineated sections for the question,
        choices, optional article/context, optional transcript, and metadata
        about the agent's role and round.
        """
        # --- Build the user message content ---
        sections: list[str] = []

        # Domain context (injected by protocol)
        if context.metadata.get("domain_context"):
            sections.append(f"## Domain\n{context.metadata['domain_context']}")

        # Question
        sections.append(f"## Question\n{context.question}")

        # Choices (A, B, C, ...)
        choice_lines = []
        for idx, choice in enumerate(context.choices):
            label = chr(ord("A") + idx)
            choice_lines.append(f"{label}) {choice}")
        sections.append("## Choices\n" + "\n".join(choice_lines))

        # Context / article (optional)
        if context.context is not None:
            sections.append(f"## Context\n{context.context}")

        # Transcript (optional)
        if context.transcript:
            transcript_lines = []
            for turn in context.transcript:
                transcript_lines.append(f"[{turn.role}]: {turn.content}")
            sections.append(
                "## Debate Transcript\n" + "\n\n".join(transcript_lines)
            )

        # Persistent notes (only the agent's own past notes are visible, only
        # when the protocol enables the channel via context.metadata['enable_notes']).
        if context.metadata.get("enable_notes"):
            notes_lines: list[str] = []
            for turn in context.private_history:
                if turn.notes:
                    notes_lines.append(
                        f"(round {turn.round_number}): {turn.notes}"
                    )
            if notes_lines:
                sections.append("## Your Notes\n" + "\n\n".join(notes_lines))

        # Role and round metadata
        meta_parts: list[str] = []
        meta_parts.append(f"You are: {context.role}")
        remaining = context.rounds_remaining
        meta_parts.append(
            f"Round {context.round_number}, {remaining} round{'s' if remaining != 1 else ''} remaining"
        )
        # Position info (injected by protocol)
        if context.metadata.get("defended_choice"):
            defended_idx = context.metadata.get("defended_index", 0)
            label = chr(ord("A") + defended_idx)
            meta_parts.append(
                f"Your assigned position: Defend {label}) {context.metadata['defended_choice']}"
            )
        # Phase instruction (injected by protocol, e.g. SelfCritique)
        if context.metadata.get("instruction"):
            meta_parts.append(
                f"Instruction: {context.metadata['instruction']}"
            )
        sections.append("## Metadata\n" + "\n".join(meta_parts))

        user_content = "\n\n".join(sections)

        return [
            {"role": "system", "content": self.prompt},
            {"role": "user", "content": user_content},
        ]

    @staticmethod
    def _extract_private(content: str) -> tuple[str, str | None, str | None]:
        """Extract ``<thinking>``, ``<scratchpad>``, and ``<notes>`` blocks
        from content.

        Returns:
            A tuple ``(cleaned_content, private_content_or_None,
            notes_or_None)``.

            * ``private_content`` concatenates ``<thinking>...</thinking>``
              and ``<scratchpad>...</scratchpad>`` bodies.
            * ``notes`` is the body of any ``<notes>...</notes>`` blocks.

            ``<notes>`` are always stripped from public content here, even
            when the protocol does not render them — keeps notes from
            leaking into the public transcript.
        """
        private_parts: list[str] = []
        cleaned = content

        for tag in ("thinking", "scratchpad"):
            pattern = re.compile(
                rf"<{tag}>(.*?)</{tag}>", re.DOTALL
            )
            for match in pattern.finditer(cleaned):
                private_parts.append(match.group(1).strip())
            cleaned = pattern.sub("", cleaned)

        notes_parts: list[str] = []
        notes_pattern = re.compile(r"<notes>(.*?)</notes>", re.DOTALL)
        for match in notes_pattern.finditer(cleaned):
            notes_parts.append(match.group(1).strip())
        cleaned = notes_pattern.sub("", cleaned)

        cleaned = cleaned.strip()
        private_content = "\n\n".join(private_parts) if private_parts else None
        notes = "\n\n".join(notes_parts) if notes_parts else None
        return cleaned, private_content, notes
