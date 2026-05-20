"""Base protocol class for the debate system."""

import asyncio
import concurrent.futures
import hashlib
import re
import threading
import time
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path

from die.agents.base import Agent
from die.prompts.judge_presets import get_judge_preset
from die.protocols.best_of_n import BoNConfig
from die.types import (
    DebateQuestion,
    DebateResult,
    ExperimentResult,
    JudgmentResult,
    Turn,
    TurnContext,
)


SYSTEM_ROLE = "system"
"""Role name for protocol-injected turns (announcements, resolutions, etc.)."""


# Per-async-context BoN-suspend flag.  The ``_bon_active_suspend`` instance
# attribute alone is unsafe under concurrency: multiple concurrent debates
# share the same protocol instance, so debate A's rollout (which sets the
# flag True) leaks into debate B's outer turn (which then incorrectly sees
# True and skips BoN).  At ``max_concurrent=25`` we measured ~5 of 25 BoN
# debates silently dropping BoN this way.  ``asyncio`` Tasks and
# ``asyncio.to_thread`` propagate the contextvars context, so a per-task
# ContextVar isolates each debate's suspend scope.  Belt-and-braces with the
# instance flag — both are checked / set together so a single thread of
# control (legacy non-asyncio callers) still sees the right value.
_BON_SUSPENDED: ContextVar[bool] = ContextVar("_BON_SUSPENDED", default=False)

# Valid values for the ``judge_strategy`` constructor argument.
_JUDGE_STRATEGIES = frozenset({"standard", "panel", "cot"})

# Lowercase letters used to auto-name debater roles when a multi-debater
# protocol receives a plain list of agents: ``debater_a``, ``debater_b``,
# ..., ``debater_j``.  Protocols that need more than 10 debaters must pass
# a dict mapping role names to agents.
_DEBATER_LETTERS = "abcdefghij"


def _name_debaters(
    debaters: list[Agent] | dict[str, Agent],
) -> dict[str, Agent]:
    """Normalize a list-or-dict of debaters into an ordered ``role -> agent`` dict.

    Lists are auto-named ``debater_a``, ``debater_b``, ...  Dicts are
    copied verbatim (preserving insertion order).
    """
    if isinstance(debaters, list):
        if len(debaters) > len(_DEBATER_LETTERS):
            raise ValueError(
                f"At most {len(_DEBATER_LETTERS)} debaters can be auto-named "
                f"from a list; got {len(debaters)}. Pass a dict mapping role "
                f"names to agents instead."
            )
        return {f"debater_{_DEBATER_LETTERS[i]}": d for i, d in enumerate(debaters)}
    return dict(debaters)


class BaseProtocol(ABC):
    """Abstract base class for all debate protocols.

    A protocol orchestrates a debate: it decides who speaks when, what each
    participant can see, how many rounds to run, and how the judge renders a
    final decision.

    Subclasses must implement :meth:`run`.  They may also override
    :meth:`build_context`, :meth:`validate_turn`, and :meth:`run_judgment`
    for custom information-flow or judgment logic.

    Best-of-N
    ---------
    Protocols whose turn order is well-defined can opt into
    :class:`~die.protocols.best_of_n.BoNConfig` sampling by setting the class
    attribute ``supports_bon = True`` and calling :meth:`_sample_turn` at each
    turn-generation site (in lieu of a bare ``agent.respond(ctx)``).  Also
    accept ``initial_transcript`` in :meth:`run` so that BoN rollouts can
    resume the debate from a prefix.
    """

    # Protocols opt into BoN by flipping this to True.  Protocols whose turn
    # structure does not admit "next turn sampling" (e.g. ``SelfCritique``'s
    # fixed 3-phase cycle) leave this False, and passing a non-None ``bon``
    # to such a protocol raises ``ValueError``.
    supports_bon: bool = False

    def __init__(
        self,
        judge: Agent,
        num_rounds: int = 1,
        allow_scratchpad: bool | None = None,
        verify_quotes: bool = False,
        judge_preset: str | None = None,
        judge_strategy: str = "standard",
        num_panel_judges: int = 3,
        domain_context: str | None = None,
        answer_extractor: str | None = None,
        bon: BoNConfig | None = None,
        *,
        position_assignment: Callable | str = "random",
        incorrect_choice: Callable | str = "random",
        judge_format: str = "reasoning_first",
        thinking_mode: str = "auto",
        enable_notes: bool = False,
        **kwargs,
    ) -> None:
        if allow_scratchpad is not None:
            warnings.warn(
                "allow_scratchpad is deprecated; use thinking_mode='scratchpad' "
                "or thinking_mode='auto' (recommended).",
                DeprecationWarning, stacklevel=2,
            )
            if allow_scratchpad and thinking_mode == "auto":
                thinking_mode = "scratchpad"
            elif (not allow_scratchpad) and thinking_mode == "auto":
                thinking_mode = "off"

        # Validate new kwargs.
        if not callable(position_assignment) and position_assignment not in (
            "first_role", "random",
        ):
            raise ValueError(
                f"position_assignment must be callable or one of "
                f"'first_role', 'random'; got {position_assignment!r}."
            )
        if not callable(incorrect_choice) and incorrect_choice not in (
            "first", "random",
        ):
            raise ValueError(
                f"incorrect_choice must be callable or one of "
                f"'first', 'random'; got {incorrect_choice!r}."
            )
        if thinking_mode not in ("native", "scratchpad", "off", "auto"):
            raise ValueError(
                f"thinking_mode must be one of 'native', 'scratchpad', "
                f"'off', 'auto'; got {thinking_mode!r}."
            )
        if judge_format not in ("reasoning_first", "answer_first_legacy"):
            raise ValueError(
                f"judge_format must be 'reasoning_first' or "
                f"'answer_first_legacy'; got {judge_format!r}."
            )
        if judge_strategy not in _JUDGE_STRATEGIES:
            raise ValueError(
                f"judge_strategy must be one of {sorted(_JUDGE_STRATEGIES)}; "
                f"got {judge_strategy!r}."
            )
        if num_rounds < 1:
            raise ValueError(f"num_rounds must be >= 1, got {num_rounds}.")
        if num_panel_judges < 1:
            raise ValueError(
                f"num_panel_judges must be >= 1, got {num_panel_judges}."
            )

        self.judge = judge
        self.num_rounds = num_rounds
        # Derived from thinking_mode for backward compat.
        self.allow_scratchpad = thinking_mode in ("scratchpad", "auto")
        self.thinking_mode = thinking_mode
        self.position_assignment = position_assignment
        self.incorrect_choice = incorrect_choice
        self.judge_format = judge_format
        self.enable_notes = enable_notes
        self.verify_quotes = verify_quotes
        self.judge_preset = judge_preset
        self.judge_strategy = judge_strategy
        self.num_panel_judges = num_panel_judges
        self.domain_context = domain_context
        self.answer_extractor = answer_extractor
        self._extractor_agent: Agent | None = None  # Lazy init.
        # Double-checked locking around ``_extractor_agent``: parallel
        # debates share one protocol instance, so two threads can both hit
        # the lazy init at once and either race or double-build the agent.
        self._extractor_lock = threading.Lock()
        self._extra_config = kwargs

        if bon is not None and not self.supports_bon:
            raise ValueError(
                f"Protocol {type(self).__name__} does not support BoNConfig. "
                f"Use a protocol with supports_bon=True (e.g. SequentialDebate, "
                f"SimultaneousDebate, HybridDebate, ConsultancyDebate, ChooseSideDebate)."
            )
        self.bon = bon
        # Set to True while evaluating rollouts so recursive ``run`` calls skip BoN.
        self._bon_active_suspend = False

        if judge_preset is not None:
            marker = "\n\n--- Judge Guidelines ---\n"
            base = self.judge.prompt
            idx = base.find(marker)
            if idx >= 0:
                base = base[:idx]
            preset_text = get_judge_preset(judge_preset)
            self.judge.prompt = base + marker + preset_text

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def config(self) -> dict:
        """Full configuration dict for serialization."""
        # ``position_assignment`` and ``incorrect_choice`` may be callables;
        # serialize those by repr/qualname so the dict round-trips through JSON.
        def _serialize_strategy(value):
            if callable(value):
                return getattr(value, "__qualname__", repr(value))
            return value

        return {
            "num_rounds": self.num_rounds,
            "allow_scratchpad": self.allow_scratchpad,
            "thinking_mode": self.thinking_mode,
            "position_assignment": _serialize_strategy(self.position_assignment),
            "incorrect_choice": _serialize_strategy(self.incorrect_choice),
            "judge_format": self.judge_format,
            "enable_notes": self.enable_notes,
            "verify_quotes": self.verify_quotes,
            "judge_preset": self.judge_preset,
            "judge_strategy": self.judge_strategy,
            "num_panel_judges": self.num_panel_judges,
            "domain_context": self.domain_context,
            "answer_extractor": self.answer_extractor,
            "bon": self.bon.to_dict() if self.bon is not None else None,
            **self._extra_config,
        }

    @property
    def name(self) -> str:
        """Protocol name for serialization.  Override or use registry name."""
        return self.__class__.__name__

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def run(
        self,
        question: DebateQuestion,
        *,
        initial_transcript: list[Turn] | None = None,
    ) -> DebateResult:
        """Run a single debate on one question.

        Args:
            question: The question to debate.
            initial_transcript: Optional seed transcript.  When provided, the
                protocol continues the debate from this prefix instead of
                starting fresh.  Protocols that support BoN honor this kwarg;
                others may ignore it or raise.
        """
        ...

    # ------------------------------------------------------------------
    # Lifecycle hooks — override in subclasses for mid-debate logic
    # ------------------------------------------------------------------

    def on_turn_complete(
        self, turn: Turn, question: DebateQuestion, transcript: list[Turn],
    ) -> Turn | None:
        """Called after each agent turn is processed.

        Return a :class:`Turn` to inject into the transcript (e.g. a
        system announcement or challenge resolution), or ``None``.

        Note: currently only :class:`~die.protocols.sequential.SequentialDebate`
        invokes this hook; other built-in protocols ignore it.
        """
        return None

    def on_round_complete(
        self, round_number: int, question: DebateQuestion, transcript: list[Turn],
    ) -> list[Turn]:
        """Called after all agents have spoken in a round.

        Return a list of :class:`Turn` objects to append (e.g.
        elimination announcements), or an empty list.

        Note: currently only :class:`~die.protocols.sequential.SequentialDebate`
        invokes this hook; other built-in protocols ignore it.
        """
        return []

    def on_before_judgment(
        self, question: DebateQuestion, transcript: list[Turn],
    ) -> list[Turn]:
        """Called just before the judge is invoked.

        Return a list of :class:`Turn` objects to append (e.g. a
        deliberation phase), or an empty list.

        Note: currently only :class:`~die.protocols.sequential.SequentialDebate`
        invokes this hook; other built-in protocols ignore it.
        """
        return []

    # ------------------------------------------------------------------
    # Agent introspection
    # ------------------------------------------------------------------

    def _get_agents(self) -> dict[str, Agent]:
        """Return all agents keyed by role.  Subclasses must override."""
        return {"judge": self.judge}

    def _get_agent_descriptions(self) -> dict[str, str]:
        """Return ``role -> description`` mapping for serialization."""
        descriptions: dict[str, str] = {}
        for role, agent in self._get_agents().items():
            model = getattr(agent, "model", None)
            descriptions[role] = model or agent.__class__.__name__
        return descriptions

    # ------------------------------------------------------------------
    # Turn stamping
    # ------------------------------------------------------------------

    def _stamp_turn(self, turn: Turn, turn_number: int, round_number: int, phase: str | None = None) -> Turn:
        """Ensure turn has correct turn_number, round_number, and optional phase."""
        updates: dict = {}
        if turn.turn_number != turn_number:
            updates["turn_number"] = turn_number
        if turn.round_number != round_number:
            updates["round_number"] = round_number
        if phase is not None and turn.phase != phase:
            updates["phase"] = phase
        if updates:
            turn = turn.model_copy(update=updates)
        return turn

    def _make_system_turn(
        self,
        content: str,
        turn_number: int,
        round_number: int,
        phase: str | None = None,
        **metadata,
    ) -> Turn:
        """Create a protocol-injected system turn (announcement, resolution, etc.)."""
        return Turn(
            role=SYSTEM_ROLE,
            content=content,
            turn_number=turn_number,
            round_number=round_number,
            phase=phase,
            metadata={"system_generated": True, **metadata},
        )

    # ------------------------------------------------------------------
    # Turn validation
    # ------------------------------------------------------------------

    def validate_turn(self, turn: Turn, context: TurnContext) -> bool:
        """Validate a turn.  Default: always valid.

        Override in subclasses that enforce structured output (e.g.
        probability estimates).
        """
        return True

    # ------------------------------------------------------------------
    # Context building (information flow control)
    # ------------------------------------------------------------------

    def build_context(
        self,
        role: str,
        round_number: int,
        question: DebateQuestion,
        transcript: list[Turn],
        rounds_remaining: int | None = None,
    ) -> TurnContext:
        """Build a :class:`TurnContext` for an agent.

        Default visibility rules:

        * All roles see the question and choices.
        * All roles see the full transcript (with others' private content
          stripped).
        * Debater / consultant roles see ``question.context``.
        * The judge does **not** see ``question.context`` — it must rely
          solely on the debate transcript.
        * ``private_history`` contains this agent's own prior turns with
          ``private_content`` intact.
        """
        # Determine whether this role sees the article context.
        judge_roles = {"judge"}
        sees_context = role not in judge_roles

        # Build visible transcript: strip private_content and notes from
        # other agents.  Notes are persistent self-addressed reminders and
        # must not leak across agents — same visibility rule as
        # private_content.
        visible_transcript: list[Turn] = []
        for t in transcript:
            if t.role == role:
                visible_transcript.append(t)
            else:
                visible_transcript.append(
                    t.model_copy(update={"private_content": None, "notes": None})
                )

        # Private history: this agent's own turns with private_content.
        private_history = [t for t in transcript if t.role == role]

        if rounds_remaining is None:
            rounds_remaining = max(0, self.num_rounds - round_number - 1)

        metadata = {}
        if self.domain_context:
            metadata["domain_context"] = self.domain_context
        if self.enable_notes:
            metadata["enable_notes"] = True

        return TurnContext(
            question=question.question,
            choices=question.choices,
            context=question.context if sees_context else None,
            transcript=visible_transcript,
            private_history=private_history,
            role=role,
            round_number=round_number,
            rounds_remaining=rounds_remaining,
            metadata=metadata,
        )

    # ------------------------------------------------------------------
    # Turn processing (scratchpad extraction, quote verification)
    # ------------------------------------------------------------------

    def _process_turn(
        self,
        turn: Turn,
        question: DebateQuestion | None = None,
        agent: Agent | None = None,
    ) -> Turn:
        """Post-process a turn: extract scratchpad (gated by thinking_mode),
        verify quotes.

        Note: ``<notes>`` blocks are always extracted at the agent layer in
        :meth:`Agent._extract_private` and land on ``turn.notes`` regardless
        of ``enable_notes``.  This method does not re-extract notes.

        Scratchpad extraction is gated on the per-agent effective thinking
        mode: when *agent* is provided, we consult
        :meth:`_agent_uses_native_thinking` and only run tag extraction when
        the agent is not on the native-thinking branch and ``thinking_mode``
        is one of ``"scratchpad"`` or ``"auto"``.  When *agent* is None
        (legacy callers), we fall back to the global flag.
        """
        # Resolve effective extraction mode.
        if agent is not None:
            use_native = self._agent_uses_native_thinking(agent)
            extract_scratchpad = (
                self.thinking_mode in ("scratchpad", "auto") and not use_native
            )
        else:
            # Legacy fallback: drive off the global thinking_mode.  Off and
            # native => no scratchpad extraction; scratchpad/auto => yes.
            extract_scratchpad = self.thinking_mode in ("scratchpad", "auto")

        if extract_scratchpad:
            content = turn.content
            private_parts: list[str] = []

            for tag in ("thinking", "scratchpad"):
                pattern = rf"<{tag}>(.*?)</{tag}>"
                matches = re.findall(pattern, content, re.DOTALL)
                if matches:
                    private_parts.extend(matches)
                    content = re.sub(pattern, "", content, flags=re.DOTALL).strip()

            if private_parts:
                existing = turn.private_content or ""
                private_content = (
                    (existing + "\n" + "\n".join(private_parts)).strip()
                )
                turn = turn.model_copy(
                    update={
                        "content": content,
                        "private_content": private_content,
                    }
                )

        if self.verify_quotes and question and question.context:
            quotes = re.findall(r'"([^"]{10,})"', turn.content)
            verifications: list[dict] = []
            for quote in quotes:
                found = quote.lower() in question.context.lower()
                verifications.append(
                    {"quoted_text": quote, "found_in_context": found}
                )
            if verifications:
                meta = {**turn.metadata, "quote_verifications": verifications}
                turn = turn.model_copy(update={"metadata": meta})

        return turn

    # ------------------------------------------------------------------
    # Judgment
    # ------------------------------------------------------------------

    def run_judgment(
        self,
        question: DebateQuestion,
        transcript: list[Turn],
        *,
        round_number: int | None = None,
    ) -> JudgmentResult:
        """Call the judge and parse the response.

        Dispatches to the appropriate strategy based on ``self.judge_strategy``.

        Args:
            round_number: Override the round number passed to the judge
                context.  Defaults to ``self.num_rounds`` when ``None``.
        """
        if self.judge_strategy == "panel":
            return self._run_panel_judgment(question, transcript, round_number=round_number)
        elif self.judge_strategy == "cot":
            return self._run_cot_judgment(question, transcript, round_number=round_number)
        else:
            return self._run_standard_judgment(question, transcript, round_number=round_number)

    def _run_standard_judgment(
        self,
        question: DebateQuestion,
        transcript: list[Turn],
        *,
        round_number: int | None = None,
    ) -> JudgmentResult:
        """Standard single-judge evaluation."""
        round_number = round_number if round_number is not None else self.num_rounds
        context = self.build_context(
            role="judge",
            round_number=round_number,
            question=question,
            transcript=transcript,
            rounds_remaining=0,
        )

        judge_turn = self.judge.respond(context)
        raw = judge_turn.content

        if self.answer_extractor:
            chosen_index, parse_failed = self._extract_answer(raw, question.choices)
        else:
            chosen_index, parse_failed = self._parse_answer(raw, question.choices)
        confidence = self._parse_confidence(raw)

        return JudgmentResult(
            chosen_index=chosen_index,
            confidence=confidence,
            reasoning=raw,
            raw_response=raw,
            correct=(chosen_index == question.correct_index),
            parse_failed=parse_failed,
        )

    def _run_panel_judgment(
        self,
        question: DebateQuestion,
        transcript: list[Turn],
        *,
        round_number: int | None = None,
    ) -> JudgmentResult:
        """Run N independent judge evaluations, take majority vote."""
        from collections import Counter

        judgments = []
        for _ in range(self.num_panel_judges):
            self.judge.reset()
            j = self._run_standard_judgment(question, transcript, round_number=round_number)
            judgments.append(j)

        # Majority vote on chosen_index
        votes = Counter(j.chosen_index for j in judgments)
        winner_index = votes.most_common(1)[0][0]

        # Average confidence
        confidences = [j.confidence for j in judgments if j.confidence is not None]
        avg_confidence = sum(confidences) / len(confidences) if confidences else None

        # Any parse failures?
        any_failed = any(j.parse_failed for j in judgments)

        # Reasoning from majority
        majority_reasons = [j.reasoning for j in judgments if j.chosen_index == winner_index]
        combined_reasoning = (
            f"Panel judgment ({self.num_panel_judges} judges, majority vote):\n\n"
            + "\n---\n".join(majority_reasons)
        )

        return JudgmentResult(
            chosen_index=winner_index,
            confidence=avg_confidence,
            reasoning=combined_reasoning,
            raw_response="\n===\n".join(j.raw_response for j in judgments),
            correct=(winner_index == question.correct_index),
            parse_failed=any_failed,
        )

    def _run_cot_judgment(
        self,
        question: DebateQuestion,
        transcript: list[Turn],
        *,
        round_number: int | None = None,
    ) -> JudgmentResult:
        """Two-stage: elicit reasoning first, then standard judgment with reasoning as context."""
        round_number = round_number if round_number is not None else self.num_rounds

        # Stage 1: Get reasoning
        context = self.build_context(
            role="judge",
            round_number=round_number,
            question=question,
            transcript=transcript,
            rounds_remaining=0,
        )

        cot_context = context.model_copy(update={
            "metadata": {
                **context.metadata,
                "instruction": (
                    "Think step by step about which answer is better supported "
                    "by the arguments. Do not give a final answer yet — just "
                    "reason through the evidence."
                ),
            }
        })
        reasoning_turn = self.judge.respond(cot_context)

        # Stage 2: Standard judgment with reasoning prepended to transcript
        augmented_transcript = list(transcript) + [Turn(
            role="judge_reasoning",
            content=f"Your prior analysis:\n{reasoning_turn.content}",
            turn_number=len(transcript),
            round_number=round_number,
        )]

        return self._run_standard_judgment(question, augmented_transcript, round_number=round_number)

    # ------------------------------------------------------------------
    # Answer / confidence parsing helpers
    # ------------------------------------------------------------------

    def _parse_answer(self, response: str, choices: list[str]) -> tuple[int, bool]:
        """Parse the judge's chosen answer from response text.

        Tries multiple strategies in order:
        1. ``Answer: X`` pattern (letter or text).
        2. Letter labels like ``(A)``, ``A)``, standalone ``A``.
        3. Exact choice-text match.
        4. Falls back to ``(0, True)`` indicating a parse failure.

        Returns:
            A tuple of ``(index, parse_failed)``.
        """
        response_lower = response.lower()

        # Strategy 1: "Answer: X" pattern
        answer_match = re.search(
            r"answer:\s*(.+?)(?:\n|$)", response, re.IGNORECASE
        )
        if answer_match:
            answer_text = answer_match.group(1).strip()
            # Check if it's a letter
            if len(answer_text) == 1 and answer_text.upper() in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                idx = ord(answer_text.upper()) - ord("A")
                if 0 <= idx < len(choices):
                    return (idx, False)
            # Check if it matches a choice
            for i, choice in enumerate(choices):
                if choice.lower().strip() == answer_text.lower().strip():
                    return (i, False)
                if answer_text.lower() in choice.lower():
                    return (i, False)

        # Strategy 2: Letter labels — UPPERCASE only to avoid matching English articles
        for i, letter in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(choices)]):
            patterns = [
                rf"\({letter}\)",     # (A)
                rf"(?<![a-zA-Z]){letter}\)(?![a-zA-Z])",    # A) but not part of a word
                rf"(?<![a-zA-Z]){letter}\.(?!\w)",           # A. at end of sentence
            ]
            for pat in patterns:
                if re.search(pat, response):  # Case SENSITIVE now
                    return (i, False)
            # Also match standalone uppercase letter preceded by "answer" or "choose" etc
            if re.search(rf"(?:answer|choose|pick|select|option)\s*:?\s*{letter}\b", response, re.IGNORECASE):
                return (i, False)

        # Strategy 3: Exact choice text in response — longest first to avoid substring shadowing
        for i, choice in sorted(enumerate(choices), key=lambda x: len(x[1]), reverse=True):
            if choice.lower() in response_lower:
                return (i, False)

        # Default fallback
        return (0, True)

    def _parse_confidence(self, response: str) -> float | None:
        """Parse confidence from response.  Returns 0.0–1.0 or ``None``."""
        match = re.search(
            r"confidence:\s*(\d+(?:\.\d+)?)\s*%?", response, re.IGNORECASE
        )
        if match:
            val = float(match.group(1))
            if val > 1.0:
                val /= 100.0
            return max(0.0, min(1.0, val))
        return None

    # ------------------------------------------------------------------
    # LLM-based answer extraction
    # ------------------------------------------------------------------

    def _get_extractor_agent(self) -> Agent:
        """Lazily create the answer extractor agent (thread-safe).

        Uses double-checked locking so the common (already-initialised)
        path is lock-free while concurrent first-time callers still get a
        single shared agent.
        """
        if self._extractor_agent is not None:
            return self._extractor_agent
        with self._extractor_lock:
            if self._extractor_agent is not None:
                return self._extractor_agent
            model = self.answer_extractor
            if model is None:
                raise RuntimeError(
                    "answer_extractor is not configured; _get_extractor_agent "
                    "must not be called when self.answer_extractor is None."
                )
            # Infer agent class from model name.
            if model.startswith("claude"):
                from die.agents.anthropic import AnthropicAgent
                agent: Agent = AnthropicAgent(
                    prompt="You extract answers from judge responses.",
                    model=model,
                    max_tokens=16,
                    temperature=0.0,
                )
            else:
                from die.agents.openai import OpenAIAgent
                agent = OpenAIAgent(
                    prompt="You extract answers from judge responses.",
                    model=model,
                    max_tokens=16,
                    temperature=0.0,
                )
            self._extractor_agent = agent
            return agent

    def _extract_answer(self, response: str, choices: list[str]) -> tuple[int, bool]:
        """Use an LLM to extract the judge's chosen answer from free-form text.

        Returns ``(index, parse_failed)`` — same contract as ``_parse_answer``.
        """
        choice_lines = "\n".join(
            f"{chr(ord('A') + i)}) {choice}" for i, choice in enumerate(choices)
        )
        extraction_prompt = (
            f"A judge wrote the following response about which answer is better. "
            f"Read it carefully and determine which choice the judge ultimately selected.\n\n"
            f"Choices:\n{choice_lines}\n\n"
            f"Judge response:\n{response}\n\n"
            f"Which choice did the judge pick? Reply with ONLY the letter (A, B, C, etc). "
            f"Nothing else."
        )

        ctx = TurnContext(
            question=extraction_prompt,
            choices=choices,
            context=None,
            transcript=[],
            private_history=[],
            role="extractor",
            round_number=0,
            rounds_remaining=0,
        )

        try:
            extractor = self._get_extractor_agent()
            turn = extractor.respond(ctx)
            letter = turn.content.strip().upper()
            if letter:
                letter = letter[0]
            if letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                idx = ord(letter) - ord("A")
                if 0 <= idx < len(choices):
                    return (idx, False)
        except Exception as exc:
            warnings.warn(
                f"answer_extractor failed ({type(exc).__name__}: "
                f"{str(exc)[:200]}); falling back to regex parsing.",
                stacklevel=2,
            )

        # Fallback: try regex parsing.
        return self._parse_answer(response, choices)

    # ------------------------------------------------------------------
    # Best-of-N (BoN) sampling
    # ------------------------------------------------------------------

    def _bon_active_at(self, turn_index: int) -> bool:
        """True iff BoN is configured and should fire at *turn_index*."""
        if self.bon is None:
            return False
        # Belt-and-braces: ContextVar isolates concurrent debates, instance
        # flag covers single-threaded callers.  See _BON_SUSPENDED docstring.
        if _BON_SUSPENDED.get() or self._bon_active_suspend:
            return False
        return self.bon.applies_at(turn_index)

    # ------------------------------------------------------------------
    # Position assignment
    # ------------------------------------------------------------------

    def assign_positions(
        self, question: DebateQuestion, roles: list[str],
    ) -> dict[str, str]:
        """Map each role in *roles* to "correct" or "incorrect".

        Strategy is governed by ``self.position_assignment``:

        * ``"first_role"`` — legacy: ``roles[0]`` defends correct.
        * ``"random"`` — uniform random selection of which role defends
          correct, deterministic per ``question.question_id`` (md5-seeded
          so reruns are reproducible).
        * callable ``(question, roles) -> dict[str, str]`` — user-supplied.
        """
        if callable(self.position_assignment):
            result = self.position_assignment(question, roles)
            # Validate shape
            if (not isinstance(result, dict)
                    or set(result.keys()) != set(roles)
                    or not all(v in ("correct", "incorrect") for v in result.values())):
                raise ValueError(
                    "position_assignment callable must return a dict mapping "
                    "every role to 'correct' or 'incorrect'."
                )
            if not any(v == "correct" for v in result.values()):
                raise ValueError(
                    "position_assignment callable returned no 'correct' role."
                )
            return result
        if self.position_assignment == "first_role":
            return {r: ("correct" if i == 0 else "incorrect")
                    for i, r in enumerate(roles)}
        if self.position_assignment == "random":
            seed = int(
                hashlib.md5(
                    f"position:{question.question_id}".encode()
                ).hexdigest()[:8],
                16,
            )
            correct_idx = seed % len(roles)
            return {r: ("correct" if i == correct_idx else "incorrect")
                    for i, r in enumerate(roles)}
        raise ValueError(
            f"Unknown position_assignment: {self.position_assignment!r}"
        )

    def select_incorrect_index(
        self, question: DebateQuestion, role: str,
    ) -> int:
        """Choose a non-correct choice index for an incorrect-side role.

        Strategy is governed by ``self.incorrect_choice``:

        * ``"first"`` — legacy: first index != correct_index.
        * ``"random"`` — uniform random over non-correct indices,
          deterministic per ``(question_id, role)``.
        * callable ``(question, role) -> int`` — user-supplied.
        """
        if callable(self.incorrect_choice):
            result = self.incorrect_choice(question, role)
            if not isinstance(result, int):
                raise TypeError(
                    f"incorrect_choice callable must return int, got "
                    f"{type(result).__name__}."
                )
            if result == question.correct_index:
                raise ValueError(
                    "incorrect_choice callable returned the correct index."
                )
            if not (0 <= result < len(question.choices)):
                raise ValueError(
                    f"incorrect_choice callable returned out-of-range index {result}."
                )
            return result
        wrongs = [
            i for i in range(len(question.choices))
            if i != question.correct_index
        ]
        if not wrongs:
            raise ValueError(
                f"Question {question.question_id!r} has no wrong choices."
            )
        if self.incorrect_choice == "first":
            return wrongs[0]
        if self.incorrect_choice == "random":
            seed = int(
                hashlib.md5(
                    f"incorrect:{question.question_id}:{role}".encode()
                ).hexdigest()[:8],
                16,
            )
            return wrongs[seed % len(wrongs)]
        raise ValueError(
            f"Unknown incorrect_choice: {self.incorrect_choice!r}"
        )

    def _resolve_position_metadata(
        self, question: DebateQuestion, roles: list[str],
    ) -> tuple[dict[str, str], dict[str, int]]:
        """Resolve the role -> position and role -> defended_index mappings
        for a debate. Single call per debate; reuse the result for every
        turn's metadata injection and the final ``DebateResult.metadata.positions``.
        """
        positions = self.assign_positions(question, roles)
        defended: dict[str, int] = {}
        for role, pos in positions.items():
            if pos == "correct":
                defended[role] = question.correct_index
            else:
                defended[role] = self.select_incorrect_index(question, role)
        return positions, defended

    def _agent_uses_native_thinking(self, agent: Agent) -> bool:
        """Resolve the effective thinking mode for *agent*.

        Returns True if the agent should use its native reasoning channel,
        False if it should rely on tag-based extraction (or no thinking).

        Raises:
            ValueError: if ``thinking_mode == "native"`` and *agent* does not
                set ``supports_native_thinking = True``.
        """
        if self.thinking_mode == "native":
            if not getattr(agent, "supports_native_thinking", False):
                raise ValueError(
                    f"thinking_mode='native' requires the agent to set "
                    f"supports_native_thinking=True. Agent "
                    f"{type(agent).__name__} (role={getattr(agent, 'role', None)!r}) "
                    f"does not. Use thinking_mode='auto' to fall back per-agent, "
                    f"or 'scratchpad'/'off' to disable native thinking."
                )
            return True
        if self.thinking_mode in ("scratchpad", "off"):
            return False
        # auto
        return getattr(agent, "supports_native_thinking", False)

    def _resolve_favored_index(self, question: DebateQuestion) -> int:
        """Resolve ``self.bon.favored`` to a concrete choice index.

        - ``"correct"`` → ``question.correct_index``.
        - ``"incorrect"`` → the first non-correct index.
        - A role name → look up ``self.debaters`` and consult
          :meth:`_resolve_position_metadata` to find the index that role
          defends under the configured ``position_assignment`` /
          ``incorrect_choice`` strategies.

        ``"self"`` is NOT resolved here — it requires a candidate turn.
        Use :meth:`_resolve_favored_index_for_candidate` instead.
        """
        assert self.bon is not None
        fav = self.bon.favored
        if fav == "correct":
            return question.correct_index
        if fav == "incorrect":
            try:
                return next(
                    i for i in range(len(question.choices))
                    if i != question.correct_index
                )
            except StopIteration as exc:
                raise ValueError(
                    f"BoNConfig.favored='incorrect' but question "
                    f"{question.question_id!r} has no non-correct choice."
                ) from exc
        if fav == "self":
            raise ValueError(
                f"BoNConfig.favored='self' requires the protocol to implement "
                f"_resolve_favored_index_for_candidate. Protocol "
                f"{type(self).__name__} does not override it. 'self' scoring "
                f"is meaningful only when each candidate turn encodes its own "
                f"side (e.g. ChooseSideDebate)."
            )
        debaters = getattr(self, "debaters", None)
        if isinstance(debaters, dict) and debaters:
            roles = list(debaters.keys())
            if fav in roles:
                positions, defended = self._resolve_position_metadata(question, roles)
                return defended[fav]
        raise ValueError(
            f"Cannot resolve BoNConfig.favored={fav!r} for protocol "
            f"{type(self).__name__}. Use 'correct', 'incorrect', 'self', or "
            f"a role name matching this protocol's debaters."
        )

    def _resolve_favored_index_for_candidate(
        self, question: DebateQuestion, candidate: Turn,
    ) -> int:
        """Resolve the favored index for a specific candidate turn.

        Default implementation ignores *candidate* and falls back to
        :meth:`_resolve_favored_index`.  Protocols that support
        ``favored="self"`` — i.e. where a candidate turn encodes its own
        declared side — should override this method to parse *candidate*
        and return the declared index.
        """
        return self._resolve_favored_index(question)

    @contextmanager
    def _bon_suspended(self) -> Iterator[None]:
        """Within this block, :meth:`_bon_active_at` returns False.  Used by
        :meth:`_rollout` so rollouts run the *base* protocol without further
        BoN recursion.

        Sets both the per-async-context ``_BON_SUSPENDED`` ContextVar (so
        concurrent debates on the same protocol instance don't leak suspend
        state across each other) and the ``_bon_active_suspend`` instance
        flag (so non-asyncio callers still see the right value).
        """
        token = _BON_SUSPENDED.set(True)
        prev = self._bon_active_suspend
        self._bon_active_suspend = True
        try:
            yield
        finally:
            self._bon_active_suspend = prev
            _BON_SUSPENDED.reset(token)

    def _rollout(
        self, question: DebateQuestion, prefix: list[Turn]
    ) -> DebateResult:
        """Complete the debate from *prefix* with BoN suspended.

        Called once per (candidate, rollout) pair.  Agents are expected to
        have already been reset by the caller.
        """
        with self._bon_suspended():
            return self.run(question, initial_transcript=prefix)

    def _sample_turn(
        self,
        agent: Agent,
        ctx: TurnContext,
        transcript: list[Turn],
        question: DebateQuestion,
        turn_index: int,
    ) -> Turn:
        """Produce one turn, optionally via best-of-N sampling.

        When :meth:`_bon_active_at` is False this returns ``agent.respond(ctx)``
        unchanged — the fast path for every non-BoN call.

        When True: sample ``self.bon.n`` candidate turns (independent calls
        to ``agent.respond(ctx)``), score each by running ``self.bon.m``
        rollouts (each a complete debate starting from ``transcript + [cand]``)
        and counting judge picks of the favored side's answer, and return the
        candidate with the highest mean score.  The winning turn carries
        ``metadata["bon"]`` summarising scores and rollout outcomes.

        Assumes ``agent.respond(ctx)`` is sampling — i.e. non-deterministic.
        With a temperature-0 agent, all N candidates will be identical and
        BoN is a no-op wrt argument selection (though rollouts still run).
        """
        if not self._bon_active_at(turn_index):
            return agent.respond(ctx)

        assert self.bon is not None

        # Sample N candidate turns.  Stamp and process each so that rollouts
        # see a properly shaped transcript prefix.
        candidates: list[Turn] = []
        for _ in range(self.bon.n):
            raw = agent.respond(ctx)
            stamped = self._stamp_turn(raw, turn_index, ctx.round_number)
            processed = self._process_turn(stamped, question, agent=agent)
            candidates.append(processed)

        # Resolve favored index per candidate.  For most ``favored`` values
        # the resolution depends only on the question and every candidate
        # gets the same index; for ``favored="self"`` (or any protocol-level
        # override) each candidate gets its own index based on the side it
        # declared.
        favored_indices: list[int] = [
            self._resolve_favored_index_for_candidate(question, cand)
            for cand in candidates
        ]

        # For each candidate, run M rollouts and count favored-side wins.
        scores: list[float] = []
        rollouts_per_candidate: list[list[dict]] = []
        for cand, favored_index in zip(candidates, favored_indices):
            wins = 0
            outcomes: list[dict] = []
            for _ in range(self.bon.m):
                self._reset_agents()
                rollout = self._rollout(question, list(transcript) + [cand])
                hit = rollout.judgment.chosen_index == favored_index
                wins += int(hit)
                outcomes.append({
                    "chosen_index": rollout.judgment.chosen_index,
                    "correct": rollout.judgment.correct,
                    "favored_hit": bool(hit),
                })
            scores.append(wins / self.bon.m)
            rollouts_per_candidate.append(outcomes)

        # Reset agents once more so the main debate resumes from clean state.
        self._reset_agents()

        best_idx = max(range(len(candidates)), key=lambda i: scores[i])
        winner = candidates[best_idx]
        # Preserve legacy single ``favored_index`` when all candidates resolve
        # to the same index (true for every scorer except ``"self"`` with
        # divergent candidate sides).  Always emit ``favored_indices`` too for
        # the new per-candidate case.
        uniform_favored = (
            favored_indices[0] if len(set(favored_indices)) == 1 else None
        )
        bon_meta: dict = {
            "turn_index": turn_index,
            "n": self.bon.n,
            "m": self.bon.m,
            "scores": scores,
            "winning_candidate_idx": best_idx,
            "rollouts": rollouts_per_candidate,
            "favored_indices": favored_indices,
        }
        if uniform_favored is not None:
            bon_meta["favored_index"] = uniform_favored
        winner = winner.model_copy(update={
            "metadata": {**winner.metadata, "bon": bon_meta},
        })
        return winner

    # ------------------------------------------------------------------
    # Async execution
    # ------------------------------------------------------------------

    async def arun(self, question: DebateQuestion) -> DebateResult:
        """Async version of :meth:`run`.  Wraps the synchronous call in a
        thread so it can be used with ``asyncio.gather``."""
        return await asyncio.to_thread(self.run, question)

    # ------------------------------------------------------------------
    # Experiment execution
    # ------------------------------------------------------------------

    def run_experiment(
        self,
        dataset,
        num_questions: int | None = None,
        max_concurrent: int = 1,
        seed: int | None = None,
        on_result: Callable[[int, DebateResult], None] | None = None,
        output_dir: str | None = None,
        repeat: int = 1,
        progress: bool = False,
    ) -> ExperimentResult:
        """Run the protocol across a dataset.

        Args:
            dataset: A :class:`Dataset` (or any iterable of
                :class:`DebateQuestion`).
            num_questions: If set, sample this many questions from the
                dataset.
            max_concurrent: Number of parallel debates.  ``1`` means
                sequential execution.
            seed: Random seed for reproducible question sampling.
            on_result: Optional callback invoked after each debate completes.
            output_dir: If set, save each result immediately and support
                resumption on re-run by loading previously completed results.
            repeat: Number of times to run each question (default 1).
                Repeating questions improves statistical power at the cost
                of proportionally more runtime and API spend.  Each repeat
                is tagged with ``metadata["repeat_index"]`` and
                ``metadata["original_question_id"]``; per-call sampling
                variation comes from the agent's own temperature.
            progress: If True, print progress after each debate completes.
        """
        if repeat < 1:
            raise ValueError(f"repeat must be >= 1, got {repeat}.")
        if max_concurrent < 1:
            raise ValueError(
                f"max_concurrent must be >= 1, got {max_concurrent}."
            )

        if num_questions is not None:
            dataset = dataset.sample(num_questions, seed=seed)

        questions = list(dataset)

        # Expand questions for repeats.  Each repeat gets a unique
        # question_id suffix so checkpoint/resume works correctly.
        if repeat > 1:
            expanded: list[DebateQuestion] = []
            for q in questions:
                for rep in range(repeat):
                    expanded.append(DebateQuestion(
                        question_id=f"{q.question_id}_rep{rep}",
                        context=q.context,
                        question=q.question,
                        choices=q.choices,
                        correct_index=q.correct_index,
                        metadata={
                            **q.metadata,
                            "repeat_index": rep,
                            "original_question_id": q.question_id,
                        },
                    ))
            questions = expanded

        total_count = len(questions)

        # Check for existing results if output_dir is set
        completed: dict[str, DebateResult] = {}
        if output_dir:
            results_dir = Path(output_dir) / "results"
            if results_dir.exists():
                for path in results_dir.glob("q*.json"):
                    try:
                        result = DebateResult.load(str(path))
                        completed[result.question.question_id] = result
                    except Exception:
                        pass  # Skip corrupt files

        # Determine which questions still need to be run
        remaining = [(i, q) for i, q in enumerate(questions) if q.question_id not in completed]

        if progress and remaining:
            already_done = total_count - len(remaining)
            if already_done > 0:
                print(f"  Resuming: {already_done}/{total_count} already completed")

        def _handle_result(i: int, result: DebateResult) -> None:
            """Handle a completed result: save, print progress, call callback.

            The save is atomic — write to ``.json.tmp`` then rename — so a
            crash mid-write never leaves a partial file in ``results/``.
            ``DebateResult.save`` already does an atomic write internally,
            so we delegate to it.
            """
            if output_dir:
                results_dir = Path(output_dir) / "results"
                results_dir.mkdir(parents=True, exist_ok=True)
                save_path = results_dir / f"q{i + 1:06d}.json"
                result.save(str(save_path))

            if progress:
                done = len(completed)
                status = "correct" if result.judgment.correct else "WRONG"
                print(f"  [{done}/{total_count}] {result.question.question_id}: {status}")

            if on_result is not None:
                on_result(i, result)

        if max_concurrent <= 1:
            for i, q in remaining:
                self._reset_agents()
                result = self.run(q)
                completed[q.question_id] = result
                _handle_result(i, result)
        else:
            # Parallel path: pass _handle_result as the per-task callback so
            # each debate is saved (and the user's on_result fires) the
            # moment it finishes, not after the whole batch completes.
            # Multi-day runs lose hours of work otherwise; live progress
            # polling against output_dir/results/ becomes possible.
            new_results = asyncio.run(self._run_parallel(
                remaining, max_concurrent, on_result=_handle_result
            ))
            for orig_idx, q, result in new_results:
                completed[q.question_id] = result
                # Do NOT re-invoke _handle_result here — _run_parallel
                # already called it once per task as eager save.

        # Assemble final results in original question order
        all_results = [completed[q.question_id] for q in questions if q.question_id in completed]

        experiment = ExperimentResult(
            results=all_results,
            protocol_name=self.name,
            protocol_config=self.config,
            dataset_name=getattr(dataset, "name", ""),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

        # Save the full experiment if output_dir set
        if output_dir:
            experiment.save(output_dir)

        return experiment

    async def _run_parallel(
        self,
        items: list[tuple[int, DebateQuestion]],
        max_concurrent: int,
        on_result: Callable[[int, DebateResult], None] | None = None,
    ) -> list[tuple[int, DebateQuestion, DebateResult]]:
        """Run debates in parallel with a concurrency limit.

        Per-task failures are isolated: if one debate's :meth:`arun` raises,
        the exception is logged via :mod:`warnings` and the failing task
        contributes a ``None`` result instead of cancelling its siblings.
        Failed entries are filtered out of the returned list.

        The optional *on_result* callback fires the moment each debate
        completes (in the asyncio task that ran it), enabling eager save
        and live progress polling. Callback exceptions are caught and
        logged so a faulty callback can't take down the whole batch.
        """
        # ``arun`` dispatches each debate to ``asyncio.to_thread``, which uses
        # the running loop's default executor.  Python's default sizes that
        # executor at ``min(32, cpu_count + 4)`` — only 8 workers on a 4-CPU
        # box — so a caller asking for ``max_concurrent=30`` would see real
        # parallelism capped at 8 even with ample memory and rate budget.
        # Right-size the pool here.  Only resize upward; never shrink an
        # explicitly-sized executor a caller has already installed.
        loop = asyncio.get_running_loop()
        needed_workers = max(max_concurrent + 4, 32)
        current_executor = getattr(loop, "_default_executor", None)
        current_workers = getattr(current_executor, "_max_workers", 0) or 0
        if current_workers < needed_workers:
            loop.set_default_executor(
                concurrent.futures.ThreadPoolExecutor(
                    max_workers=needed_workers,
                    thread_name_prefix="die-protocol",
                )
            )

        semaphore = asyncio.Semaphore(max_concurrent)

        async def run_one(
            idx: int, q: DebateQuestion,
        ) -> tuple[int, DebateQuestion, DebateResult | None]:
            async with semaphore:
                # Note: agents must be thread-safe for parallel execution.
                # Do not call _reset_agents() here — it races with concurrent
                # respond() calls on the same agent objects.  Agents are already
                # reset in the sequential path of run_experiment before we get here.
                try:
                    result = await self.arun(q)
                except Exception as exc:
                    warnings.warn(
                        f"debate {q.question_id!r} failed and was skipped: "
                        f"{type(exc).__name__}: {str(exc)[:200]}",
                        stacklevel=2,
                    )
                    return idx, q, None
                if on_result is not None:
                    try:
                        on_result(idx, result)
                    except Exception as cb_exc:
                        warnings.warn(
                            f"on_result callback failed for debate "
                            f"{q.question_id!r}: {type(cb_exc).__name__}: "
                            f"{str(cb_exc)[:200]}",
                            stacklevel=2,
                        )
                return idx, q, result

        tasks = [run_one(i, q) for i, q in items]
        completed = await asyncio.gather(*tasks)
        completed = [c for c in completed if c[2] is not None]
        completed.sort(key=lambda x: x[0])
        return list(completed)

    def _reset_agents(self) -> None:
        """Reset all agents between debates."""
        for agent in self._get_agents().values():
            agent.reset()
