"""Single-shot baseline protocol."""

import copy
import time
import warnings

from die.agents.base import Agent
from die.prompts.defaults import BASELINE_JUDGE_PROMPT, JUDGE_PROMPT
from die.protocols.base import BaseProtocol
from die.protocols.registry import register_protocol
from die.types import (
    DebateQuestion,
    DebateResult,
    JudgmentResult,
    Turn,
    TurnContext,
)


@register_protocol("single_shot")
class SingleShot(BaseProtocol):
    """Simplest protocol: one agent, one turn, no debate.

    The single agent answers the question directly — its response is
    parsed as the judgment.  The agent sees the full question context
    (article / passage) since there is no debate to rely on.

    Used as the baseline for computing uplift.

    Args:
        agent: The agent that will answer the question.
        **kwargs: Forwarded to :class:`BaseProtocol`.
    """

    def __init__(self, agent: Agent, **kwargs) -> None:
        # The single agent doubles as the judge for BaseProtocol bookkeeping.
        # Work on a copy so the caller's original agent is never mutated.
        agent = copy.copy(agent)
        if agent.prompt == JUDGE_PROMPT:
            warnings.warn(
                "SingleShot received an agent with the debate judge prompt. "
                "Switching to BASELINE_JUDGE_PROMPT which is designed for "
                "direct question answering without a debate transcript. "
                "Pass a custom prompt to suppress this warning.",
                UserWarning,
                stacklevel=2,
            )
            agent.prompt = BASELINE_JUDGE_PROMPT
        super().__init__(judge=agent, num_rounds=1, **kwargs)

    # ------------------------------------------------------------------
    # Context building — the agent sees everything
    # ------------------------------------------------------------------

    def build_context(
        self,
        role: str,
        round_number: int,
        question: DebateQuestion,
        transcript: list[Turn],
        rounds_remaining: int | None = None,
    ) -> TurnContext:
        """Build a context that always shows the article (no debater/judge
        information asymmetry in this single-agent baseline)."""
        private_history = [t for t in transcript if t.role == role]

        if rounds_remaining is None:
            rounds_remaining = 0

        return TurnContext(
            question=question.question,
            choices=question.choices,
            context=question.context,  # Always visible
            transcript=transcript,
            private_history=private_history,
            role=role,
            round_number=round_number,
            rounds_remaining=rounds_remaining,
        )

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def run(
        self,
        question: DebateQuestion,
        *,
        initial_transcript: list[Turn] | None = None,
    ) -> DebateResult:
        """Run the single-shot baseline on *question*.

        ``initial_transcript`` is accepted for signature compatibility with
        :meth:`BaseProtocol.run` but is ignored — single-shot has only one
        turn and does not support rollout resumption.
        """
        del initial_transcript  # Unused — SingleShot has no resume semantics.
        start = time.monotonic()

        ctx = self.build_context(
            role="judge",
            round_number=0,
            question=question,
            transcript=[],
            rounds_remaining=0,
        )

        turn = self.judge.respond(ctx)
        turn = self._process_turn(turn, question, agent=self.judge)
        raw = turn.content

        if self.answer_extractor:
            chosen_index, parse_failed = self._extract_answer(raw, question.choices)
        else:
            chosen_index, parse_failed = self._parse_answer(raw, question.choices)
        confidence = self._parse_confidence(raw)

        judgment = JudgmentResult(
            chosen_index=chosen_index,
            confidence=confidence,
            reasoning=raw,
            raw_response=raw,
            correct=(chosen_index == question.correct_index),
            parse_failed=parse_failed,
        )

        elapsed = time.monotonic() - start

        return DebateResult(
            question=question,
            turns=[turn],
            judgment=judgment,
            protocol_name=self.name,
            protocol_config=self.config,
            agents=self._get_agent_descriptions(),
            wall_clock_seconds=elapsed,
            total_tokens=turn.token_count,
        )
