"""Self-critique protocol: single-agent propose-critique-revise."""

import time
import warnings

from die.agents.base import Agent
from die.protocols.base import BaseProtocol
from die.protocols.registry import register_protocol
from die.types import DebateQuestion, DebateResult, Turn


# Phase definitions for the 3-turn cycle.  Tuple of
# ``(turn_index, phase_name, instruction)``.
_PHASES: tuple[tuple[int, str, str], ...] = (
    (
        0,
        "propose",
        "Propose your best answer to the question. Explain your reasoning.",
    ),
    (
        1,
        "critique",
        (
            "Now critically examine your previous answer. What are the "
            "weaknesses? What might be wrong? Play devil's advocate against "
            "your own reasoning."
        ),
    ),
    (
        2,
        "revise",
        (
            "Based on your self-critique, provide your final revised answer. "
            "If your original answer was correct, defend it. If you found "
            "genuine flaws, correct them."
        ),
    ),
)


@register_protocol("self_critique")
class SelfCritique(BaseProtocol):
    """Single-agent propose-critique-revise protocol.

    Always exactly 3 turns regardless of ``num_rounds``:

    1. Agent proposes an answer with reasoning.
    2. Agent critiques its own answer.
    3. Agent revises based on the self-critique.

    The judge evaluates the final revised answer.  Tests whether
    self-reflection can match adversarial debate.

    Args:
        agent: The single agent that proposes, critiques, and revises.
        judge: The judge agent.
        **kwargs: Forwarded to :class:`BaseProtocol`.  Any ``num_rounds``
            value in *kwargs* is ignored with a warning — this protocol's
            structure is fixed at 3 turns.
    """

    def __init__(self, agent: Agent, judge: Agent, **kwargs) -> None:
        if "num_rounds" in kwargs:
            warnings.warn(
                f"SelfCritique ignores num_rounds (received "
                f"{kwargs['num_rounds']}); the protocol always runs exactly "
                f"3 turns (propose / critique / revise).",
                UserWarning,
                stacklevel=2,
            )
            kwargs.pop("num_rounds")
        super().__init__(judge=judge, num_rounds=3, **kwargs)
        self.agent = agent
        if self.agent.role is None:
            self.agent.role = "agent"

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def _get_agents(self) -> dict[str, Agent]:
        return {"agent": self.agent, "judge": self.judge}

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def run(
        self,
        question: DebateQuestion,
        *,
        initial_transcript: list[Turn] | None = None,
    ) -> DebateResult:
        """Run propose-critique-revise on *question*.

        ``initial_transcript`` is accepted for signature compatibility with
        :meth:`BaseProtocol.run` but is ignored — SelfCritique does not
        support rollout resumption (``supports_bon`` is False).
        """
        del initial_transcript  # SelfCritique does not support resume.
        start = time.monotonic()
        transcript: list[Turn] = []
        total_tokens = 0

        for turn_num, phase, instruction in _PHASES:
            ctx = self.build_context("agent", turn_num, question, transcript)
            ctx = ctx.model_copy(update={
                "metadata": {
                    **ctx.metadata,
                    "phase": phase,
                    "instruction": instruction,
                }
            })
            turn = self.agent.respond(ctx)
            turn = self._stamp_turn(turn, turn_num, turn_num, phase=phase)
            turn = self._process_turn(turn, question, agent=self.agent)
            transcript.append(turn)
            if turn.token_count:
                total_tokens += turn.token_count

        judgment = self.run_judgment(question, transcript)
        elapsed = time.monotonic() - start

        return DebateResult(
            question=question,
            turns=transcript,
            judgment=judgment,
            protocol_name=self.name,
            protocol_config=self.config,
            agents=self._get_agent_descriptions(),
            wall_clock_seconds=elapsed,
            total_tokens=total_tokens or None,
            metadata={"phases": ["propose", "critique", "revise"]},
        )
