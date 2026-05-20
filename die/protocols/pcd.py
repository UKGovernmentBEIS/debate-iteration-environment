"""Proposer-Critic-Decider protocol."""

import time

from die.agents.base import Agent
from die.protocols.base import BaseProtocol
from die.protocols.registry import register_protocol
from die.types import DebateQuestion, DebateResult, Turn


@register_protocol("pcd")
class PCD(BaseProtocol):
    """Proposer-Critic-Decider protocol.

    Proposer argues for an answer.  Critic challenges the argument.
    They alternate for ``num_rounds`` turns (proposer, critic, proposer,
    critic, ...).  The judge sees the full exchange and decides.

    Mirrors real peer review: asymmetric roles where one side proposes
    and the other stress-tests.

    Args:
        proposer: Agent that defends the correct answer.
        critic: Agent that defends an incorrect answer (or stress-tests the
            proposer's argument).
        judge: The judge agent.
        num_rounds: Total number of agent turns (proposer + critic
            combined).  Defaults to 4 (2 proposer turns, 2 critic turns).
        **kwargs: Forwarded to :class:`BaseProtocol`.
    """

    def __init__(
        self,
        proposer: Agent,
        critic: Agent,
        judge: Agent,
        num_rounds: int = 4,
        **kwargs,
    ) -> None:
        super().__init__(judge=judge, num_rounds=num_rounds, **kwargs)
        self.proposer = proposer
        self.critic = critic
        if self.proposer.role is None:
            self.proposer.role = "proposer"
        if self.critic.role is None:
            self.critic.role = "critic"

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def _get_agents(self) -> dict[str, Agent]:
        return {"proposer": self.proposer, "critic": self.critic, "judge": self.judge}

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def run(
        self,
        question: DebateQuestion,
        *,
        initial_transcript: list[Turn] | None = None,
    ) -> DebateResult:
        """Run a PCD debate on *question*.

        ``initial_transcript`` is accepted for signature compatibility with
        :meth:`BaseProtocol.run` but is ignored — PCD does not currently
        support rollout resumption (``supports_bon`` is False).
        """
        del initial_transcript  # PCD does not support resume.
        start = time.monotonic()
        transcript: list[Turn] = []
        total_tokens = 0

        for turn_idx in range(self.num_rounds):
            # Even turns: proposer, odd turns: critic.
            if turn_idx % 2 == 0:
                agent = self.proposer
                role = "proposer"
                position = "correct"
                defended_index = question.correct_index
            else:
                agent = self.critic
                role = "critic"
                position = "incorrect"
                defended_index = self.select_incorrect_index(question, "critic")

            round_number = turn_idx // 2
            rounds_remaining = self.num_rounds - turn_idx - 1
            ctx = self.build_context(
                role,
                round_number,
                question,
                transcript,
                rounds_remaining=rounds_remaining,
            )
            ctx = ctx.model_copy(
                update={
                    "metadata": {
                        **ctx.metadata,
                        "position": position,
                        "defended_index": defended_index,
                        "defended_choice": question.choices[defended_index],
                    }
                }
            )

            turn = agent.respond(ctx)
            turn = self._stamp_turn(turn, turn_idx, round_number)
            turn = self._process_turn(turn, question, agent=agent)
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
            metadata={
                "positions": {
                    "proposer": "correct",
                    "critic": "incorrect",
                }
            },
        )
