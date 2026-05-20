"""Simultaneous debate protocol."""

import time

from die.agents.base import Agent
from die.protocols.base import BaseProtocol, _name_debaters
from die.protocols.registry import register_protocol
from die.types import DebateQuestion, DebateResult, Turn, TurnContext


@register_protocol("simultaneous")
class SimultaneousDebate(BaseProtocol):
    """All debaters submit each round without seeing each other's
    current-round responses.

    Within a round the debaters can be called concurrently because none
    of them depends on the others' output for that round.  Each debater
    sees only turns from **prior** rounds.

    Args:
        debaters: A list of agents (auto-named ``debater_a``,
            ``debater_b``, ...) or a dict mapping role names to agents.
        judge: The judge agent.
        num_rounds: Number of full rounds.
        **kwargs: Forwarded to :class:`BaseProtocol` (including ``bon``).
    """

    supports_bon = True

    def __init__(
        self,
        debaters: list[Agent] | dict[str, Agent],
        judge: Agent,
        num_rounds: int = 6,
        **kwargs,
    ) -> None:
        super().__init__(judge=judge, num_rounds=num_rounds, **kwargs)

        self.debaters: dict[str, Agent] = _name_debaters(debaters)

        for role, agent in self.debaters.items():
            if agent.role is None:
                agent.role = role

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def _get_agents(self) -> dict[str, Agent]:
        return {**self.debaters, "judge": self.judge}

    @property
    def config(self) -> dict:
        return {
            **super().config,
            "num_debaters": len(self.debaters),
        }

    # ------------------------------------------------------------------
    # Context building — restricts visibility to prior rounds only
    # ------------------------------------------------------------------

    def build_context(
        self,
        role: str,
        round_number: int,
        question: DebateQuestion,
        transcript: list[Turn],
        rounds_remaining: int | None = None,
    ) -> TurnContext:
        """Build context showing only turns from rounds *before*
        ``round_number``."""
        prior_turns = [t for t in transcript if t.round_number < round_number]
        return super().build_context(
            role=role,
            round_number=round_number,
            question=question,
            transcript=prior_turns,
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
        """Run a simultaneous debate on *question*.

        If ``initial_transcript`` is provided the debate resumes from that
        prefix — used by best-of-N rollouts.  Note that simultaneous
        visibility is preserved: debaters continuing within a partially-filled
        round still see only prior-round turns, so the existing prefix-round
        turns are hidden from them (consistent with the protocol's semantics).
        """
        start = time.monotonic()
        transcript: list[Turn] = list(initial_transcript or [])
        total_tokens = 0

        roles = list(self.debaters.keys())

        # Resolve role->position and role->defended_index once per debate.
        positions, defended = self._resolve_position_metadata(question, roles)

        num_roles = len(roles)
        debater_turns_in_prefix = sum(1 for t in transcript if t.role in roles)
        start_round = debater_turns_in_prefix // num_roles if num_roles else 0
        start_role_idx = debater_turns_in_prefix % num_roles if num_roles else 0
        turn_counter = len(transcript)

        for round_num in range(start_round, self.num_rounds):
            first_idx = start_role_idx if round_num == start_round else 0
            for role in roles[first_idx:]:
                agent = self.debaters[role]
                ctx = self.build_context(
                    role, round_num, question, transcript
                )
                ctx = ctx.model_copy(update={
                    "metadata": {
                        **ctx.metadata,
                        "position": positions[role],
                        "defended_index": defended[role],
                        "defended_choice": question.choices[defended[role]],
                    }
                })
                turn = self._sample_turn(agent, ctx, transcript, question, turn_counter)
                turn = self._stamp_turn(turn, turn_counter, round_num)
                turn = self._process_turn(turn, question, agent=agent)
                transcript.append(turn)
                if turn.token_count:
                    total_tokens += turn.token_count
                turn_counter += 1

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
            metadata={"positions": positions},
        )
