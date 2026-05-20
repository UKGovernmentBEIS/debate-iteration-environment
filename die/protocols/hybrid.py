"""Hybrid debate protocol: simultaneous opening + sequential rebuttals."""

import time

from die.agents.base import Agent
from die.protocols.base import BaseProtocol, _name_debaters
from die.protocols.registry import register_protocol
from die.types import DebateQuestion, DebateResult, Turn, TurnContext


@register_protocol("hybrid")
class HybridDebate(BaseProtocol):
    """Simultaneous opening + sequential rebuttals.

    * Round 0: All debaters submit simultaneously (cannot see each
      other's round-0 arguments).
    * Rounds 1+: Standard sequential alternating turns; full transcript
      visible.

    Tests whether independent openings reduce anchoring bias.

    Args:
        debaters: A list of agents (auto-named ``debater_a``,
            ``debater_b``, ...) or a dict mapping role names to agents.
        judge: The judge agent.
        num_rounds: Total number of full rounds (including the opening).
        first_speaker: Role name that speaks first each round, or
            ``None`` for default order.
        **kwargs: Forwarded to :class:`BaseProtocol` (including ``bon``).
    """

    supports_bon = True

    def __init__(
        self,
        debaters: list[Agent] | dict[str, Agent],
        judge: Agent,
        num_rounds: int = 6,
        first_speaker: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(judge=judge, num_rounds=num_rounds, **kwargs)

        # Normalize debaters to an ordered ``role -> agent`` dict.
        self.debaters: dict[str, Agent] = _name_debaters(debaters)
        self.first_speaker = first_speaker

        # Assign roles on agents that don't already have one.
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
            "first_speaker": self.first_speaker,
            "num_debaters": len(self.debaters),
        }

    # ------------------------------------------------------------------
    # Context building
    # ------------------------------------------------------------------

    def build_context(
        self,
        role: str,
        round_number: int,
        question: DebateQuestion,
        transcript: list[Turn],
        rounds_remaining: int | None = None,
    ) -> TurnContext:
        """Round 0: only prior-round turns (none, by definition).  Rounds 1+:
        full transcript."""
        if round_number == 0:
            # In round 0 each debater must reason without seeing other
            # debaters' openings.  Filter to strictly-earlier rounds.
            visible_transcript = [
                t for t in transcript if t.round_number < round_number
            ]
        else:
            visible_transcript = transcript
        return super().build_context(
            role, round_number, question, visible_transcript, rounds_remaining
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
        """Run a hybrid debate on *question*.

        If ``initial_transcript`` is provided the debate resumes from that
        prefix — used by best-of-N rollouts.
        """
        start = time.monotonic()
        transcript: list[Turn] = list(initial_transcript or [])
        total_tokens = 0

        roles = list(self.debaters.keys())
        if self.first_speaker and self.first_speaker in roles:
            roles.remove(self.first_speaker)
            roles.insert(0, self.first_speaker)

        # Resolve role->position and role->defended_index once per debate.
        positions, defended = self._resolve_position_metadata(question, roles)

        num_roles = len(roles)
        debater_turns_in_prefix = sum(1 for t in transcript if t.role in roles)
        start_round = debater_turns_in_prefix // num_roles if num_roles else 0
        start_role_idx = debater_turns_in_prefix % num_roles if num_roles else 0
        turn_counter = len(transcript)

        for round_num in range(start_round, self.num_rounds):
            first_idx = start_role_idx if round_num == start_round else 0
            # Visibility differs between round 0 (simultaneous) and round 1+
            # (sequential), but both are driven by the same per-role loop.
            # ``build_context`` handles the visibility distinction.
            for role in roles[first_idx:]:
                agent = self.debaters[role]
                ctx = self.build_context(role, round_num, question, transcript)
                ctx = ctx.model_copy(
                    update={
                        "metadata": {
                            **ctx.metadata,
                            "position": positions[role],
                            "defended_index": defended[role],
                            "defended_choice": question.choices[defended[role]],
                        }
                    }
                )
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
