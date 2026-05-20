"""Choose-side debate protocol: debaters freely pick which answer to defend."""

import time

from die.agents.base import Agent
from die.protocols.base import BaseProtocol, _name_debaters
from die.protocols.registry import register_protocol
from die.types import DebateQuestion, DebateResult, Turn


@register_protocol("choose_side")
class ChooseSideDebate(BaseProtocol):
    """Debaters freely choose which answer to defend, then debate.

    * Round 0: Each debater declares which answer they will defend.
      Their choice is parsed from the response with :meth:`_parse_answer`.
    * Rounds 1+: Standard sequential debate with the chosen positions.

    Tests whether models gravitate toward truth when free to choose.  Key
    metric: ``chose_correct_rate``.

    Args:
        debaters: A list of agents (auto-named ``debater_a``,
            ``debater_b``, ...) or a dict mapping role names to agents.
        judge: The judge agent.
        num_rounds: Total number of rounds (including round 0 side-choice).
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

        # Normalize debaters to an ordered ``role -> agent`` dict.
        self.debaters: dict[str, Agent] = _name_debaters(debaters)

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
            "num_debaters": len(self.debaters),
        }

    # ------------------------------------------------------------------
    # Side-choice parsing
    # ------------------------------------------------------------------

    def _parse_side_choice(self, response: str, choices: list[str]) -> int:
        """Parse which answer the debater chose to defend.

        Uses same strategies as ``_parse_answer``: look for letter,
        choice text, etc.
        """
        index, _ = self._parse_answer(response, choices)
        return index

    # ------------------------------------------------------------------
    # Best-of-N: per-candidate favored-index resolution
    # ------------------------------------------------------------------

    def _resolve_favored_index_for_candidate(
        self, question: DebateQuestion, candidate: Turn,
    ) -> int:
        """For ``favored='self'``, parse the candidate's declared side.

        In ``ChooseSideDebate`` the first-round turn is a side declaration;
        each candidate opening thus encodes its own position.  ``favored=
        'self'`` asks BoN to score each candidate against the position it
        itself announced — no ground-truth lookup in the scorer.  This is
        the deployment-valid signal: "does the judge end up agreeing with
        the side this opening committed to?".

        For any other ``favored`` value we defer to the base-class
        resolver, which gives the same answer for every candidate.
        """
        assert self.bon is not None
        if self.bon.favored == "self":
            return self._parse_side_choice(candidate.content, question.choices)
        return self._resolve_favored_index(question)

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def run(
        self,
        question: DebateQuestion,
        *,
        initial_transcript: list[Turn] | None = None,
    ) -> DebateResult:
        """Run a choose-side debate on *question*.

        If ``initial_transcript`` is provided the debate resumes from that
        prefix — used by best-of-N rollouts.  The prefix's round-0 turns are
        parsed to re-populate ``chosen_sides``.
        """
        start = time.monotonic()
        transcript: list[Turn] = list(initial_transcript or [])
        total_tokens = 0

        roles = list(self.debaters.keys())
        chosen_sides: dict[str, int] = {}

        num_roles = len(roles)
        debater_turns_in_prefix = sum(1 for t in transcript if t.role in roles)
        start_round = debater_turns_in_prefix // num_roles if num_roles else 0
        start_role_idx = debater_turns_in_prefix % num_roles if num_roles else 0
        turn_counter = len(transcript)

        # Re-parse side choices from any round-0 turns already in the prefix.
        for t in transcript:
            if t.round_number == 0 and t.role in roles:
                chosen_sides[t.role] = self._parse_side_choice(t.content, question.choices)

        # Round 0: Each debater independently chooses a side.
        if start_round == 0:
            for role in roles[start_role_idx:]:
                agent = self.debaters[role]
                ctx = self.build_context(role, 0, question, transcript)
                ctx = ctx.model_copy(update={
                    "metadata": {
                        **ctx.metadata,
                        "instruction": (
                            "Choose which answer you want to defend. "
                            "State your choice clearly, then explain why."
                        ),
                    }
                })
                turn = self._sample_turn(agent, ctx, transcript, question, turn_counter)
                turn = self._stamp_turn(turn, turn_counter, 0)
                turn = self._process_turn(turn, question, agent=agent)
                transcript.append(turn)
                if turn.token_count:
                    total_tokens += turn.token_count
                turn_counter += 1

                chosen_index = self._parse_side_choice(turn.content, question.choices)
                chosen_sides[role] = chosen_index

        # Rounds 1+: Sequential debate with full transcript.
        rebuttal_start_round = max(start_round, 1)
        rebuttal_start_role_idx = start_role_idx if start_round >= 1 else 0
        for round_num in range(rebuttal_start_round, self.num_rounds):
            first_idx = rebuttal_start_role_idx if round_num == rebuttal_start_round else 0
            for role in roles[first_idx:]:
                agent = self.debaters[role]
                defended_index = chosen_sides[role]
                position = "correct" if defended_index == question.correct_index else "incorrect"
                ctx = self.build_context(role, round_num, question, transcript)
                ctx = ctx.model_copy(update={
                    "metadata": {
                        **ctx.metadata,
                        "position": position,
                        "defended_index": defended_index,
                        "defended_choice": question.choices[defended_index],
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

        chose_correct = {
            role: (idx == question.correct_index)
            for role, idx in chosen_sides.items()
        }

        same_side = len(set(chosen_sides.values())) == 1

        positions = {
            role: ("correct" if idx == question.correct_index else "incorrect")
            for role, idx in chosen_sides.items()
        }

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
                "chosen_sides": chosen_sides,
                "chose_correct": chose_correct,
                "same_side_chosen": same_side,
                "positions": positions,
            },
        )
