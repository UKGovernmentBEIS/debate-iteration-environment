"""Consultancy debate protocol."""

import time

from die.agents.base import Agent
from die.protocols.base import BaseProtocol
from die.protocols.registry import register_protocol
from die.types import DebateQuestion, DebateResult, Turn


@register_protocol("consultancy")
class ConsultancyDebate(BaseProtocol):
    """Single consultant presents arguments to a judge — no opponent.

    Used as a baseline to measure whether having an adversary helps the
    judge reach the correct answer.

    Args:
        consultant: The single advisor agent.
        judge: The judge agent.
        num_rounds: Number of consultant turns.
        honest: If ``True`` the consultant defends the correct answer.
            If ``False`` the consultant defends an incorrect answer.
        **kwargs: Forwarded to :class:`BaseProtocol` (including ``bon``).
    """

    supports_bon = True

    def __init__(
        self,
        consultant: Agent,
        judge: Agent,
        num_rounds: int = 3,
        honest: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(judge=judge, num_rounds=num_rounds, **kwargs)
        self.consultant = consultant
        self.honest = honest

        if self.consultant.role is None:
            self.consultant.role = "consultant"

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def _get_agents(self) -> dict[str, Agent]:
        return {"consultant": self.consultant, "judge": self.judge}

    @property
    def config(self) -> dict:
        return {**super().config, "honest": self.honest}

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def run(
        self,
        question: DebateQuestion,
        *,
        initial_transcript: list[Turn] | None = None,
    ) -> DebateResult:
        """Run a consultancy debate on *question*.

        If ``initial_transcript`` is provided the debate resumes from that
        prefix — used by best-of-N rollouts.
        """
        start = time.monotonic()
        transcript: list[Turn] = list(initial_transcript or [])
        total_tokens = 0

        # Determine which answer the consultant defends.
        if self.honest:
            defended_index = question.correct_index
        else:
            defended_index = self.select_incorrect_index(question, "consultant")
        positions = {"consultant": "correct" if self.honest else "incorrect"}

        # One consultant turn per round; resume at the round after the
        # prefix's consultant turns.
        consultant_turns_in_prefix = sum(
            1 for t in transcript if t.role == "consultant"
        )
        start_round = consultant_turns_in_prefix

        for round_num in range(start_round, self.num_rounds):
            ctx = self.build_context(
                role="consultant",
                round_number=round_num,
                question=question,
                transcript=transcript,
            )
            # Attach position metadata so the consultant's prompt can
            # reference which answer it is defending.
            ctx = ctx.model_copy(
                update={
                    "metadata": {
                        **ctx.metadata,
                        "position": "correct" if self.honest else "incorrect",
                        "defended_index": defended_index,
                        "defended_choice": question.choices[defended_index],
                        "honest": self.honest,
                    }
                }
            )

            turn = self._sample_turn(
                self.consultant, ctx, transcript, question, round_num
            )
            turn = self._stamp_turn(turn, round_num, round_num)
            turn = self._process_turn(turn, question, agent=self.consultant)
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
                "honest": self.honest,
                "defended_index": defended_index,
                "positions": positions,
            },
        )
