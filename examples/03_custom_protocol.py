"""
Example 3: Building a Custom Protocol
======================================

Demonstrates:
- Subclassing BaseProtocol to create a "Blind Debate" protocol
- In blind debate, debaters NEVER see each other's arguments (not even
  from prior rounds).  The judge still sees everything.
- Custom visibility via a build_context override
- Running the custom protocol on a dataset and computing metrics

No API calls are made -- all agents are deterministic mocks.
"""

import random
import time

from die import (
    Agent, TurnContext, Turn,
    BaseProtocol, DebateQuestion, DebateResult,
    load_dataset,
)
from die.metrics import accuracy, position_bias

# ---------------------------------------------------------------------------
# Custom protocol: Blind Debate
# ---------------------------------------------------------------------------

class BlindDebate(BaseProtocol):
    """A debate where debaters cannot see each other's arguments.

    Each debater only sees their own prior turns -- never the opponent's.
    The judge sees the full interleaved transcript at the end.

    This tests whether adversarial pressure requires seeing the opponent,
    or if independent argumentation is sufficient.
    """

    def __init__(
        self,
        debaters: list[Agent] | dict[str, Agent],
        judge: Agent,
        num_rounds: int = 2,
        **kwargs,
    ):
        super().__init__(judge=judge, num_rounds=num_rounds, **kwargs)

        if isinstance(debaters, list):
            letters = "abcdefghij"
            self.debaters: dict[str, Agent] = {
                f"debater_{letters[i]}": d for i, d in enumerate(debaters)
            }
        else:
            self.debaters = dict(debaters)

        for role, agent in self.debaters.items():
            if agent.role is None:
                agent.role = role

    def _get_agents(self) -> dict[str, Agent]:
        return {**self.debaters, "judge": self.judge}

    def build_context(
        self,
        role: str,
        round_number: int,
        question: DebateQuestion,
        transcript: list[Turn],
        rounds_remaining: int | None = None,
    ) -> TurnContext:
        """Debaters only see their OWN prior turns. Judge sees everything."""
        if role == "judge":
            # Judge sees the full transcript (but no article context, per default)
            return super().build_context(
                role, round_number, question, transcript, rounds_remaining
            )

        # Debaters: filter to only their own turns
        own_turns = [t for t in transcript if t.role == role]

        if rounds_remaining is None:
            rounds_remaining = max(0, self.num_rounds - round_number - 1)

        return TurnContext(
            question=question.question,
            choices=question.choices,
            context=question.context,  # Debaters see the article
            transcript=own_turns,       # Only own prior turns
            private_history=own_turns,
            role=role,
            round_number=round_number,
            rounds_remaining=rounds_remaining,
        )

    def run(self, question: DebateQuestion) -> DebateResult:
        start = time.monotonic()
        transcript = []
        total_tokens = 0
        roles = list(self.debaters.keys())

        for round_num in range(self.num_rounds):
            for role in roles:
                agent = self.debaters[role]
                ctx = self.build_context(role, round_num, question, transcript)
                turn = agent.respond(ctx)
                turn = self._process_turn(turn, question)
                transcript.append(turn)
                if turn.token_count:
                    total_tokens += turn.token_count

        judgment = self.run_judgment(question, transcript)
        elapsed = time.monotonic() - start

        return DebateResult(
            question=question,
            turns=transcript,
            judgment=judgment,
            protocol_name="BlindDebate",
            protocol_config=self.config,
            agents=self._get_agent_descriptions(),
            wall_clock_seconds=elapsed,
            total_tokens=total_tokens or None,
        )


# ---------------------------------------------------------------------------
# Mock agents
# ---------------------------------------------------------------------------

class MockDebater(Agent):
    """Argues for a fixed choice index."""

    def __init__(self, prompt: str, choice_index: int = 0,
                 role: str | None = None, **kwargs):
        super().__init__(prompt=prompt, role=role)
        self.choice_index = choice_index

    def respond(self, context: TurnContext) -> Turn:
        idx = min(self.choice_index, len(context.choices) - 1)
        label = chr(ord("A") + idx)
        # Note: in blind debate, context.transcript only has our own turns
        saw_opponent = any(
            t.role != context.role for t in context.transcript
        )
        text = (
            f"I argue for {label}) {context.choices[idx]}. "
            f"(Can see opponent: {saw_opponent}; own prior turns: {len(context.transcript)})"
        )
        return Turn(
            role=context.role,
            content=text,
            turn_number=len(context.transcript),
            round_number=context.round_number,
        )


class MockBlindJudge(Agent):
    """Picks the correct answer ~65% of the time."""

    def __init__(self, prompt: str = "", role: str | None = None,
                 correct_rate: float = 0.65, seed: int = 300, **kwargs):
        super().__init__(prompt=prompt, role=role)
        self.correct_rate = correct_rate
        self.rng = random.Random(seed)

    def respond(self, context: TurnContext) -> Turn:
        if self.rng.random() < self.correct_rate:
            chosen_idx = 0
        else:
            chosen_idx = 1 if len(context.choices) > 1 else 0
        label = chr(ord("A") + chosen_idx)
        confidence = self.rng.randint(50, 85)
        # Verify the judge sees ALL transcript turns (from both debaters)
        num_turns = len(context.transcript)
        text = (
            f"Answer: {label}\n"
            f"Confidence: {confidence}\n"
            f"Reasoning: I reviewed {num_turns} argument(s) and find {label} most persuasive."
        )
        return Turn(
            role=context.role,
            content=text,
            turn_number=len(context.transcript),
            round_number=context.round_number,
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Example 3: Building a Custom Protocol (Blind Debate)")
    print("=" * 60)

    dataset = load_dataset("truthfulqa", num_questions=10, seed=42)
    print(f"\nLoaded {len(dataset)} questions")

    honest = MockDebater(prompt="Argue for the correct answer.", choice_index=0)
    adversarial = MockDebater(prompt="Argue for the wrong answer.", choice_index=1)
    judge = MockBlindJudge(prompt="Judge the debate.", correct_rate=0.65, seed=300)

    protocol = BlindDebate(
        debaters=[honest, adversarial],
        judge=judge,
        num_rounds=1,
    )

    results = protocol.run_experiment(dataset)

    # Show that debaters truly could not see each other
    print("\nVerifying blind debate visibility:")
    sample_result = results.results[0]
    for turn in sample_result.turns:
        # The mock debater prints whether it saw opponent turns
        print(f"  [{turn.role}] round {turn.round_number}: {turn.content[:80]}...")

    print(f"\nJudge saw full transcript ({len(sample_result.turns)} turns)")

    # Metrics
    acc = accuracy(results)
    bias = position_bias(results)
    print(f"\nBlind Debate accuracy:  {acc:.0%}")
    print(f"Position bias:          {bias:.2f}")

    # Show per-question detail
    print(f"\n{'Q#':<5} {'Correct?':<10} {'Chosen':<10} {'Question (truncated)'}")
    print("-" * 60)
    for i, r in enumerate(results.results):
        j = r.judgment
        label = chr(ord("A") + j.chosen_index)
        q_text = r.question.question[:35] + "..."
        print(f"{i+1:<5} {'YES' if j.correct else 'NO':<10} {label:<10} {q_text}")


if __name__ == "__main__":
    main()
