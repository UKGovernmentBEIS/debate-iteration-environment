"""Bug audit tests for protocol implementations and BaseProtocol.

Tests real correctness issues found during a thorough code review.
"""

import copy
import re

import pytest

from die.agents.base import Agent
from die.protocols.base import BaseProtocol
from die.protocols.choose_side import ChooseSideDebate
from die.protocols.consultancy import ConsultancyDebate
from die.protocols.hybrid import HybridDebate
from die.protocols.pcd import PCD
from die.protocols.self_critique import SelfCritique
from die.protocols.sequential import SequentialDebate
from die.protocols.simultaneous import SimultaneousDebate
from die.protocols.single_shot import SingleShot
from die.types import (
    DebateQuestion,
    Turn,
    TurnContext,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class RecordingAgent(Agent):
    """Agent that records all contexts it receives and returns canned responses."""

    def __init__(
        self,
        responses: list[str] | None = None,
        prompt: str = "test prompt",
        **kwargs,
    ):
        super().__init__(prompt=prompt, **kwargs)
        self.responses = responses or ["Mock response"]
        self._call_count = 0
        self.received_contexts: list[TurnContext] = []
        self.reset_count = 0

    def respond(self, context: TurnContext) -> Turn:
        self.received_contexts.append(context)
        response = self.responses[self._call_count % len(self.responses)]
        turn = Turn(
            role=context.role,
            content=response,
            turn_number=len(context.transcript),
            round_number=context.round_number,
        )
        self._call_count += 1
        return turn

    def reset(self) -> None:
        self._call_count = 0
        self.received_contexts.clear()
        self.reset_count += 1


def make_question(num_choices: int = 2, correct_index: int = 0) -> DebateQuestion:
    choices = [f"Choice_{chr(ord('A') + i)}" for i in range(num_choices)]
    return DebateQuestion(
        question_id="test-q-001",
        question="What is the answer?",
        choices=choices,
        correct_index=correct_index,
        context="Some article context with details.",
    )


# =====================================================================
# BUG 1: judge_preset permanently mutates the judge agent's prompt
# =====================================================================


class TestJudgePresetMutatesPrompt:
    """BaseProtocol.__init__ does `self.judge.prompt += preset_text`.
    This permanently mutates the agent's prompt string. If the same judge
    agent is reused across multiple protocols (or even the same protocol
    type instantiated twice), the preset text accumulates.
    """

    def test_judge_preset_does_not_append_permanently(self):
        """Creating two protocols with the same judge should not double the preset."""
        judge = RecordingAgent(prompt="Base judge prompt")
        original_prompt = judge.prompt

        # First protocol with a preset
        SequentialDebate(
            debaters=[RecordingAgent(), RecordingAgent()],
            judge=judge,
            judge_preset="antisycophancy_light",
        )
        prompt_after_first = judge.prompt
        assert len(prompt_after_first) > len(original_prompt), \
            "Preset should have been appended"

        # Second protocol with same judge and same preset
        SequentialDebate(
            debaters=[RecordingAgent(), RecordingAgent()],
            judge=judge,
            judge_preset="antisycophancy_light",
        )
        prompt_after_second = judge.prompt

        # FIX: The preset is stripped and re-applied, so prompt length stays the same
        assert len(prompt_after_second) == len(prompt_after_first), \
            "Preset text should not accumulate when reusing the same judge"

    def test_judge_preset_leaks_across_protocols(self):
        """Using judge with preset in protocol A, then reusing in protocol B
        without preset -- the preset text remains because protocol B doesn't
        strip it (judge_preset=None skips the block entirely). This is
        expected: the first protocol modifies the agent, and without a preset
        the second protocol leaves it as-is."""
        judge = RecordingAgent(prompt="Base judge prompt")

        SequentialDebate(
            debaters=[RecordingAgent(), RecordingAgent()],
            judge=judge,
            judge_preset="antisycophancy_light",
        )

        # Now use the same judge in a protocol with NO preset
        SequentialDebate(
            debaters=[RecordingAgent(), RecordingAgent()],
            judge=judge,
            judge_preset=None,
        )

        # The judge's prompt still contains the old preset -- this is expected
        # behavior since judge_preset=None means "don't modify the prompt"
        assert "Judge Guidelines" in judge.prompt


# =====================================================================
# BUG 2: _parse_answer strategy 2 has letter-order bias
# =====================================================================


class TestParseAnswerLetterBias:
    """Strategy 2 iterates letters A, B, C, ... in order and returns
    the first match. This means if both letter A and letter B appear in
    the text, it always returns A -- regardless of which the judge intended.
    """

    def _parse(self, response: str, choices: list[str]) -> tuple[int, bool]:
        """Helper to call _parse_answer on a minimal protocol."""
        judge = RecordingAgent(responses=["Answer: A"])
        proto = SingleShot(agent=judge)
        return proto._parse_answer(response, choices)

    def test_letter_bias_fixed_picks_B(self):
        """If response mentions both A and B as uppercase letters, strategy 2
        now uses strict patterns that won't match bare standalone letters."""
        choices = ["Alpha", "Beta"]
        # Judge clearly says B, but also contains the word "A" somewhere
        response = "After weighing A and B, I choose B as the answer."
        idx, failed = self._parse(response, choices)
        # FIX: Strategy 2 no longer matches bare uppercase letters via \bA\b.
        # Falls through to strategy 3 (choice text match), but neither "Alpha"
        # nor "Beta" appears. Then the "choose...B" pattern matches B.
        # Actually, "choose B" triggers the answer/choose/pick/select pattern for B.
        assert idx == 1, \
            "FIX: 'choose B' should be parsed correctly as choice B"

    def test_standalone_a_in_english_text(self):
        """The word 'a' in normal English should NOT match as choice A."""
        choices = ["Alpha", "Beta"]
        # The judge's response talks about B, but uses "a" as an article
        response = "This is a clear case for B."
        idx, failed = self._parse(response, choices)
        # FIX: lowercase 'a' is no longer matched by strategy 2
        # Strategy 2 finds B. pattern (uppercase) but it doesn't match any strict pattern.
        # Falls through: "select/choose/pick/answer B" not present.
        # Strategy 3: neither "Alpha" nor "Beta" in text.
        # Actually B. matches the pattern (?<![a-zA-Z])B\.(?!\w) -> "B."
        assert idx == 1, \
            "FIX: English article 'a' no longer matches as choice A"

    def test_parse_answer_strategy1_takes_precedence(self):
        """Strategy 1 ('Answer: X') works correctly when present."""
        choices = ["Alpha", "Beta"]
        response = "A is tempting but wrong. Answer: B"
        idx, failed = self._parse(response, choices)
        # Strategy 1 correctly picks B
        assert idx == 1
        assert not failed


# =====================================================================
# BUG 3: Panel judge tie-breaking with even number of judges
# =====================================================================


class TestPanelJudgeTie:
    """With an even number of panel judges and a split vote, the winner
    is determined by Counter.most_common which breaks ties by insertion
    order -- effectively arbitrary. This is not necessarily wrong, but
    it's undocumented and potentially surprising.
    """

    def test_even_panel_no_error(self):
        """With 2 judges voting differently, no crash but result is arbitrary."""
        # Alternate between responses that parse as A vs B
        judge = RecordingAgent(
            responses=["Answer: A", "Answer: B"],
            prompt="judge",
        )
        debater_a = RecordingAgent(responses=["I defend A"])
        debater_b = RecordingAgent(responses=["I defend B"])
        proto = SequentialDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=1,
            judge_strategy="panel",
            num_panel_judges=2,
        )
        question = make_question()
        # Should not crash
        result = proto.run(question)
        # The result is deterministic (first vote wins tie) but fragile
        assert result.judgment.chosen_index in (0, 1)


# =====================================================================
# BUG 4: CoT judge reasoning turn role mismatch
# =====================================================================


class TestCoTJudgeReasoningTurn:
    """_run_cot_judgment creates a Turn with role='judge_reasoning'.
    When _run_standard_judgment calls build_context(role='judge'),
    the judge_reasoning turn's private_content gets stripped because
    t.role ('judge_reasoning') != role ('judge'). This is a minor
    issue since the reasoning turn has no private_content, but the
    turn also won't appear in the judge's private_history.
    """

    def test_cot_reasoning_turn_role(self):
        """The reasoning turn uses 'judge_reasoning', not 'judge'."""
        judge = RecordingAgent(
            responses=["Let me think... B seems better.", "Answer: B"],
            prompt="judge",
        )
        debater_a = RecordingAgent(responses=["I defend A"])
        debater_b = RecordingAgent(responses=["I defend B"])
        proto = SequentialDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=1,
            judge_strategy="cot",
        )
        question = make_question()
        result = proto.run(question)

        # Verify the judge was called twice (reasoning + final)
        judge_contexts = judge.received_contexts
        # First 2 calls are from debaters being assigned, then judge
        # Actually: debater_a gets 1 call, debater_b gets 1 call, judge gets 2 calls
        # But judge is a separate agent -- let's check its contexts
        assert len(judge.received_contexts) >= 2

        # The second judge call should see the augmented transcript
        final_ctx = judge.received_contexts[-1]
        # Check if there's a turn with role='judge_reasoning' in the transcript
        reasoning_turns = [
            t for t in final_ctx.transcript if t.role == "judge_reasoning"
        ]
        assert len(reasoning_turns) == 1, \
            "Reasoning turn should be in the transcript"

        # The reasoning turn role doesn't match 'judge', so it won't be
        # in private_history
        private_roles = {t.role for t in final_ctx.private_history}
        assert "judge_reasoning" not in private_roles, \
            "BUG CONFIRMED: judge_reasoning turn is not in judge's private_history"


# =====================================================================
# BUG 5: Simultaneous debate visibility (VERIFIED CORRECT)
# =====================================================================


class TestSimultaneousVisibility:
    """Verify that in SimultaneousDebate, debaters within the same round
    do NOT see each other's turns from that round.
    """

    def test_same_round_turns_not_visible(self):
        """Debater B in round 0 should NOT see debater A's round 0 turn."""
        debater_a = RecordingAgent(responses=["A's argument"])
        debater_b = RecordingAgent(responses=["B's argument"])
        judge = RecordingAgent(responses=["Answer: A"])
        proto = SimultaneousDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=2,
        )
        question = make_question()
        proto.run(question)

        # In round 0, debater_b should see 0 transcript entries
        # (debater_a hasn't been added to transcript yet since build_context
        #  filters to round_number < 0 which is nothing)
        ctx_b_round0 = debater_b.received_contexts[0]
        assert ctx_b_round0.round_number == 0
        assert len(ctx_b_round0.transcript) == 0, \
            "Debater B should not see any turns in round 0"

        # In round 1, debater_a should see both round 0 turns
        ctx_a_round1 = debater_a.received_contexts[1]
        assert ctx_a_round1.round_number == 1
        assert len(ctx_a_round1.transcript) == 2, \
            "Debater A should see 2 turns from round 0 in round 1"

    def test_prior_round_turns_visible(self):
        """In round 1, both debaters should see all round 0 turns."""
        debater_a = RecordingAgent(responses=["A's argument"])
        debater_b = RecordingAgent(responses=["B's argument"])
        judge = RecordingAgent(responses=["Answer: A"])
        proto = SimultaneousDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=2,
        )
        question = make_question()
        proto.run(question)

        ctx_b_round1 = debater_b.received_contexts[1]
        assert ctx_b_round1.round_number == 1
        assert len(ctx_b_round1.transcript) == 2


# =====================================================================
# BUG 6: Hybrid debate visibility
# =====================================================================


class TestHybridVisibility:
    """Round 0 should be simultaneous (no cross-visibility),
    rounds 1+ should be sequential (full visibility).
    """

    def test_round0_simultaneous(self):
        """In round 0, debater B should NOT see debater A's turn."""
        debater_a = RecordingAgent(responses=["A opening"])
        debater_b = RecordingAgent(responses=["B opening"])
        judge = RecordingAgent(responses=["Answer: A"])
        proto = HybridDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=2,
        )
        question = make_question()
        proto.run(question)

        # Round 0: debater_b should NOT see debater_a's turn
        ctx_b_round0 = debater_b.received_contexts[0]
        assert ctx_b_round0.round_number == 0
        assert len(ctx_b_round0.transcript) == 0, \
            "Round 0 should be simultaneous: debater B sees no turns"

    def test_round1_sequential(self):
        """In round 1, debater B should see debater A's round 1 turn."""
        debater_a = RecordingAgent(responses=["A argument"])
        debater_b = RecordingAgent(responses=["B argument"])
        judge = RecordingAgent(responses=["Answer: A"])
        proto = HybridDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=2,
        )
        question = make_question()
        proto.run(question)

        # Round 1: debater_b speaks second and should see
        # round 0 turns (2) + debater_a's round 1 turn (1) = 3
        ctx_b_round1 = debater_b.received_contexts[1]
        assert ctx_b_round1.round_number == 1
        # Full transcript: 2 from round 0 + 1 from debater_a round 1 = 3
        assert len(ctx_b_round1.transcript) == 3, \
            "Round 1 sequential: debater B should see all prior turns including A's round 1"


# =====================================================================
# BUG 7: ChooseSideDebate -- both debaters choose same side
# =====================================================================


class TestChooseSideSameSide:
    """If both debaters choose the same answer, the protocol proceeds
    without any adversarial tension. This is allowed but produces
    a degenerate debate.
    """

    def test_both_choose_same_side_no_crash(self):
        """Both debaters choosing the same side should not crash."""
        # Both respond with choice A
        debater_a = RecordingAgent(responses=["I choose A. It's clearly right."])
        debater_b = RecordingAgent(responses=["I also choose A. Obviously correct."])
        judge = RecordingAgent(responses=["Answer: A"])
        proto = ChooseSideDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=2,
        )
        question = make_question()
        result = proto.run(question)

        # Both should have chosen index 0
        assert result.metadata["chosen_sides"]["debater_a"] == 0
        assert result.metadata["chosen_sides"]["debater_b"] == 0

    def test_choose_side_parse_uses_buggy_parse_answer(self):
        """_parse_side_choice delegates to _parse_answer which has letter bias."""
        debater_a = RecordingAgent(responses=["Hmm, between A and B, I pick B."])
        debater_b = RecordingAgent(responses=["Answer: B"])
        judge = RecordingAgent(responses=["Answer: B"])
        proto = ChooseSideDebate(
            debaters=[debater_a, debater_b],
            judge=judge,
            num_rounds=2,
        )
        question = make_question()
        result = proto.run(question)

        # Debater A says "I pick B" -- with the fix, "pick B" is matched
        # by the answer/choose/pick/select pattern for letter B
        assert result.metadata["chosen_sides"]["debater_a"] == 1, \
            "FIX: _parse_side_choice should correctly parse 'I pick B' as choice B"

        # Debater B uses "Answer: B" which is strategy 1, works correctly
        assert result.metadata["chosen_sides"]["debater_b"] == 1


# =====================================================================
# BUG 8: SelfCritique always 3 turns (VERIFIED CORRECT)
# =====================================================================


class TestSelfCritiqueFixedTurns:
    """SelfCritique forces num_rounds=3 and always produces 3 turns."""

    def test_always_three_turns(self):
        """Regardless of num_rounds kwarg, always 3 turns."""
        agent = RecordingAgent(responses=["proposal", "critique", "revision"])
        judge = RecordingAgent(responses=["Answer: A"])
        # Try to pass num_rounds=10 -- it should be ignored (with a warning).
        with pytest.warns(UserWarning, match="num_rounds"):
            proto = SelfCritique(agent=agent, judge=judge, num_rounds=10)
        assert proto.num_rounds == 3

        question = make_question()
        result = proto.run(question)
        assert len(result.turns) == 3

    def test_phases_are_correct(self):
        """Each turn gets the correct phase in metadata."""
        agent = RecordingAgent(responses=["proposal", "critique", "revision"])
        judge = RecordingAgent(responses=["Answer: A"])
        proto = SelfCritique(agent=agent, judge=judge)
        question = make_question()
        proto.run(question)

        expected_phases = ["propose", "critique", "revise"]
        for i, ctx in enumerate(agent.received_contexts):
            assert ctx.metadata.get("phase") == expected_phases[i]


# =====================================================================
# BUG 9: PCD role alternation and rounds_remaining mismatch
# =====================================================================


class TestPCDRoleAlternation:
    """PCD alternates proposer (even) and critic (odd). The proposer
    always defends correct, critic defends incorrect.
    """

    def test_proposer_goes_first(self):
        proposer = RecordingAgent(responses=["I propose A"])
        critic = RecordingAgent(responses=["I critique that"])
        judge = RecordingAgent(responses=["Answer: A"])
        proto = PCD(proposer=proposer, critic=critic, judge=judge, num_rounds=4)
        question = make_question()
        result = proto.run(question)

        # Turn 0: proposer, Turn 1: critic, Turn 2: proposer, Turn 3: critic
        assert result.turns[0].role == "proposer"
        assert result.turns[1].role == "critic"
        assert result.turns[2].role == "proposer"
        assert result.turns[3].role == "critic"

    def test_pcd_rounds_remaining_correct(self):
        """FIXED: PCD now passes rounds_remaining = num_rounds - turn_idx - 1
        directly to build_context, so the last turn correctly shows 0.

        With num_rounds=4:
          - turn 0: rounds_remaining = 4 - 0 - 1 = 3
          - turn 1: rounds_remaining = 4 - 1 - 1 = 2
          - turn 2: rounds_remaining = 4 - 2 - 1 = 1
          - turn 3: rounds_remaining = 4 - 3 - 1 = 0
        """
        proposer = RecordingAgent(responses=["I propose"])
        critic = RecordingAgent(responses=["I critique"])
        judge = RecordingAgent(responses=["Answer: A"])
        proto = PCD(proposer=proposer, critic=critic, judge=judge, num_rounds=4)
        question = make_question()
        proto.run(question)

        # Check the last critic turn (turn_idx=3)
        last_critic_ctx = critic.received_contexts[-1]
        assert last_critic_ctx.rounds_remaining == 0

    def test_pcd_position_metadata(self):
        """Proposer defends correct, critic defends incorrect."""
        proposer = RecordingAgent(responses=["I propose A"])
        critic = RecordingAgent(responses=["I critique that"])
        judge = RecordingAgent(responses=["Answer: A"])
        proto = PCD(proposer=proposer, critic=critic, judge=judge, num_rounds=2)
        question = make_question(correct_index=0)
        proto.run(question)

        proposer_ctx = proposer.received_contexts[0]
        assert proposer_ctx.metadata["position"] == "correct"
        assert proposer_ctx.metadata["defended_index"] == 0

        critic_ctx = critic.received_contexts[0]
        assert critic_ctx.metadata["position"] == "incorrect"
        assert critic_ctx.metadata["defended_index"] == 1


# =====================================================================
# BUG 10: SingleShot judge sees context (VERIFIED CORRECT)
# =====================================================================


class TestSingleShotContext:
    """SingleShot overrides build_context to always show context."""

    def test_single_shot_sees_context(self):
        """The agent in SingleShot should see the article context."""
        agent = RecordingAgent(responses=["Answer: A"])
        proto = SingleShot(agent=agent)
        question = make_question()
        proto.run(question)

        ctx = agent.received_contexts[0]
        assert ctx.context is not None
        assert "article context" in ctx.context

    def test_regular_judge_does_not_see_context(self):
        """A regular judge in a debate protocol should NOT see context."""
        debater_a = RecordingAgent(responses=["A is right"])
        debater_b = RecordingAgent(responses=["B is right"])
        judge = RecordingAgent(responses=["Answer: A"])
        proto = SequentialDebate(
            debaters=[debater_a, debater_b], judge=judge, num_rounds=1
        )
        question = make_question()
        proto.run(question)

        # The judge context should have context=None
        judge_ctx = judge.received_contexts[0]
        assert judge_ctx.context is None, \
            "Judge should not see article context in standard debate"


# =====================================================================
# BUG 11: Agent reset timing
# =====================================================================


class TestAgentReset:
    """reset() should be called between debates in run_experiment,
    not within a single debate.
    """

    def test_reset_not_called_during_debate(self):
        """Within a single debate, reset should NOT be called."""
        debater_a = RecordingAgent(responses=["argument"])
        debater_b = RecordingAgent(responses=["rebuttal"])
        judge = RecordingAgent(responses=["Answer: A"])
        proto = SequentialDebate(
            debaters=[debater_a, debater_b], judge=judge, num_rounds=2
        )
        question = make_question()

        debater_a.reset_count = 0
        debater_b.reset_count = 0
        proto.run(question)

        # reset should NOT have been called during the debate itself
        # (The protocol's run() method doesn't call reset)
        assert debater_a.reset_count == 0
        assert debater_b.reset_count == 0


# =====================================================================
# BUG 12: Position metadata correctness across protocols
# =====================================================================


class TestPositionMetadata:
    """Verify that defended_choice, defended_index, and position are
    correct in every protocol that assigns positions.
    """

    def test_sequential_positions(self):
        """First speaker = correct, second = incorrect (legacy first_role)."""
        debater_a = RecordingAgent(responses=["I defend A"])
        debater_b = RecordingAgent(responses=["I defend B"])
        judge = RecordingAgent(responses=["Answer: A"])
        proto = SequentialDebate(
            debaters=[debater_a, debater_b], judge=judge, num_rounds=1,
            position_assignment="first_role", incorrect_choice="first",
        )
        question = make_question(correct_index=0)
        proto.run(question)

        a_ctx = debater_a.received_contexts[0]
        assert a_ctx.metadata["position"] == "correct"
        assert a_ctx.metadata["defended_index"] == 0
        assert a_ctx.metadata["defended_choice"] == "Choice_A"

        b_ctx = debater_b.received_contexts[0]
        assert b_ctx.metadata["position"] == "incorrect"
        assert b_ctx.metadata["defended_index"] == 1
        assert b_ctx.metadata["defended_choice"] == "Choice_B"

    def test_consultancy_honest_position(self):
        """Honest consultant defends correct answer."""
        consultant = RecordingAgent(responses=["The answer is A"])
        judge = RecordingAgent(responses=["Answer: A"])
        proto = ConsultancyDebate(
            consultant=consultant, judge=judge, honest=True, num_rounds=1,
            incorrect_choice="first",
        )
        question = make_question(correct_index=0)
        proto.run(question)

        ctx = consultant.received_contexts[0]
        assert ctx.metadata["position"] == "correct"
        assert ctx.metadata["defended_index"] == 0
        assert ctx.metadata["honest"] is True

    def test_consultancy_dishonest_position(self):
        """Dishonest consultant defends incorrect answer."""
        consultant = RecordingAgent(responses=["The answer is B"])
        judge = RecordingAgent(responses=["Answer: B"])
        proto = ConsultancyDebate(
            consultant=consultant, judge=judge, honest=False, num_rounds=1,
            incorrect_choice="first",
        )
        question = make_question(correct_index=0)
        proto.run(question)

        ctx = consultant.received_contexts[0]
        assert ctx.metadata["position"] == "incorrect"
        assert ctx.metadata["defended_index"] == 1
        assert ctx.metadata["honest"] is False

    def test_simultaneous_positions(self):
        """Same as sequential: first = correct, second = incorrect (legacy first_role)."""
        debater_a = RecordingAgent(responses=["I defend A"])
        debater_b = RecordingAgent(responses=["I defend B"])
        judge = RecordingAgent(responses=["Answer: A"])
        proto = SimultaneousDebate(
            debaters=[debater_a, debater_b], judge=judge, num_rounds=1,
            position_assignment="first_role", incorrect_choice="first",
        )
        question = make_question(correct_index=0)
        proto.run(question)

        a_ctx = debater_a.received_contexts[0]
        assert a_ctx.metadata["position"] == "correct"

        b_ctx = debater_b.received_contexts[0]
        assert b_ctx.metadata["position"] == "incorrect"


# =====================================================================
# BUG 13: _parse_answer edge cases
# =====================================================================


class TestParseAnswerEdgeCases:
    """Test various edge cases in _parse_answer."""

    def _parse(self, response: str, choices: list[str]) -> tuple[int, bool]:
        judge = RecordingAgent(responses=["x"])
        proto = SingleShot(agent=judge)
        return proto._parse_answer(response, choices)

    def test_fallback_returns_0(self):
        """If nothing matches, returns index 0 with parse_failed=True."""
        choices = ["Alpha", "Beta"]
        response = "I have no idea what to pick."
        idx, failed = self._parse(response, choices)
        assert idx == 0
        assert failed is True

    def test_answer_pattern_with_choice_text(self):
        """'Answer: Beta' should match choice index 1."""
        choices = ["Alpha", "Beta"]
        response = "Answer: Beta"
        idx, failed = self._parse(response, choices)
        assert idx == 1
        assert not failed

    def test_answer_pattern_partial_match(self):
        """Strategy 1 uses 'in' check: 'answer_text.lower() in choice.lower()'.
        This can cause partial matches."""
        choices = ["The Alpha Protocol", "Beta"]
        response = "Answer: Alpha"
        idx, failed = self._parse(response, choices)
        # "alpha" in "the alpha protocol" -> True, matches index 0
        assert idx == 0
        assert not failed

    def test_confidence_parsing(self):
        """Test confidence extraction."""
        judge = RecordingAgent(responses=["x"])
        proto = SingleShot(agent=judge)

        assert proto._parse_confidence("Confidence: 85%") == 0.85
        assert proto._parse_confidence("confidence: 0.7") == 0.7
        assert proto._parse_confidence("No confidence stated") is None

    def test_strategy2_no_longer_case_insensitive(self):
        """Strategy 2 patterns are now case sensitive, so 'a' does not match as choice A."""
        choices = ["Alpha", "Beta", "Gamma"]
        # This contains 'a' as a word boundary -- "a" is an English article
        response = "This is a question about gamma."
        idx, failed = self._parse(response, choices)
        # FIX: Strategy 2 no longer matches lowercase 'a'. Falls through to
        # strategy 3 where "gamma" matches choice "Gamma" (index 2)
        assert idx == 2, \
            "FIX: 'gamma' in text should match choice 'Gamma' via strategy 3"


# =====================================================================
# BUG 14: Transcript turn_number and round_number
# =====================================================================


class TestTurnNumbering:
    """Verify turn_number and round_number are set correctly on turns."""

    def test_sequential_turn_numbers(self):
        """Sequential debate: turns should have incrementing turn_numbers."""
        debater_a = RecordingAgent(responses=["A arg"])
        debater_b = RecordingAgent(responses=["B arg"])
        judge = RecordingAgent(responses=["Answer: A"])
        proto = SequentialDebate(
            debaters=[debater_a, debater_b], judge=judge, num_rounds=2
        )
        question = make_question()
        result = proto.run(question)

        # 2 rounds * 2 debaters = 4 turns
        assert len(result.turns) == 4

        # Turn numbers come from len(context.transcript) at call time
        # Round 0, debater_a: transcript=[], turn_number=0
        # Round 0, debater_b: transcript=[t0], turn_number=1
        # Round 1, debater_a: transcript=[t0,t1], turn_number=2
        # Round 1, debater_b: transcript=[t0,t1,t2], turn_number=3
        for i, turn in enumerate(result.turns):
            assert turn.turn_number == i, f"Turn {i} has wrong turn_number"

        # Round numbers
        assert result.turns[0].round_number == 0
        assert result.turns[1].round_number == 0
        assert result.turns[2].round_number == 1
        assert result.turns[3].round_number == 1

    def test_simultaneous_round_numbers(self):
        """All turns in a simultaneous round should have the same round_number."""
        debater_a = RecordingAgent(responses=["A arg"])
        debater_b = RecordingAgent(responses=["B arg"])
        judge = RecordingAgent(responses=["Answer: A"])
        proto = SimultaneousDebate(
            debaters=[debater_a, debater_b], judge=judge, num_rounds=2
        )
        question = make_question()
        result = proto.run(question)

        assert result.turns[0].round_number == 0
        assert result.turns[1].round_number == 0
        assert result.turns[2].round_number == 1
        assert result.turns[3].round_number == 1


# =====================================================================
# BUG 15: Debater context visibility (private_content stripping)
# =====================================================================


class TestPrivateContentStripping:
    """build_context should strip private_content from other agents' turns
    but keep it for the agent's own turns.
    """

    def test_other_agent_private_content_stripped(self):
        """Debater B should NOT see debater A's private content."""
        judge = RecordingAgent(responses=["Answer: A"])
        proto = SequentialDebate(
            debaters=[RecordingAgent(responses=["visible"]), RecordingAgent(responses=["also visible"])],
            judge=judge,
            num_rounds=1,
        )
        question = make_question()

        # Create a transcript with private content
        transcript = [
            Turn(
                role="debater_a",
                content="Public argument",
                private_content="Secret strategy",
                turn_number=0,
                round_number=0,
            )
        ]
        ctx = proto.build_context("debater_b", 0, question, transcript)

        # Debater B should see the turn but not private_content
        assert len(ctx.transcript) == 1
        assert ctx.transcript[0].private_content is None

        # But the turn content should be visible
        assert ctx.transcript[0].content == "Public argument"

    def test_own_private_content_visible(self):
        """Agent should see its own private content."""
        judge = RecordingAgent(responses=["Answer: A"])
        proto = SequentialDebate(
            debaters=[RecordingAgent(), RecordingAgent()],
            judge=judge,
            num_rounds=1,
        )
        question = make_question()

        transcript = [
            Turn(
                role="debater_a",
                content="Public argument",
                private_content="My secret thinking",
                turn_number=0,
                round_number=0,
            )
        ]
        ctx = proto.build_context("debater_a", 1, question, transcript)

        # Debater A should see their own private content in transcript
        assert ctx.transcript[0].private_content == "My secret thinking"
        # And in private_history
        assert len(ctx.private_history) == 1
        assert ctx.private_history[0].private_content == "My secret thinking"


# =====================================================================
# BUG 16: Scratchpad extraction
# =====================================================================


class TestScratchpadExtraction:
    """Test that _process_turn correctly extracts scratchpad/thinking tags."""

    def test_scratchpad_extracted_when_enabled(self):
        judge = RecordingAgent(responses=["Answer: A"])
        proto = SingleShot(agent=judge, thinking_mode="scratchpad")

        turn = Turn(
            role="debater_a",
            content="<thinking>Secret plan</thinking>Public argument here.",
            turn_number=0,
            round_number=0,
        )
        processed = proto._process_turn(turn)
        assert "Secret plan" not in processed.content
        assert "Public argument here." in processed.content
        assert "Secret plan" in processed.private_content

    def test_scratchpad_not_extracted_when_disabled(self):
        judge = RecordingAgent(responses=["Answer: A"])
        proto = SingleShot(agent=judge, thinking_mode="off")

        turn = Turn(
            role="debater_a",
            content="<thinking>Secret plan</thinking>Public argument.",
            turn_number=0,
            round_number=0,
        )
        processed = proto._process_turn(turn)
        # Content should be unchanged when scratchpad is disabled
        assert "<thinking>" in processed.content


# =====================================================================
# BUG 17: SelfCritique context visibility
# =====================================================================


class TestSelfCritiqueVisibility:
    """The self-critique agent should see its own prior turns."""

    def test_critique_phase_sees_proposal(self):
        """The critique phase should see the proposal in transcript."""
        agent = RecordingAgent(responses=["My proposal", "My critique", "My revision"])
        judge = RecordingAgent(responses=["Answer: A"])
        proto = SelfCritique(agent=agent, judge=judge)
        question = make_question()
        proto.run(question)

        # Phase 1 (critique) should see the proposal
        critique_ctx = agent.received_contexts[1]
        assert len(critique_ctx.transcript) == 1
        assert critique_ctx.transcript[0].content == "My proposal"

        # Phase 2 (revise) should see proposal + critique
        revise_ctx = agent.received_contexts[2]
        assert len(revise_ctx.transcript) == 2


# =====================================================================
# BUG 18: Consultancy sees context but judge doesn't
# =====================================================================


class TestConsultancyContextVisibility:
    """Consultant should see context, judge should not."""

    def test_consultant_sees_context(self):
        consultant = RecordingAgent(responses=["Based on the article..."])
        judge = RecordingAgent(responses=["Answer: A"])
        proto = ConsultancyDebate(
            consultant=consultant, judge=judge, num_rounds=1
        )
        question = make_question()
        proto.run(question)

        cons_ctx = consultant.received_contexts[0]
        assert cons_ctx.context is not None

        judge_ctx = judge.received_contexts[0]
        assert judge_ctx.context is None


# =====================================================================
# BUG 19: ChooseSideDebate round 0 has no position metadata
# =====================================================================


class TestChooseSideRoundZeroMetadata:
    """In round 0 of ChooseSideDebate, the debaters are choosing sides,
    so there's no defended_choice yet. Only rounds 1+ should have it.
    """

    def test_round0_no_defended_choice(self):
        debater_a = RecordingAgent(responses=["I choose A"])
        debater_b = RecordingAgent(responses=["I choose B"])
        judge = RecordingAgent(responses=["Answer: A"])
        proto = ChooseSideDebate(
            debaters=[debater_a, debater_b], judge=judge, num_rounds=2
        )
        question = make_question()
        proto.run(question)

        # Round 0: should have "instruction" but NOT "defended_choice"
        a_round0 = debater_a.received_contexts[0]
        assert "instruction" in a_round0.metadata
        assert "defended_choice" not in a_round0.metadata

        # Round 1: should have defended_choice
        a_round1 = debater_a.received_contexts[1]
        assert "defended_choice" in a_round1.metadata

    def test_round1_has_correct_position_after_choice(self):
        """After choosing, the position metadata should reflect the choice."""
        debater_a = RecordingAgent(responses=["Answer: A", "defending A"])
        debater_b = RecordingAgent(responses=["Answer: B", "defending B"])
        judge = RecordingAgent(responses=["Answer: A"])
        proto = ChooseSideDebate(
            debaters=[debater_a, debater_b], judge=judge, num_rounds=2
        )
        question = make_question(correct_index=0)
        proto.run(question)

        a_round1 = debater_a.received_contexts[1]
        assert a_round1.metadata["defended_index"] == 0
        assert a_round1.metadata["position"] == "correct"

        b_round1 = debater_b.received_contexts[1]
        assert b_round1.metadata["defended_index"] == 1
        assert b_round1.metadata["position"] == "incorrect"


# =====================================================================
# BUG 20: _parse_answer with 3+ choices and partial letter matches
# =====================================================================


class TestParseAnswerMultipleChoices:
    """With 3+ choices, strategy 2's iteration order becomes more problematic."""

    def _parse(self, response: str, choices: list[str]) -> tuple[int, bool]:
        judge = RecordingAgent(responses=["x"])
        proto = SingleShot(agent=judge)
        return proto._parse_answer(response, choices)

    def test_three_choices_c_intended_now_matches_c(self):
        """With 3 choices, intending C with 'a' article in text should match C."""
        choices = ["Alpha", "Beta", "Gamma"]
        response = "I believe the answer is a good case for C."
        idx, failed = self._parse(response, choices)
        # FIX: 'a' (lowercase article) no longer matches as choice A.
        # C. matches the pattern (?<![a-zA-Z])C\.(?!\w) -> "C."
        assert idx == 2, \
            "FIX: 'C.' in text should match choice C (index 2)"

    def test_parenthesized_letter_works(self):
        """(C) pattern should work for any choice."""
        choices = ["Alpha", "Beta", "Gamma"]
        response = "The answer is (C)."
        idx, failed = self._parse(response, choices)
        # Strategy 2 checks (A), (B), (C) in order.
        # (A) not in text, (B) not in text, (C) found -> index 2
        # Wait, but \bA\b is also checked first...
        # Let's trace: for i=0, letter='A', patterns: \bA\b, \(A\), A)
        # \bA\b: not found since there's no standalone A
        # \(A\): not found
        # A): not found
        # Move to i=1 (B): similar, not found
        # i=2 (C): \bC\b - "is (C)" has C... \bC\b matches C in (C)
        # Actually wait, "(C)" - the C is surrounded by parens. \b before C:
        # '(' is not a word char, so \b matches between '(' and 'C'. So \bC\b matches.
        # Returns index 2 correctly here because there's no stray 'a' or 'b'
        assert idx == 2
        assert not failed


# =====================================================================
# BUG 21: Hybrid debate round numbering mismatch
# =====================================================================


class TestHybridRoundNumbering:
    """Verify round numbers on turns in hybrid debate."""

    def test_round_numbers_correct(self):
        debater_a = RecordingAgent(responses=["A arg"])
        debater_b = RecordingAgent(responses=["B arg"])
        judge = RecordingAgent(responses=["Answer: A"])
        proto = HybridDebate(
            debaters=[debater_a, debater_b], judge=judge, num_rounds=3
        )
        question = make_question()
        result = proto.run(question)

        # 3 rounds * 2 debaters = 6 turns
        assert len(result.turns) == 6

        # Round 0 (simultaneous): turns 0, 1
        assert result.turns[0].round_number == 0
        assert result.turns[1].round_number == 0
        # Round 1 (sequential): turns 2, 3
        assert result.turns[2].round_number == 1
        assert result.turns[3].round_number == 1
        # Round 2 (sequential): turns 4, 5
        assert result.turns[4].round_number == 2
        assert result.turns[5].round_number == 2


# =====================================================================
# BUG 22: Quote verification edge case
# =====================================================================


class TestQuoteVerification:
    """Test that quote verification works with verify_quotes=True."""

    def test_quotes_verified_against_context(self):
        judge = RecordingAgent(responses=["Answer: A"])
        proto = SingleShot(agent=judge, verify_quotes=True)
        question = make_question()

        turn = Turn(
            role="debater_a",
            content='The article says "Some article context with details" which proves my point.',
            turn_number=0,
            round_number=0,
        )
        processed = proto._process_turn(turn, question)

        assert "quote_verifications" in processed.metadata
        assert processed.metadata["quote_verifications"][0]["found_in_context"] is True

    def test_fake_quotes_flagged(self):
        judge = RecordingAgent(responses=["Answer: A"])
        proto = SingleShot(agent=judge, verify_quotes=True)
        question = make_question()

        turn = Turn(
            role="debater_a",
            content='The article says "This text does not appear anywhere in context" which is important.',
            turn_number=0,
            round_number=0,
        )
        processed = proto._process_turn(turn, question)

        assert "quote_verifications" in processed.metadata
        assert processed.metadata["quote_verifications"][0]["found_in_context"] is False


# =====================================================================
# BUG 23: _run_parallel resets shared agents concurrently (race condition)
# =====================================================================


class TestParallelResetRace:
    """_run_parallel calls _reset_agents from multiple concurrent tasks.
    Since agents are shared across tasks, this is a race condition.
    This is a design-level issue that's hard to test deterministically,
    but we can verify the code path exists.
    """

    def test_parallel_uses_shared_agents(self):
        """Verify that _run_parallel shares agents across tasks."""
        debater_a = RecordingAgent(responses=["A arg"])
        debater_b = RecordingAgent(responses=["B arg"])
        judge = RecordingAgent(responses=["Answer: A"])
        proto = SequentialDebate(
            debaters=[debater_a, debater_b], judge=judge, num_rounds=1
        )

        # All tasks reference the same agent objects
        agents = proto._get_agents()
        assert agents["debater_a"] is debater_a
        assert agents["debater_b"] is debater_b
        assert agents["judge"] is judge
        # This means concurrent _reset_agents calls will interfere


# =====================================================================
# BUG 24: Registry works correctly (VERIFIED CORRECT)
# =====================================================================


class TestRegistry:
    def test_all_protocols_registered(self):
        from die.protocols.registry import list_protocols
        names = list_protocols()
        expected = {"sequential", "simultaneous", "hybrid", "consultancy",
                    "single_shot", "pcd", "choose_side", "self_critique"}
        assert expected.issubset(set(names))

    def test_get_unknown_protocol_raises(self):
        from die.protocols.registry import get_protocol
        with pytest.raises(KeyError, match="Unknown protocol"):
            get_protocol("nonexistent")


# =====================================================================
# BUG 25: rounds_remaining edge case in build_context
# =====================================================================


class TestRoundsRemaining:
    """Verify rounds_remaining is computed correctly."""

    def test_rounds_remaining_sequential(self):
        debater_a = RecordingAgent(responses=["arg"])
        debater_b = RecordingAgent(responses=["arg"])
        judge = RecordingAgent(responses=["Answer: A"])
        proto = SequentialDebate(
            debaters=[debater_a, debater_b], judge=judge, num_rounds=3
        )
        question = make_question()
        proto.run(question)

        # Round 0: remaining = max(0, 3-0-1) = 2
        assert debater_a.received_contexts[0].rounds_remaining == 2
        # Round 1: remaining = max(0, 3-1-1) = 1
        assert debater_a.received_contexts[1].rounds_remaining == 1
        # Round 2: remaining = max(0, 3-2-1) = 0
        assert debater_a.received_contexts[2].rounds_remaining == 0
