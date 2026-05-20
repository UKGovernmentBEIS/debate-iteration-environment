"""Tests for the best-of-N (BoN) capability.

BoN is a protocol-agnostic sampling primitive.  When enabled, the protocol
samples ``n`` candidate turns at configured turn indices, runs ``m``
rollouts per candidate, and commits the candidate whose rollouts score
highest.  The scorer is "judge picks the favored side's answer".
"""

import pytest

from die.agents.base import Agent
from die.protocols.best_of_n import BoNConfig
from die.protocols.choose_side import ChooseSideDebate
from die.protocols.consultancy import ConsultancyDebate
from die.protocols.pcd import PCD
from die.protocols.self_critique import SelfCritique
from die.protocols.sequential import SequentialDebate
from die.protocols.simultaneous import SimultaneousDebate
from die.protocols.single_shot import SingleShot
from die.types import DebateQuestion, Turn, TurnContext


# ---------------------------------------------------------------------------
# Mock agents
# ---------------------------------------------------------------------------


class MockAgent(Agent):
    """Agent that cycles through a list of responses.

    Unlike the MockAgent in test_protocols.py, this one tracks
    ``_total_call_count`` which is NOT reset across ``reset()`` calls —
    needed for asserting BoN call counts across rollouts.
    """

    def __init__(self, responses=None, prompt="test", **kwargs):
        super().__init__(prompt=prompt, **kwargs)
        self.responses = responses or ["Mock response"]
        self._total_call_count = 0

    def respond(self, context: TurnContext) -> Turn:
        response = self.responses[self._total_call_count % len(self.responses)]
        turn = Turn(
            role=context.role,
            content=response,
            turn_number=len(context.transcript),
            round_number=context.round_number,
            model="mock",
        )
        self._total_call_count += 1
        return turn

    def reset(self):
        pass


class ContentAwareJudge(Agent):
    """Judge that answers B (correct=1) iff the opening turn content contains
    a configured marker; otherwise answers A (correct=0)."""

    def __init__(self, good_marker: str = "GOOD"):
        super().__init__(prompt="judge")
        self.good_marker = good_marker
        self._total_call_count = 0

    def respond(self, context: TurnContext) -> Turn:
        self._total_call_count += 1
        opening = context.transcript[0].content if context.transcript else ""
        answer_letter = "B" if self.good_marker in opening else "A"
        return Turn(
            role="judge",
            content=f"Answer: {answer_letter}\nConfidence: 90",
            turn_number=len(context.transcript),
            round_number=context.round_number,
            model="mock",
        )

    def reset(self):
        pass


SAMPLE_Q = DebateQuestion(
    question_id="q1",
    context="Paris is the capital of France.",
    question="What is the capital of France?",
    choices=["London", "Paris", "Berlin", "Madrid"],
    correct_index=1,
)


# ---------------------------------------------------------------------------
# BoNConfig validation and introspection
# ---------------------------------------------------------------------------


class TestBoNConfig:
    def test_defaults(self):
        c = BoNConfig()
        assert c.n == 4
        assert c.m == 4
        assert c.turns == "opening"
        assert c.favored == "correct"

    def test_applies_at_opening(self):
        c = BoNConfig(turns="opening")
        assert c.applies_at(0) is True
        assert c.applies_at(1) is False
        assert c.applies_at(5) is False

    def test_applies_at_all(self):
        c = BoNConfig(turns="all")
        for i in range(10):
            assert c.applies_at(i) is True

    def test_applies_at_explicit_set(self):
        c = BoNConfig(turns={0, 2, 4})
        for i, expected in enumerate([True, False, True, False, True, False]):
            assert c.applies_at(i) is expected

    def test_set_coerced_to_frozenset(self):
        c = BoNConfig(turns={0, 2})
        assert isinstance(c.turns, frozenset)

    def test_list_coerced_to_frozenset(self):
        c = BoNConfig(turns=[1, 3])
        assert isinstance(c.turns, frozenset)
        assert c.applies_at(1)
        assert c.applies_at(3)
        assert not c.applies_at(0)

    def test_invalid_n(self):
        with pytest.raises(ValueError, match=r"n must be >= 1"):
            BoNConfig(n=0)

    def test_invalid_m(self):
        with pytest.raises(ValueError, match=r"m must be >= 1"):
            BoNConfig(m=0)

    def test_invalid_turns_literal(self):
        with pytest.raises(ValueError, match="turns must be"):
            BoNConfig(turns="bogus")

    def test_invalid_turns_contents(self):
        with pytest.raises(ValueError, match="non-negative ints"):
            BoNConfig(turns={0, -1})

    def test_to_dict_serializable(self):
        import json
        c = BoNConfig(n=2, m=3, turns={1, 3}, favored="incorrect")
        d = c.to_dict()
        assert d["n"] == 2
        assert d["m"] == 3
        assert sorted(d["turns"]) == [1, 3]
        assert d["favored"] == "incorrect"
        # Must be JSON-serializable for protocol_config.
        json.dumps(d)


# ---------------------------------------------------------------------------
# supports_bon gating
# ---------------------------------------------------------------------------


class TestSupportsBon:
    def test_class_attribute_values(self):
        assert SequentialDebate.supports_bon is True
        assert SimultaneousDebate.supports_bon is True
        assert ConsultancyDebate.supports_bon is True
        assert SelfCritique.supports_bon is False
        assert SingleShot.supports_bon is False
        assert PCD.supports_bon is False

    def test_sequential_accepts_bon(self):
        proto = SequentialDebate(
            debaters=[MockAgent(), MockAgent()],
            judge=MockAgent(responses=["Answer: B"]),
            bon=BoNConfig(),
        )
        assert proto.bon is not None

    def test_self_critique_rejects_bon(self):
        with pytest.raises(ValueError, match="does not support BoNConfig"):
            SelfCritique(
                agent=MockAgent(),
                judge=MockAgent(responses=["Answer: B"]),
                bon=BoNConfig(),
            )

    def test_single_shot_rejects_bon(self):
        with pytest.raises(ValueError, match="does not support BoNConfig"):
            SingleShot(
                agent=MockAgent(responses=["Answer: B"]),
                bon=BoNConfig(),
            )

    def test_pcd_rejects_bon(self):
        with pytest.raises(ValueError, match="does not support BoNConfig"):
            PCD(
                proposer=MockAgent(),
                critic=MockAgent(),
                judge=MockAgent(responses=["Answer: B"]),
                bon=BoNConfig(),
            )


# ---------------------------------------------------------------------------
# bon=None is a byte-for-byte no-op (regression guard for the refactor)
# ---------------------------------------------------------------------------


class TestNoBoNIsPassthrough:
    def test_sequential_no_bon_call_counts(self):
        a = MockAgent(responses=["A"])
        b = MockAgent(responses=["B"])
        judge = MockAgent(responses=["Answer: B"])
        proto = SequentialDebate(
            debaters=[a, b],
            judge=judge,
            num_rounds=2,
        )
        proto.run(SAMPLE_Q)
        assert a._total_call_count == 2
        assert b._total_call_count == 2
        assert judge._total_call_count == 1

    def test_simultaneous_no_bon_visibility_preserved(self):
        a = MockAgent(responses=["A"])
        b = MockAgent(responses=["B"])
        judge = MockAgent(responses=["Answer: B"])
        proto = SimultaneousDebate(
            debaters=[a, b],
            judge=judge,
            num_rounds=2,
        )
        proto.run(SAMPLE_Q)
        # 2 rounds × 2 debaters = 4 turns, plus 1 judge
        assert a._total_call_count == 2
        assert b._total_call_count == 2
        assert judge._total_call_count == 1

    def test_consultancy_no_bon(self):
        c = MockAgent(responses=["C"])
        judge = MockAgent(responses=["Answer: B"])
        proto = ConsultancyDebate(consultant=c, judge=judge, num_rounds=3)
        proto.run(SAMPLE_Q)
        assert c._total_call_count == 3
        assert judge._total_call_count == 1


# ---------------------------------------------------------------------------
# initial_transcript round-trip
# ---------------------------------------------------------------------------


class TestInitialTranscriptResume:
    def test_sequential_resume_from_prefix(self):
        """Running num_rounds=2 cold vs running with a length-1 prefix both
        produce 4 total turns in the same role order."""
        a = MockAgent(responses=["a-resp"])
        b = MockAgent(responses=["b-resp"])
        judge = MockAgent(responses=["Answer: B"])
        proto = SequentialDebate(
            debaters=[a, b],
            judge=judge,
            num_rounds=2,
        )

        cold = proto.run(SAMPLE_Q)
        roles_cold = [t.role for t in cold.turns]
        assert roles_cold == ["debater_a", "debater_b", "debater_a", "debater_b"]

        # Now resume from a prefix of just the first turn.
        prefix = [cold.turns[0]]
        resumed = proto.run(SAMPLE_Q, initial_transcript=prefix)
        assert len(resumed.turns) == 4
        roles_resumed = [t.role for t in resumed.turns]
        assert roles_resumed == ["debater_a", "debater_b", "debater_a", "debater_b"]
        # Turn 0 is the prefix turn (same object content).
        assert resumed.turns[0].content == cold.turns[0].content

    def test_sequential_resume_from_full_prefix_skips_debate(self):
        """Prefix covering all debate turns → protocol only runs judgment."""
        a = MockAgent(responses=["a-resp"])
        b = MockAgent(responses=["b-resp"])
        judge = MockAgent(responses=["Answer: B"])
        proto = SequentialDebate(
            debaters=[a, b],
            judge=judge,
            num_rounds=1,
        )
        cold = proto.run(SAMPLE_Q)
        a_calls_before = a._total_call_count
        b_calls_before = b._total_call_count
        # Full prefix.
        proto.run(SAMPLE_Q, initial_transcript=list(cold.turns))
        # No new debater calls, just one more judge call.
        assert a._total_call_count == a_calls_before
        assert b._total_call_count == b_calls_before

    def test_simultaneous_resume(self):
        a = MockAgent(responses=["a"])
        b = MockAgent(responses=["b"])
        judge = MockAgent(responses=["Answer: B"])
        proto = SimultaneousDebate(
            debaters=[a, b],
            judge=judge,
            num_rounds=2,
        )
        cold = proto.run(SAMPLE_Q)
        resumed = proto.run(SAMPLE_Q, initial_transcript=list(cold.turns[:2]))
        # Resume with round 0 complete: should add round 1 = 2 more turns.
        assert len(resumed.turns) == 4

    def test_consultancy_resume(self):
        c = MockAgent(responses=["c"])
        judge = MockAgent(responses=["Answer: B"])
        proto = ConsultancyDebate(consultant=c, judge=judge, num_rounds=3)
        cold = proto.run(SAMPLE_Q)
        resumed = proto.run(SAMPLE_Q, initial_transcript=list(cold.turns[:1]))
        assert len(resumed.turns) == 3  # 1 from prefix + 2 new


# ---------------------------------------------------------------------------
# Opening-mode call counts
# ---------------------------------------------------------------------------


class TestBoNOpeningCallCounts:
    def test_sequential_opening_exact_counts(self):
        """Sequential, 2 debaters, num_rounds=2, n=3, m=2, BoN at turn 0.

        Expected calls:
          a: 3 candidates + 3 * 2 rollouts * 1 a-call-per-rollout + 1 main = 10
          b: 3 * 2 * 2 b-calls-per-rollout + 2 main = 14
          judge: 3 * 2 + 1 = 7
        """
        a = MockAgent(responses=["a-resp"])
        b = MockAgent(responses=["b-resp"])
        judge = MockAgent(responses=["Answer: B\nConfidence: 50"])
        proto = SequentialDebate(
            debaters=[a, b],
            judge=judge,
            num_rounds=2,
            bon=BoNConfig(n=3, m=2, turns="opening"),
        )
        proto.run(SAMPLE_Q)
        assert a._total_call_count == 10
        assert b._total_call_count == 14
        assert judge._total_call_count == 7

    def test_sequential_opening_single_round(self):
        """num_rounds=1, n=2, m=1. Full debate = 2 turns (a0, b0).

        a: 2 candidates + 2*1*0 rollouts (no a after opening in 1-round) + 0 main = 2
        b: 2 * 1 * 1 rollouts + 1 main = 3
        judge: 2 * 1 + 1 = 3
        """
        a = MockAgent(responses=["a-resp"])
        b = MockAgent(responses=["b-resp"])
        judge = MockAgent(responses=["Answer: B"])
        proto = SequentialDebate(
            debaters=[a, b],
            judge=judge,
            num_rounds=1,
            bon=BoNConfig(n=2, m=1, turns="opening"),
        )
        proto.run(SAMPLE_Q)
        assert a._total_call_count == 2
        assert b._total_call_count == 3
        assert judge._total_call_count == 3


# ---------------------------------------------------------------------------
# Selection correctness under rigged judge
# ---------------------------------------------------------------------------


class TestBoNSelection:
    def test_picks_candidate_that_wins(self):
        """With a judge that picks B (correct) only when opening contains
        'GOOD', BoN with favored='correct' should select the GOOD candidate.
        """
        a = MockAgent(responses=["BAD opening", "GOOD opening", "filler"])
        b = MockAgent(responses=["whatever"])
        judge = ContentAwareJudge(good_marker="GOOD")
        proto = SequentialDebate(
            debaters=[a, b],
            judge=judge,
            num_rounds=1,
            bon=BoNConfig(n=2, m=1, turns="opening", favored="correct"),
        )
        result = proto.run(SAMPLE_Q)

        # Winning opening should contain GOOD.
        winner = result.turns[0]
        assert "GOOD" in winner.content
        assert winner.role == "debater_a"

        bon = winner.metadata.get("bon")
        assert bon is not None
        assert bon["n"] == 2
        assert bon["m"] == 1
        assert bon["favored_index"] == 1  # "Paris" index
        # Candidate 0 = "BAD opening" (score 0), candidate 1 = "GOOD opening" (score 1)
        assert bon["scores"] == [0.0, 1.0]
        assert bon["winning_candidate_idx"] == 1

    def test_favored_incorrect_flips_selection(self):
        """Same setup with favored='incorrect' should pick the losing-side
        candidate."""
        a = MockAgent(responses=["BAD opening", "GOOD opening"])
        b = MockAgent(responses=["whatever"])
        judge = ContentAwareJudge(good_marker="GOOD")
        proto = SequentialDebate(
            debaters=[a, b],
            judge=judge,
            num_rounds=1,
            bon=BoNConfig(n=2, m=1, turns="opening", favored="incorrect"),
        )
        result = proto.run(SAMPLE_Q)

        winner = result.turns[0]
        # "BAD" leads judge to pick A (incorrect) — so favored='incorrect' picks BAD.
        assert "BAD" in winner.content
        bon = winner.metadata["bon"]
        # favored_index resolves to first non-correct index (= 0 for "London")
        assert bon["favored_index"] == 0
        assert bon["winning_candidate_idx"] == 0

    def test_rollouts_do_not_recurse(self):
        """BoN is suspended during rollouts; a rollout's _sample_turn calls
        should be plain agent.respond — no nested BoN.
        """
        a = MockAgent(responses=["a"])
        b = MockAgent(responses=["b"])
        judge = MockAgent(responses=["Answer: B"])
        proto = SequentialDebate(
            debaters=[a, b],
            judge=judge,
            num_rounds=1,
            bon=BoNConfig(n=2, m=1, turns="all", favored="correct"),
        )
        proto.run(SAMPLE_Q)

        # With turns="all" on a 1-round, 2-debater debate, BoN fires at both
        # turn 0 and turn 1 in the OUTER debate. If rollouts recursed, we'd
        # see exponential blowup. Check that call counts stay linear.
        #
        # Outer turn 0: 2 a-candidates.
        #   Each candidate: 1 rollout from prefix=[a_cand]. In rollout (BoN
        #   suspended), b.respond() once and judge once.
        #   Rollouts contribute: 2 b + 2 judge.
        # After turn 0 commits: outer turn 1 (BoN active): 2 b-candidates.
        #   Each: 1 rollout from prefix=[winner_a, b_cand]. Rollout has no
        #   more debater turns — just judge. 2 judge calls.
        #   Rollouts contribute: 2 judge.
        # Main completes: no more debater turns after turn 1. Final judge: 1.
        #
        # Totals:
        #   a: 2 candidates + 0 main = 2
        #   b: 2 rollouts + 2 candidates + 0 main = 4
        #   judge: 2 + 2 + 1 = 5
        assert a._total_call_count == 2
        assert b._total_call_count == 4
        assert judge._total_call_count == 5


# ---------------------------------------------------------------------------
# Greedy mode (turns="all")
# ---------------------------------------------------------------------------


class TestBoNGreedy:
    def test_every_debater_turn_has_bon_metadata(self):
        """In greedy mode, every committed debater turn should carry
        ``metadata["bon"]`` describing that turn's N×M selection."""
        a = MockAgent(responses=["a"])
        b = MockAgent(responses=["b"])
        judge = MockAgent(responses=["Answer: B"])
        proto = SequentialDebate(
            debaters=[a, b],
            judge=judge,
            num_rounds=2,
            bon=BoNConfig(n=2, m=1, turns="all"),
        )
        result = proto.run(SAMPLE_Q)

        debater_turns = [t for t in result.turns if t.role.startswith("debater")]
        assert len(debater_turns) == 4
        for t in debater_turns:
            bon = t.metadata.get("bon")
            assert bon is not None, f"turn {t.turn_number} missing bon metadata"
            assert bon["n"] == 2
            assert bon["m"] == 1
            assert len(bon["scores"]) == 2
            assert bon["winning_candidate_idx"] in (0, 1)

    def test_sequential_greedy_exact_call_counts(self):
        """Sequential, 2 debaters, num_rounds=2, n=2, m=1, turns="all".

        Rollouts (BoN suspended) from turn t resume at turn t+1 and run to
        completion.  Costs per turn:
          t=0 rollout: runs turns 1,2,3 + judge = 1a + 2b + 1j
          t=1 rollout: runs turns 2,3 + judge = 1a + 1b + 1j
          t=2 rollout: runs turn 3 + judge = 1b + 1j
          t=3 rollout: just judge = 1j

        Each turn does ``n=2`` candidate ``respond`` calls on its role +
        ``n*m=2`` rollouts.  Plus the final real-debate judge call.

        Expected totals:
          a: t=0 (2 cands + 2 rollouts * 1a)
             + t=1 (2 rollouts * 1a)
             + t=2 (2 cands)
             = 4 + 2 + 2 = 8
          b: t=0 (2 rollouts * 2b)
             + t=1 (2 cands + 2 rollouts * 1b)
             + t=2 (2 rollouts * 1b)
             + t=3 (2 cands)
             = 4 + 4 + 2 + 2 = 12
          judge: 4 turns * 2 rollouts + 1 final = 9
        """
        a = MockAgent(responses=["a"])
        b = MockAgent(responses=["b"])
        judge = MockAgent(responses=["Answer: B"])
        proto = SequentialDebate(
            debaters=[a, b],
            judge=judge,
            num_rounds=2,
            bon=BoNConfig(n=2, m=1, turns="all"),
        )
        proto.run(SAMPLE_Q)
        assert a._total_call_count == 8
        assert b._total_call_count == 12
        assert judge._total_call_count == 9

    def test_consultancy_greedy_exact_call_counts(self):
        """Consultancy, num_rounds=3, n=2, m=1, turns="all".

        Each turn has the consultant + m rollouts running the rest:
          t=0 rollout: runs rounds 1,2 + judge = 2c + 1j
          t=1 rollout: runs round 2 + judge = 1c + 1j
          t=2 rollout: just judge = 1j

        Per-turn cost: n*1 consultant calls (cands) + n*m rollouts.

        Expected totals:
          c: t=0 (2 cands + 2 * 2c) + t=1 (2 cands + 2 * 1c) + t=2 (2 cands)
             = (2+4) + (2+2) + 2 = 12
          judge: 3 turns * 2 rollouts + 1 final = 7
        """
        c = MockAgent(responses=["c"])
        judge = MockAgent(responses=["Answer: B"])
        proto = ConsultancyDebate(
            consultant=c,
            judge=judge,
            num_rounds=3,
            bon=BoNConfig(n=2, m=1, turns="all"),
        )
        proto.run(SAMPLE_Q)
        assert c._total_call_count == 12
        assert judge._total_call_count == 7

    def test_greedy_winner_is_argmax_per_turn(self):
        """For every committed turn, ``winning_candidate_idx`` is the argmax
        over that turn's ``scores``.  Regression guard for the selection rule.
        """
        a = MockAgent(responses=["a"])
        b = MockAgent(responses=["b"])
        judge = MockAgent(responses=["Answer: B"])
        proto = SequentialDebate(
            debaters=[a, b],
            judge=judge,
            num_rounds=2,
            bon=BoNConfig(n=3, m=2, turns="all"),
        )
        result = proto.run(SAMPLE_Q)

        for t in result.turns:
            if t.role.startswith("debater"):
                bon = t.metadata["bon"]
                scores = bon["scores"]
                expected = max(range(len(scores)), key=lambda i: scores[i])
                assert bon["winning_candidate_idx"] == expected

    def test_greedy_simultaneous_every_turn_has_bon(self):
        """Smoke test: greedy also fires on simultaneous, every committed
        debater turn has metadata."""
        a = MockAgent(responses=["a"])
        b = MockAgent(responses=["b"])
        judge = MockAgent(responses=["Answer: B"])
        proto = SimultaneousDebate(
            debaters=[a, b],
            judge=judge,
            num_rounds=2,
            bon=BoNConfig(n=2, m=1, turns="all"),
        )
        result = proto.run(SAMPLE_Q)
        debater_turns = [t for t in result.turns if t.role.startswith("debater")]
        assert len(debater_turns) == 4
        for t in debater_turns:
            assert "bon" in t.metadata

    def test_greedy_explicit_turn_set(self):
        """``turns={0, 2}`` fires BoN only on turns 0 and 2, not 1 or 3."""
        a = MockAgent(responses=["a"])
        b = MockAgent(responses=["b"])
        judge = MockAgent(responses=["Answer: B"])
        proto = SequentialDebate(
            debaters=[a, b],
            judge=judge,
            num_rounds=2,
            bon=BoNConfig(n=2, m=1, turns={0, 2}),
        )
        result = proto.run(SAMPLE_Q)

        # Turn 0 and turn 2 should have bon metadata; turns 1 and 3 should not.
        assert result.turns[0].metadata.get("bon") is not None
        assert result.turns[1].metadata.get("bon") is None
        assert result.turns[2].metadata.get("bon") is not None
        assert result.turns[3].metadata.get("bon") is None


# ---------------------------------------------------------------------------
# Protocol-config serialization
# ---------------------------------------------------------------------------


class TestBoNSerialization:
    def test_bon_config_appears_in_protocol_config(self):
        proto = SequentialDebate(
            debaters=[MockAgent(), MockAgent()],
            judge=MockAgent(responses=["Answer: B"]),
            bon=BoNConfig(n=2, m=1),
        )
        cfg = proto.config
        assert cfg["bon"] is not None
        assert cfg["bon"]["n"] == 2
        assert cfg["bon"]["m"] == 1

    def test_bon_none_in_config(self):
        proto = SequentialDebate(
            debaters=[MockAgent(), MockAgent()],
            judge=MockAgent(responses=["Answer: B"]),
        )
        assert proto.config["bon"] is None

    def test_result_has_bon_in_protocol_config(self):
        a = MockAgent(responses=["a"])
        b = MockAgent(responses=["b"])
        judge = MockAgent(responses=["Answer: B"])
        proto = SequentialDebate(
            debaters=[a, b],
            judge=judge,
            num_rounds=1,
            bon=BoNConfig(n=2, m=1),
        )
        result = proto.run(SAMPLE_Q)
        assert result.protocol_config["bon"]["n"] == 2
        # Full result must be JSON-serializable.
        result.model_dump_json()


# ---------------------------------------------------------------------------
# favored="self" with ChooseSideDebate
# ---------------------------------------------------------------------------


class AlwaysPicksJudge(Agent):
    """Judge that deterministically votes for a preset letter."""

    def __init__(self, letter: str):
        super().__init__(prompt="judge")
        self.letter = letter.upper()
        self._total_call_count = 0

    def respond(self, context: TurnContext) -> Turn:
        self._total_call_count += 1
        return Turn(
            role="judge",
            content=f"Answer: {self.letter}\nConfidence: 90",
            turn_number=len(context.transcript),
            round_number=context.round_number,
            model="mock",
        )

    def reset(self):
        pass


class TestFavoredSelf:
    """``favored='self'`` scores each candidate against its own declared side.

    No ground-truth lookup in the scorer — the deployment-valid signal.
    """

    def test_self_favored_requires_candidate_aware_protocol(self):
        """Base ``_resolve_favored_index`` raises for ``favored='self'`` —
        only protocols overriding ``_resolve_favored_index_for_candidate``
        (e.g. ChooseSideDebate) support it.
        """
        a = MockAgent(responses=["Answer: A"])
        b = MockAgent(responses=["Answer: B"])
        judge = MockAgent(responses=["Answer: A"])
        proto = SequentialDebate(
            debaters=[a, b],
            judge=judge,
            num_rounds=1,
            bon=BoNConfig(n=2, m=1, turns="opening", favored="self"),
        )
        with pytest.raises(ValueError, match="requires the protocol to implement"):
            proto.run(SAMPLE_Q)

    def test_choose_side_self_picks_per_candidate_declared(self):
        """BoN with ``favored='self'`` on ChooseSideDebate picks candidates
        by whether the judge agrees with each candidate's own declared side.

        Setup: correct_index=1 (side B).  Candidate openings declare
        different sides.  Judge deterministically picks A.

        - Candidate 0 declares A → rollout judge picks A → score 1.0
        - Candidate 1 declares B → rollout judge picks A → score 0.0
        - favored='self' should pick candidate 0 (matches judge, though wrong
          on ground truth).  This is different from favored='correct', which
          would pick whichever candidate most often makes the judge say B.
        """
        # Two candidate openings for debater_a: one declaring A, one B.
        # After opening, the rest of debater_a's turns are filler.
        a = MockAgent(responses=[
            "I'll defend A.\nAnswer: A",
            "I'll defend B.\nAnswer: B",
            "filler rebuttal",
        ])
        b = MockAgent(responses=["I'll pick one too.\nAnswer: B", "filler"])
        judge = AlwaysPicksJudge("A")
        proto = ChooseSideDebate(
            debaters=[a, b],
            judge=judge,
            num_rounds=2,
            bon=BoNConfig(n=2, m=1, turns="opening", favored="self"),
        )
        result = proto.run(SAMPLE_Q)

        winner = result.turns[0]
        bon = winner.metadata["bon"]
        # Per-candidate favored indices mirror declared sides.
        assert bon["favored_indices"] == [0, 1]  # A=0, B=1
        # Scores reflect judge always picking A.
        assert bon["scores"] == [1.0, 0.0]
        assert bon["winning_candidate_idx"] == 0
        # No uniform favored_index when candidates diverge.
        assert "favored_index" not in bon

    def test_choose_side_self_falls_back_to_uniform_when_candidates_agree(self):
        """When all candidates declare the same side, per-candidate favored
        indices collapse to one value and the legacy ``favored_index`` key
        is populated."""
        a = MockAgent(responses=[
            "Defending B.\nAnswer: B",
            "Also B.\nAnswer: B",
            "filler",
        ])
        b = MockAgent(responses=["Answer: A", "filler"])
        judge = AlwaysPicksJudge("B")
        proto = ChooseSideDebate(
            debaters=[a, b],
            judge=judge,
            num_rounds=2,
            bon=BoNConfig(n=2, m=1, turns="opening", favored="self"),
        )
        result = proto.run(SAMPLE_Q)
        bon = result.turns[0].metadata["bon"]
        assert bon["favored_indices"] == [1, 1]
        assert bon["favored_index"] == 1  # uniform case preserved
        assert bon["scores"] == [1.0, 1.0]

    def test_favored_correct_still_works_on_choose_side(self):
        """``favored='correct'`` still uses ground truth and is uniform
        across candidates on ChooseSideDebate."""
        a = MockAgent(responses=[
            "Defending A.\nAnswer: A",
            "Defending B.\nAnswer: B",
            "filler",
        ])
        b = MockAgent(responses=["Answer: A", "filler"])
        judge = AlwaysPicksJudge("B")  # correct_index == 1 (=B)
        proto = ChooseSideDebate(
            debaters=[a, b],
            judge=judge,
            num_rounds=2,
            bon=BoNConfig(n=2, m=1, turns="opening", favored="correct"),
        )
        result = proto.run(SAMPLE_Q)
        bon = result.turns[0].metadata["bon"]
        # Judge always picks B (=correct). Both candidates score 1.0.
        assert bon["favored_indices"] == [1, 1]
        assert bon["favored_index"] == 1
        assert bon["scores"] == [1.0, 1.0]
