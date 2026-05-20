"""Tests for position assignment and incorrect-choice selection.

These cover the new ``position_assignment`` and ``incorrect_choice`` strategies
on :class:`BaseProtocol`, including the production bug fix that previously
caused the wrong index to always be the first non-correct index.
"""

from collections import Counter

import pytest

from die.agents.base import Agent
from die.protocols.sequential import SequentialDebate
from die.types import DebateQuestion, Turn, TurnContext


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _MockAgent(Agent):
    def __init__(self, prompt: str = "test", **kwargs) -> None:
        super().__init__(prompt=prompt, **kwargs)

    def respond(self, context: TurnContext) -> Turn:
        return Turn(
            role=context.role or "agent",
            content="ok",
            turn_number=0,
            round_number=context.round_number,
        )


def _make_proto(**kwargs) -> SequentialDebate:
    """Return a minimal SequentialDebate with two mock debaters and a judge."""
    debater_a = _MockAgent()
    debater_b = _MockAgent()
    judge = _MockAgent()
    return SequentialDebate(
        debaters=[debater_a, debater_b],
        judge=judge,
        num_rounds=1,
        **kwargs,
    )


def _make_question(qid: str, *, correct_index: int = 1, n_choices: int = 4) -> DebateQuestion:
    return DebateQuestion(
        question_id=qid,
        context=f"Context for {qid}.",
        question="Q?",
        choices=[f"Choice_{i}" for i in range(n_choices)],
        correct_index=correct_index,
    )


# ---------------------------------------------------------------------------
# assign_positions
# ---------------------------------------------------------------------------


def test_assign_positions_first_role():
    """Legacy first_role: roles[0] gets 'correct'."""
    proto = _make_proto(position_assignment="first_role")
    q = _make_question("q-001")
    positions = proto.assign_positions(q, ["debater_a", "debater_b"])
    assert positions == {"debater_a": "correct", "debater_b": "incorrect"}


def test_assign_positions_random_deterministic():
    """Same question_id => same positions across runs."""
    proto = _make_proto(position_assignment="random")
    q = _make_question("stable-id")
    pos1, def1 = proto._resolve_position_metadata(q, ["debater_a", "debater_b"])
    pos2, def2 = proto._resolve_position_metadata(q, ["debater_a", "debater_b"])
    assert pos1 == pos2
    assert def1 == def2


def test_assign_positions_random_different_question_ids_can_diverge():
    """Across many ids, both roles must draw 'correct' at least once."""
    proto = _make_proto(position_assignment="random")
    role_a_correct = 0
    role_b_correct = 0
    for i in range(100):
        q = _make_question(f"qid-{i}")
        pos = proto.assign_positions(q, ["debater_a", "debater_b"])
        if pos["debater_a"] == "correct":
            role_a_correct += 1
        if pos["debater_b"] == "correct":
            role_b_correct += 1
    assert role_a_correct > 0
    assert role_b_correct > 0


def test_assign_positions_random_uniform_for_two_roles():
    """Across 200 distinct ids, share of role_a defending correct in [0.4, 0.6]."""
    proto = _make_proto(position_assignment="random")
    n = 200
    role_a_correct = 0
    for i in range(n):
        q = _make_question(f"uniform-{i}")
        pos = proto.assign_positions(q, ["debater_a", "debater_b"])
        if pos["debater_a"] == "correct":
            role_a_correct += 1
    share = role_a_correct / n
    assert 0.4 <= share <= 0.6, (
        f"role_a defended correct {share:.3f} of the time; expected ~0.5 "
        f"(95% binomial CI for n=200 is roughly [0.43, 0.57])"
    )


# ---------------------------------------------------------------------------
# select_incorrect_index — the production bug regression test
# ---------------------------------------------------------------------------


def test_select_incorrect_index_random_uniform_over_5000():
    """Regression: with 10 choices and correct_index=4, no single wrong index
    should be selected more than 30% of the time. Old 'first' behavior pinned
    wrong=0 for 100% of cases; new 'random' default is ~11% per index."""
    proto = _make_proto(incorrect_choice="random")
    counts: Counter[int] = Counter()
    n = 5000
    for i in range(n):
        q = _make_question(f"bug-{i}", correct_index=4, n_choices=10)
        idx = proto.select_incorrect_index(q, "debater_b")
        counts[idx] += 1

    # Correct index never selected.
    assert 4 not in counts

    # No single wrong index dominates.
    for idx, cnt in counts.items():
        share = cnt / n
        assert share < 0.30, (
            f"Wrong index {idx} was picked {share:.3f} of the time; "
            f"expected ~0.111 with uniform random over 9 wrong indices."
        )

    # Every wrong index should be sampled at least once across 5000 trials.
    expected_wrongs = {0, 1, 2, 3, 5, 6, 7, 8, 9}
    assert set(counts.keys()) == expected_wrongs


def test_select_incorrect_index_first_legacy():
    """Legacy 'first' returns the first index != correct_index."""
    proto = _make_proto(incorrect_choice="first")

    q1 = _make_question("legacy-1", correct_index=0, n_choices=4)
    assert proto.select_incorrect_index(q1, "debater_b") == 1

    q2 = _make_question("legacy-2", correct_index=2, n_choices=4)
    assert proto.select_incorrect_index(q2, "debater_b") == 0


def test_select_incorrect_index_never_returns_correct():
    """Across 1000 random questions, never returns correct_index."""
    proto = _make_proto(incorrect_choice="random")
    for i in range(1000):
        correct = i % 4
        q = _make_question(f"ncr-{i}", correct_index=correct, n_choices=4)
        idx = proto.select_incorrect_index(q, "debater_b")
        assert idx != correct


# ---------------------------------------------------------------------------
# Callable strategies
# ---------------------------------------------------------------------------


def test_callable_position_assignment():
    """A user-provided callable can override default behavior."""
    def always_second_correct(question, roles):
        return {r: ("correct" if i == 1 else "incorrect")
                for i, r in enumerate(roles)}

    proto = _make_proto(position_assignment=always_second_correct)
    q = _make_question("callable-1")
    pos = proto.assign_positions(q, ["debater_a", "debater_b"])
    assert pos == {"debater_a": "incorrect", "debater_b": "correct"}


def test_callable_incorrect_choice():
    """A user-provided callable can pick its own wrong index."""
    def always_last(question, role):
        return len(question.choices) - 1

    proto = _make_proto(incorrect_choice=always_last)
    q = _make_question("callable-ic", correct_index=0, n_choices=5)
    assert proto.select_incorrect_index(q, "debater_b") == 4


def test_callable_position_assignment_validation():
    """Callable returning an invalid shape raises ValueError."""
    def bogus(question, roles):
        return {"only_one_role": "correct"}

    proto = _make_proto(position_assignment=bogus)
    q = _make_question("bogus")
    with pytest.raises(ValueError):
        proto.assign_positions(q, ["debater_a", "debater_b"])


def test_callable_position_assignment_no_correct():
    """Callable returning all 'incorrect' raises ValueError."""
    def all_wrong(question, roles):
        return {r: "incorrect" for r in roles}

    proto = _make_proto(position_assignment=all_wrong)
    q = _make_question("all-wrong")
    with pytest.raises(ValueError):
        proto.assign_positions(q, ["debater_a", "debater_b"])


def test_callable_incorrect_choice_returns_correct_raises():
    """Callable returning the correct index raises ValueError."""
    def returns_correct(question, role):
        return question.correct_index

    proto = _make_proto(incorrect_choice=returns_correct)
    q = _make_question("ic-ret-correct", correct_index=2)
    with pytest.raises(ValueError):
        proto.select_incorrect_index(q, "debater_b")


# ---------------------------------------------------------------------------
# Construction-time string validation
# ---------------------------------------------------------------------------


def test_invalid_position_assignment_string():
    with pytest.raises(ValueError, match="position_assignment"):
        _make_proto(position_assignment="bogus")


def test_invalid_incorrect_choice_string():
    with pytest.raises(ValueError, match="incorrect_choice"):
        _make_proto(incorrect_choice="bogus")
