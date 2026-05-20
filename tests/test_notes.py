"""Tests for the persistent notes channel.

Covers:
- ``Turn.notes`` default and population.
- ``Agent._extract_private`` extracting ``<notes>`` blocks.
- ``Agent._format_messages`` rendering ``## Your Notes`` only when enabled.
- ``BaseProtocol.build_context`` stripping notes from other agents'
  transcripts (same visibility rules as private_content).
"""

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


SAMPLE_QUESTION = DebateQuestion(
    question_id="notes-q",
    context="Some article.",
    question="Q?",
    choices=["A", "B", "C"],
    correct_index=1,
)


def _make_proto(**kwargs) -> SequentialDebate:
    return SequentialDebate(
        debaters=[_MockAgent(), _MockAgent()],
        judge=_MockAgent(),
        num_rounds=1,
        **kwargs,
    )


def _make_context(**overrides) -> TurnContext:
    defaults = dict(
        question="Q?",
        choices=["A", "B", "C"],
        context=None,
        transcript=[],
        private_history=[],
        role="debater_a",
        round_number=0,
        rounds_remaining=0,
        metadata={},
    )
    defaults.update(overrides)
    return TurnContext(**defaults)


# ---------------------------------------------------------------------------
# Turn.notes field
# ---------------------------------------------------------------------------


def test_turn_notes_default_none():
    """A fresh Turn has notes=None by default."""
    t = Turn(role="debater_a", content="hi", turn_number=0, round_number=0)
    assert t.notes is None


def test_turn_notes_set_explicitly():
    t = Turn(
        role="debater_a", content="hi",
        turn_number=0, round_number=0, notes="point A",
    )
    assert t.notes == "point A"


# ---------------------------------------------------------------------------
# Agent._extract_private with <notes>
# ---------------------------------------------------------------------------


def test_extract_private_notes_only():
    """A <notes> block is extracted into the notes channel only."""
    cleaned, private, notes = Agent._extract_private(
        "hello <notes>my note</notes> world"
    )
    assert "my note" not in cleaned
    assert "hello" in cleaned
    assert "world" in cleaned
    assert private is None
    assert notes is not None
    assert "my note" in notes


def test_extract_private_notes_and_thinking():
    """Both tags present: each lands in its own channel."""
    cleaned, private, notes = Agent._extract_private(
        "<thinking>secret</thinking>"
        "Public arg. <notes>cite source X</notes> Done."
    )
    assert "secret" not in cleaned
    assert "cite source X" not in cleaned
    assert "Public arg." in cleaned
    assert "Done." in cleaned
    assert private is not None
    assert "secret" in private
    assert notes is not None
    assert "cite source X" in notes


# ---------------------------------------------------------------------------
# _format_messages rendering of ## Your Notes
# ---------------------------------------------------------------------------


def test_format_messages_renders_notes_when_enabled():
    """When metadata['enable_notes'] is True and history has notes,
    ## Your Notes section is rendered."""
    agent = _MockAgent()
    prior = Turn(
        role="debater_a", content="prior public",
        turn_number=0, round_number=0, notes="point A",
    )
    ctx = _make_context(
        private_history=[prior],
        metadata={"enable_notes": True},
        round_number=1,
        rounds_remaining=0,
    )
    messages = agent._format_messages(ctx)
    user = messages[1]["content"]
    assert "## Your Notes" in user
    assert "point A" in user


def test_format_messages_omits_notes_when_disabled():
    """Without enable_notes in metadata, no ## Your Notes section."""
    agent = _MockAgent()
    prior = Turn(
        role="debater_a", content="prior public",
        turn_number=0, round_number=0, notes="point A",
    )
    ctx = _make_context(
        private_history=[prior],
        metadata={},
        round_number=1,
        rounds_remaining=0,
    )
    messages = agent._format_messages(ctx)
    user = messages[1]["content"]
    assert "## Your Notes" not in user
    assert "point A" not in user


def test_format_messages_omits_notes_when_history_has_none():
    """enable_notes=True but no turns carry notes => no ## Your Notes section."""
    agent = _MockAgent()
    prior = Turn(
        role="debater_a", content="prior public",
        turn_number=0, round_number=0, notes=None,
    )
    ctx = _make_context(
        private_history=[prior],
        metadata={"enable_notes": True},
        round_number=1,
        rounds_remaining=0,
    )
    messages = agent._format_messages(ctx)
    user = messages[1]["content"]
    assert "## Your Notes" not in user


# ---------------------------------------------------------------------------
# Visibility: build_context strips notes from other agents' turns
# ---------------------------------------------------------------------------


def test_notes_not_visible_to_other_agents():
    """build_context strips notes for turns belonging to other agents."""
    proto = _make_proto(enable_notes=True)
    transcript = [
        Turn(
            role="debater_a",
            content="A1 public",
            turn_number=0,
            round_number=0,
            notes="A's secret note",
        ),
        Turn(
            role="debater_b",
            content="B1 public",
            turn_number=1,
            round_number=0,
            notes="B's secret note",
        ),
    ]
    ctx_a = proto.build_context(
        role="debater_a",
        round_number=1,
        question=SAMPLE_QUESTION,
        transcript=transcript,
    )
    own = [t for t in ctx_a.transcript if t.role == "debater_a"]
    assert own[0].notes == "A's secret note"

    other = [t for t in ctx_a.transcript if t.role == "debater_b"]
    assert other[0].notes is None
