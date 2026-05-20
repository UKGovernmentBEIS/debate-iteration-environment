"""Tests for the ``thinking_mode`` kwarg on :class:`BaseProtocol` and the
``supports_native_thinking`` agent class attribute.
"""

import warnings

import pytest

from die.agents.base import Agent
from die.protocols.sequential import SequentialDebate
from die.types import Turn, TurnContext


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


class _NativeAgent(_MockAgent):
    """Agent class that advertises native-thinking support."""

    supports_native_thinking: bool = True


def _make_proto(**kwargs) -> SequentialDebate:
    return SequentialDebate(
        debaters=[_MockAgent(), _MockAgent()],
        judge=_MockAgent(),
        num_rounds=1,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# thinking_mode default + per-agent resolution
# ---------------------------------------------------------------------------


def test_thinking_mode_default_auto():
    proto = _make_proto()
    assert proto.thinking_mode == "auto"


def test_thinking_mode_native_returns_true_for_capable_agent():
    """Under thinking_mode='native', an agent with supports_native_thinking=True
    is honored.
    """
    proto = _make_proto(thinking_mode="native")
    native = _NativeAgent()
    assert proto._agent_uses_native_thinking(native) is True


def test_thinking_mode_native_raises_for_incapable_agent():
    """Under thinking_mode='native', resolving an agent that does not declare
    supports_native_thinking=True raises ValueError so misconfigurations
    surface at first turn rather than silently falling back."""
    import pytest

    proto = _make_proto(thinking_mode="native")
    plain = _MockAgent()
    with pytest.raises(ValueError, match="supports_native_thinking"):
        proto._agent_uses_native_thinking(plain)


def test_thinking_mode_auto_falls_back_per_agent():
    """Under auto, the helper returns the agent's own capability flag."""
    proto = _make_proto(thinking_mode="auto")
    assert proto._agent_uses_native_thinking(_NativeAgent()) is True
    assert proto._agent_uses_native_thinking(_MockAgent()) is False


def test_thinking_mode_scratchpad_forces_tag_extraction():
    """Scratchpad mode disables native thinking even for capable agents."""
    proto = _make_proto(thinking_mode="scratchpad")
    assert proto._agent_uses_native_thinking(_NativeAgent()) is False
    assert proto._agent_uses_native_thinking(_MockAgent()) is False


def test_thinking_mode_off_disables_extraction():
    """Off mode: helper is False; _process_turn does not strip <thinking> tags."""
    proto = _make_proto(thinking_mode="off")
    assert proto._agent_uses_native_thinking(_NativeAgent()) is False
    assert proto._agent_uses_native_thinking(_MockAgent()) is False

    turn = Turn(
        role="debater_a",
        content="<thinking>secret</thinking>Public arg",
        turn_number=0,
        round_number=0,
    )
    processed = proto._process_turn(turn)
    # Public content unchanged: tags should NOT be stripped.
    assert "<thinking>" in processed.content
    assert "secret" in processed.content


# ---------------------------------------------------------------------------
# Deprecation: allow_scratchpad
# ---------------------------------------------------------------------------


def test_allow_scratchpad_deprecation_warning_true():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        proto = _make_proto(allow_scratchpad=True)
    deprecation_msgs = [
        str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)
    ]
    assert any("allow_scratchpad" in m for m in deprecation_msgs)
    assert proto.thinking_mode == "scratchpad"


def test_allow_scratchpad_deprecation_warning_false():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        proto = _make_proto(allow_scratchpad=False)
    deprecation_msgs = [
        str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)
    ]
    assert any("allow_scratchpad" in m for m in deprecation_msgs)
    assert proto.thinking_mode == "off"


# ---------------------------------------------------------------------------
# supports_native_thinking class attribute
# ---------------------------------------------------------------------------


def test_supports_native_thinking_class_attribute_default_false():
    """Agent base class advertises False by default."""
    assert Agent.supports_native_thinking is False
    # Default mock agents inherit the False flag.
    assert _MockAgent.supports_native_thinking is False
    instance = _MockAgent()
    assert instance.supports_native_thinking is False


def test_supports_native_thinking_subclass_overrides_to_true():
    """A subclass that flips the flag reports True via class and instance."""
    assert _NativeAgent.supports_native_thinking is True
    instance = _NativeAgent()
    assert instance.supports_native_thinking is True


def test_openrouter_agent_supports_native_thinking():
    """OpenRouterAgent advertises native-thinking support."""
    try:
        from die.agents.openrouter import OpenRouterAgent
    except ImportError:
        pytest.skip("openai SDK not available; OpenRouterAgent import fails.")
    assert OpenRouterAgent.supports_native_thinking is True


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_invalid_thinking_mode_string():
    with pytest.raises(ValueError, match="thinking_mode"):
        _make_proto(thinking_mode="bogus")
