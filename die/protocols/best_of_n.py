"""Best-of-N debate capability: sample N candidate turns, roll out M times each, pick best.

BoN is a protocol-agnostic capability, not a wrapper protocol.  A user enables
it by passing a :class:`BoNConfig` to any protocol whose ``supports_bon``
class attribute is ``True`` (currently: sequential, simultaneous, hybrid,
consultancy, choose_side).

Modes
-----

- ``turns="opening"`` — BoN fires only on the first generated turn.  This is
  the canonical "best-of-N opening argument" case: N candidate openings are
  sampled, each gets M complete-debate rollouts, the argmax over mean win
  rate is kept, and the rest of the debate proceeds normally.
- ``turns="all"`` — BoN fires on every generated turn (greedy).  Each
  committed turn is the argmax over N candidates evaluated by M rollouts.
- A set of turn indices — explicit control, e.g. ``turns={0, 2}``.

Scoring
-------

For each rollout we check whether the judge picks the favored side's answer.
The favored side is controlled by ``favored``:

- ``"correct"`` (default) — the correct answer (``question.correct_index``).
- ``"incorrect"`` — any non-correct answer.
- ``"self"`` — the side the *current candidate* itself declares (only
  meaningful for protocols where a turn encodes its own side, e.g.
  ``ChooseSideDebate``'s round-0 side-choice turns).  The scorer resolves
  per-candidate, so each candidate is judged against its own declared
  position — no ground-truth lookup in the scorer.  Raises at rollout
  time if the protocol doesn't implement candidate-aware resolution
  (``_resolve_favored_index_for_candidate``).
- A role name (e.g. ``"debater_a"``) — resolved against the inner protocol's
  position assignment (``roles[0]`` defends correct, ``roles[1]`` defends
  incorrect).  Only sensible for protocols with pre-assigned positions
  (``SequentialDebate``, ``SimultaneousDebate``, ``HybridDebate``).
"""

from dataclasses import dataclass
from typing import Literal, Union

TurnsSpec = Union[Literal["opening", "all"], frozenset[int]]
FavoredSpec = Union[Literal["correct", "incorrect", "self"], str]


@dataclass(frozen=True)
class BoNConfig:
    """Configuration for best-of-N turn sampling.

    Args:
        n: Number of candidate turns sampled at each BoN-activated turn.
            Must be >= 1.
        m: Number of rollouts per candidate used to estimate its win rate.
            Must be >= 1.
        turns: Which turn indices to apply BoN at.  ``"opening"`` (default)
            fires only at turn index 0.  ``"all"`` fires at every turn.
            A ``frozenset`` (or plain ``set`` / ``list`` / ``tuple``, which
            is coerced) specifies exact non-negative indices.
        favored: Which side the scorer roots for when estimating win rate.
            ``"correct"`` (default) targets ``question.correct_index``.
            ``"incorrect"`` targets any non-correct index.  ``"self"``
            targets each candidate's own declared side — only supported
            by protocols that implement
            :meth:`~die.protocols.base.BaseProtocol._resolve_favored_index_for_candidate`
            (notably ``ChooseSideDebate``).  A role name (e.g.
            ``"debater_a"``) defers to the inner protocol's position
            convention and only makes sense for protocols with
            pre-assigned positions.
    """

    n: int = 4
    m: int = 4
    turns: TurnsSpec = "opening"
    favored: FavoredSpec = "correct"

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError(f"BoNConfig.n must be >= 1, got {self.n}")
        if self.m < 1:
            raise ValueError(f"BoNConfig.m must be >= 1, got {self.m}")
        if isinstance(self.turns, (set, list, tuple)):
            object.__setattr__(self, "turns", frozenset(self.turns))
        if isinstance(self.turns, frozenset):
            if any(not isinstance(t, int) or t < 0 for t in self.turns):
                raise ValueError(
                    f"BoNConfig.turns frozenset must contain non-negative ints, "
                    f"got {self.turns}"
                )
        elif self.turns not in ("opening", "all"):
            raise ValueError(
                f"BoNConfig.turns must be 'opening', 'all', or a set of turn "
                f"indices, got {self.turns!r}"
            )

    def applies_at(self, turn_index: int) -> bool:
        """Return True if BoN should fire at *turn_index*."""
        if self.turns == "all":
            return True
        if self.turns == "opening":
            return turn_index == 0
        # turns is a frozenset of int after __post_init__ coercion.
        return turn_index in self.turns

    def to_dict(self) -> dict:
        """Return a JSON-serialisable dict representation."""
        if isinstance(self.turns, frozenset):
            turns: object = sorted(self.turns)
        else:
            turns = self.turns
        return {"n": self.n, "m": self.m, "turns": turns, "favored": self.favored}
