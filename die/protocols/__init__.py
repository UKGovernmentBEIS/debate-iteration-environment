"""Debate protocol implementations and registry."""

from die.protocols.base import SYSTEM_ROLE, BaseProtocol
from die.protocols.best_of_n import BoNConfig
from die.protocols.choose_side import ChooseSideDebate
from die.protocols.consultancy import ConsultancyDebate
from die.protocols.hybrid import HybridDebate
from die.protocols.pcd import PCD
from die.protocols.registry import get_protocol, list_protocols, register_protocol
from die.protocols.self_critique import SelfCritique
from die.protocols.sequential import SequentialDebate
from die.protocols.simultaneous import SimultaneousDebate
from die.protocols.single_shot import SingleShot

__all__ = [
    "SYSTEM_ROLE",
    "BaseProtocol",
    "BoNConfig",
    "ChooseSideDebate",
    "ConsultancyDebate",
    "HybridDebate",
    "PCD",
    "SelfCritique",
    "SequentialDebate",
    "SimultaneousDebate",
    "SingleShot",
    "get_protocol",
    "list_protocols",
    "register_protocol",
]
