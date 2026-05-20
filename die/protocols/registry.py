"""Protocol registry for debate-bench integration."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from die.protocols.base import BaseProtocol

_PROTOCOL_REGISTRY: "dict[str, type[BaseProtocol]]" = {}


def register_protocol(name: str):
    """Decorator that registers a protocol class under *name*.

    Usage::

        @register_protocol("my_protocol")
        class MyProtocol(BaseProtocol):
            ...

    Raises:
        ValueError: If *name* is already registered to a different class.
    """

    def decorator(cls):
        existing = _PROTOCOL_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Protocol name {name!r} is already registered to "
                f"{existing.__name__}; cannot re-register {cls.__name__}."
            )
        _PROTOCOL_REGISTRY[name] = cls
        return cls

    return decorator


def get_protocol(name: str) -> "type[BaseProtocol]":
    """Look up a registered protocol class by name.

    Raises:
        KeyError: If no protocol is registered under *name*.
    """
    if name not in _PROTOCOL_REGISTRY:
        raise KeyError(
            f"Unknown protocol: {name!r}. "
            f"Available: {sorted(_PROTOCOL_REGISTRY.keys())}"
        )
    return _PROTOCOL_REGISTRY[name]


def list_protocols() -> list[str]:
    """Return the names of all registered protocols (sorted)."""
    return sorted(_PROTOCOL_REGISTRY.keys())
