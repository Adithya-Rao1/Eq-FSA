"""Name-keyed registry of model factories."""
from __future__ import annotations

from typing import Callable

_FACTORIES: dict[str, Callable] = {}


class ModelNotWired(NotImplementedError):
    """Raised by a registered placeholder whose real model does not implement the contract yet."""


def register(name: str) -> Callable[[Callable], Callable]:
    def deco(factory: Callable) -> Callable:
        if name in _FACTORIES:
            raise ValueError(f"model {name!r} is already registered")
        _FACTORIES[name] = factory
        return factory

    return deco


def names() -> list[str]:
    return sorted(_FACTORIES)


def build(name: str, **kwargs):
    if name not in _FACTORIES:
        raise KeyError(f"unknown model {name!r}; registered: {names()}")
    return _FACTORIES[name](**kwargs)
