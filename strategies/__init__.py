"""Strategy registry: ``register`` / ``create`` / ``available``.

A strategy lives in the sub-package ``strategies/<name>/`` whose ``__init__``
calls ``register("<name>", factory)``.  Only the package that is named gets
imported, and only when it is first needed, so a package that fails to import
cannot break any other strategy.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable, Mapping
from dataclasses import asdict, is_dataclass
from typing import Any

from contracts.strategy import Strategy

DEFAULT_STRATEGY = "example_momentum"

_REGISTRY: dict[str, Callable[..., Strategy]] = {}
_OPTION_TYPES: dict[str, type] = {}


def register(name: str, factory: Callable[..., Strategy], options_type: type | None = None) -> None:
    """Register ``factory`` under ``name``.

    Without ``options_type`` the factory is called as ``factory(params)``.  With
    a dataclass ``options_type`` the strategy accepts the YAML section
    ``strategy.options`` and is called as ``factory(params, options_type(...))``.
    """
    existing = _REGISTRY.get(name)
    if existing is not None and existing is not factory:
        raise ValueError(f"strategy {name!r} is already registered")
    if options_type is not None and not (isinstance(options_type, type) and is_dataclass(options_type)):
        raise TypeError(f"strategy {name!r}: options_type must be a dataclass type")
    _REGISTRY[name] = factory
    if options_type is not None:
        _OPTION_TYPES[name] = options_type


def _packages() -> set[str]:
    """Names of the strategy sub-packages on disk (listed, never imported)."""
    return {item.name for item in pkgutil.iter_modules(__path__) if item.ispkg and not item.name.startswith("_")}


def available() -> list[str]:
    return sorted(_packages() | set(_REGISTRY))


def _factory(name: str) -> Callable[..., Strategy]:
    if name not in _REGISTRY:
        if name not in _packages():
            raise ValueError(f"unknown strategy {name!r}; available: {', '.join(available())}")
        importlib.import_module(f"{__name__}.{name}")
        if name not in _REGISTRY:
            raise ValueError(
                f"package strategies/{name} does not register a strategy named {name!r}; "
                f'its __init__ must call register("{name}", ...) (package name = registered name)'
            )
    return _REGISTRY[name]


def options_type(name: str) -> type | None:
    """The dataclass behind ``strategy.options`` for ``name``; ``None`` if it takes none."""
    _factory(name)
    return _OPTION_TYPES.get(name)


def _build_options(name: str, options: Any) -> Any:
    """``None`` for a strategy without options, else an instance of its options type."""
    cls = options_type(name)
    if cls is None:
        if options:
            raise ValueError(f"strategy {name!r} takes no options")
        return None
    if isinstance(options, cls):
        return options
    if options is not None and not isinstance(options, Mapping):
        raise ValueError(f"strategy {name!r} options must be a mapping")
    try:
        return cls(**dict(options or {}))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"strategy {name!r} options: {exc}") from None


def resolve_options(name: str, options: Any = None) -> dict[str, Any]:
    """Validate ``options`` and return the complete mapping, defaults included.

    Empty for a strategy that registered no options type.
    """
    built = _build_options(name, options)
    return {} if built is None else asdict(built)


def create(name: str, params: Any, options: Any = None) -> Strategy:
    factory = _factory(name)
    built = _build_options(name, options)
    return factory(params) if built is None else factory(params, built)
