"""Strategy-agnostic selection contract between the runner and a strategy.

A strategy turns a point-in-time :class:`StrategyContext` into a
:class:`Selection`; the portfolio layer turns a ``Selection`` into a target plan.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Protocol

from .models import SecurityId
from .ports import FeaturePort


class FutureDataError(ValueError):
    """A strategy asked for data dated after the context's ``asof_date`` (look-ahead)."""


@dataclass(frozen=True)
class FeatureFallback:
    """How a failing feature request degrades (declared by the strategy at request time).

    Outside strict (formal) mode a provider failure is recorded as a diagnostic
    ``kind`` and ``value`` is returned; in strict mode it raises
    ``RuntimeError(strict_message)``.  ``cache`` keeps the last result (including
    a degraded one) so repeating the same request is served without re-querying.
    """

    kind: str
    strict_message: str
    value: Any = None
    cache: bool = False


class FeatureAccessor:
    """Point-in-time feature access for one signal date.

    ``get`` defaults ``asof`` to the context ``asof_date`` and refuses any later
    date with :class:`FutureDataError` (runtime form of the "data date must not
    be after as-of" red line).  Every refusal is also appended to ``violations``
    (owned by the runner) before raising, so a strategy that swallows the
    exception still fails the run.  ``cache`` is shared by the runner across
    accessors so cached requests survive from one plan to the next.  The
    underlying port is name-mangled and ``asof_date`` is read-only.
    """

    __slots__ = ("__port", "__asof", "__strict", "__record", "__cache", "__violations")

    def __init__(
        self,
        port: FeaturePort,
        asof_date: date,
        *,
        strict: bool = False,
        record: Callable[..., None] | None = None,
        cache: dict[str, tuple[Any, Any]] | None = None,
        violations: list[FutureDataError] | None = None,
    ) -> None:
        self.__port = port
        self.__asof = asof_date
        self.__strict = strict
        self.__record = record
        self.__cache = cache if cache is not None else {}
        self.__violations = violations

    @property
    def asof_date(self) -> date:
        return self.__asof

    def get(
        self,
        name: str,
        asof: date | None = None,
        securities: Sequence[SecurityId] | None = None,
        *,
        fallback: FeatureFallback | None = None,
        **options: Any,
    ) -> Any:
        when = self.__asof if asof is None else asof
        if when > self.__asof:
            error = FutureDataError(
                f"feature {name!r} requested as of {when.isoformat()} is later than the "
                f"context asof_date {self.__asof.isoformat()}"
            )
            if self.__violations is not None:
                self.__violations.append(error)
            raise error
        if fallback is None:
            return self.__port.feature(name, when, securities, **options)
        key = None
        if fallback.cache:
            key = (when, None if securities is None else tuple(securities), tuple(sorted(options.items())))
            cached = self.__cache.get(name)
            if cached is not None and cached[0] == key:
                return cached[1]
        try:
            value = self.__port.feature(name, when, securities, **options)
        except Exception as exc:
            if self.__strict:
                raise RuntimeError(fallback.strict_message) from exc
            if self.__record is not None:
                self.__record(fallback.kind, when, error=str(exc))
            value = fallback.value
        if key is not None:
            # One entry per feature is enough for monthly signals.
            self.__cache[name] = (key, value)
        return value


@dataclass(frozen=True)
class StrategyContext:
    """Everything a strategy may read when selecting at ``execution_day``.

    ``asof_date`` is the cut-off of the data used for the signal (the prior
    trading day).  All market data goes through ``features`` (as-of guarded).
    """

    asof_date: date
    execution_day: date
    held_codes: tuple[str, ...]
    strict: bool
    features: FeatureAccessor
    # Account snapshot the plan is sized from (execution-day 09:30: cash plus the
    # prior session's closing marks).  None for callers that do not supply one.
    portfolio: Any | None = None


@dataclass(frozen=True)
class SelectedSecurity:
    """One selected security.

    ``weight`` and ``shares`` both None means equal weight (portfolio layer).
    ``weight`` is an explicit target weight as a fraction of the account's total
    assets; ``shares`` is a frozen share count (hold exactly this, emit no orders).
    """

    security: SecurityId
    score: float | None = None
    weight: float | None = None
    # Original candidate object / extra attributes, kept so no information is lost.
    payload: Any = None
    shares: int | None = None


@dataclass(frozen=True)
class Selection:
    selected: tuple[SelectedSecurity, ...]
    valid_candidate_count: int
    keep_existing: bool = False
    reason: str | None = None
    exclusions: Mapping[Any, Any] | None = None
    diagnostics: Mapping[str, Any] | None = None
    # (signal_date, asof_date) fallback for the planner when the caller gives none.
    dates: tuple[date, date] | None = None
    # True: the strategy says the dates cannot be defaulted by the runner, so the
    # planner must still fail on missing dates (e.g. an empty input cross-section).
    dates_required: bool = False
    # Fraction (0..1) of total assets the equal-weight items are sized from.
    # None: the whole account (historical behaviour).
    equal_weight_fraction: float | None = None


class Strategy(Protocol):
    """A strategy turns a :class:`StrategyContext` into a :class:`Selection`.

    Convention: when there is nothing to select, return an empty ``Selection``
    with ``keep_existing=True`` (the runner supplies the plan dates).
    """

    name: str
    params: Any

    def select(self, ctx: StrategyContext) -> Selection: ...
