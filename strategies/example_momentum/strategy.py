"""Textbook cross-sectional momentum, equal weight.  A template, not investment advice.

It shows the whole contract a strategy has to honour:

* read data only through ``ctx.features`` (every request is as-of guarded: asking
  for anything dated after ``ctx.asof_date`` raises and fails the run);
* return a :class:`Selection`; sizing, lots, costs, T+1, price limits and the
  execution window are the framework's job;
* when there is nothing sensible to hold, return an empty selection with
  ``keep_existing=True`` instead of guessing.

Ranking: return from ``lookback_sessions`` ago to ``skip_sessions`` ago, measured
on adjusted closes; the ``target_count`` highest are held at equal weight.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from math import isfinite
from typing import Any

from contracts.models import FactorSnapshot, SecurityId, StrategyParams
from contracts.strategy import SelectedSecurity, Selection, StrategyContext
from strategies.example_momentum.options import MomentumOptions
from strategy_core.domain import is_main_board


class MomentumStrategy:
    name = "example_momentum"

    def __init__(self, params: StrategyParams, options: MomentumOptions | None = None) -> None:
        self.params = params
        self.options = options if options is not None else MomentumOptions()

    def select(self, ctx: StrategyContext) -> Selection:
        exclusions: dict[SecurityId, tuple[str, ...]] = {}
        tradable: list[SecurityId] = []
        for snapshot in ctx.features.get("factor_snapshot"):
            reasons = self._untradable(snapshot)
            if reasons:
                exclusions[snapshot.security] = tuple(reasons)
            else:
                tradable.append(snapshot.security)

        closes: Mapping[str, Mapping[date, float]] = {}
        if tradable:
            closes = ctx.features.get("daily_close", securities=sorted(tradable, key=lambda s: s.code),
                                      sessions=self.options.lookback_sessions + 1)
        scored: list[tuple[float, SecurityId]] = []
        for security in tradable:
            value = momentum(closes.get(security.code, {}), ctx.asof_date,
                             self.options.lookback_sessions, self.options.skip_sessions)
            if value is None:
                exclusions[security] = ("price_history",)
            else:
                scored.append((value, security))

        counts = {"tradable": len(tradable), "candidates": len(scored)}
        if len(scored) < self.params.minimum_valid_targets:
            return Selection((), len(scored), keep_existing=True, reason="insufficient_valid_candidates",
                             exclusions=exclusions, diagnostics=counts)
        ranked = sorted(scored, key=lambda item: (-item[0], item[1].code))[: self.params.target_count]
        return Selection(tuple(SelectedSecurity(security, score=value) for value, security in ranked),
                         len(scored), exclusions=exclusions, diagnostics=counts)

    def _untradable(self, snapshot: FactorSnapshot) -> list[str]:
        params, values = self.params, snapshot.values
        reasons: list[str] = []
        if not is_main_board(snapshot.security):
            reasons.append("not_mainboard")
        if not values.get("has_asof_market_row"):
            reasons.append("no_market_row")
        if values.get("is_st"):
            reasons.append("st")
        if values.get("paused") or values.get("suspend_type") not in (None, "N", "n", ""):
            reasons.append("suspended")
        if (_number(values.get("listed_days")) or 0) < params.min_listing_days:
            reasons.append("listing_days")
        if (_number(values.get("liquid_days_20d")) or 0) < params.min_liquid_days:
            reasons.append("liquid_days")
        if (_number(values.get("avg_amount_20d_yuan")) or 0) < params.min_avg_money_20d:
            reasons.append("adv")
        return reasons


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if isfinite(result) else None


def momentum(closes: Mapping[date, float], asof: date, lookback: int, skip: int) -> float | None:
    """Return from ``lookback`` sessions ago to ``skip`` sessions ago, using closes dated <= ``asof``."""
    days = sorted(day for day in closes if day <= asof)[-(lookback + 1):]
    if len(days) < lookback + 1:
        return None
    first, last = closes[days[0]], closes[days[-1 - skip]]
    if not (first > 0 and last > 0):
        return None
    value = last / first - 1.0
    return value if isfinite(value) else None
