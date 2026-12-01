"""Daily intra-period risk control: shrink holdings / pending buys when exposure falls.

The defensive ETF is not a risk position: it is excluded from ``gross`` and is
carried through every risk plan at its current share count, so a risk cut can
never liquidate the cash parking leg.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime, time
from math import isfinite
from typing import Any

from contracts.models import StrategyParams, TargetPlan, TargetPosition

from . import exposure_for
from .overlays import DiagnosticRecorder, OverlayContext


class DailyRiskControl:
    """Builds a risk-driven replacement plan, or None when no change is needed."""

    def __init__(self, market_data: Any, broker: Any, params: StrategyParams, initial_cash: float,
                 record: DiagnosticRecorder, *, formal: bool = False) -> None:
        self.market_data = market_data
        self.broker = broker
        self.params = params
        self.initial_cash = initial_cash
        self.record = record
        self.formal = formal
        self.defensive_code = (params.defensive_etf or "").strip()

    def _is_defensive(self, security: Any) -> bool:
        return bool(self.defensive_code) and security.code == self.defensive_code

    def _defensive_position(self, portfolio: Any) -> tuple[Any, Any] | None:
        if not self.defensive_code:
            return None
        for security, position in portfolio.positions.items():
            if security.code == self.defensive_code:
                return security, position
        return None

    def _defensive_target(
        self, portfolio: Any, rank: int
    ) -> TargetPosition | None:
        found = self._defensive_position(portfolio)
        if found is None:
            return None
        security, position = found
        price = position.last_price if position.last_price > 0 else position.average_cost
        if position.shares <= 0 or price <= 0:
            return None
        return TargetPosition(security, rank, position.shares, position.shares, price, 0.0)

    def _must_hold_defensive(self, portfolio: Any) -> bool:
        """A held ETF whose marks are unavailable must never be liquidated by risk."""
        found = self._defensive_position(portfolio)
        if found is None:
            return False
        _security, position = found
        price = position.last_price if position.last_price > 0 else position.average_cost
        return position.shares > 0 and price <= 0

    def _defensive_diagnostics(self, target: TargetPosition | None) -> dict[str, object]:
        if not self.defensive_code:
            return {}
        return {
            "defensive_target_security": self.defensive_code,
            "defensive_target_shares": target.executable_shares if target is not None else 0,
            "defensive_reference_price": target.reference_price if target is not None else None,
        }

    def plan(self, day: date, active: TargetPlan | None,
             equity_history: Sequence[Mapping[str, object]],
             selected_today: bool = False) -> TargetPlan | None:
        asof = self.market_data.previous_trading_day(day)
        exposure = exposure_for(
            OverlayContext(asof=asof, params=self.params, market_data=self.market_data,
                           record=self.record, formal=self.formal, equity_history=equity_history,
                           initial_cash=self.initial_cash),
            selection_based=False,
        )
        if exposure is None:
            return None
        if not isfinite(exposure) or not 0 <= exposure <= 1:
            raise ValueError("risk exposure must be finite and in [0, 1]")
        portfolio = self.broker.portfolio(datetime.combine(day, time(9, 30)))
        cap = max(0., portfolio.total_value * (1 - self.params.cash_buffer_ratio) * exposure)
        # The defensive ETF is cash parking, not a risk exposure.  Counting it
        # would both overstate gross and shrink the stock book twice.
        gross = sum(
            p.shares * p.last_price
            for s, p in portfolio.positions.items()
            if not self._is_defensive(s)
        )
        self.record("daily_risk_budget", asof, budget=cap, gross=gross, exposure=exposure)
        # A fresh selection replaces the old holdings; shrinking those holdings
        # instead would silently drop the month's rebalance. Cap the new plan.
        fresh = selected_today and active is not None and not active.keep_existing
        if gross > cap + 1e-8 and not fresh:
            # Risk reductions survive missing selection data and cancel pending
            # buys. Recovery can only occur at the next scheduled selection.
            scale = cap / gross
            entries: list[tuple[int, Any, int, float]] = []
            for rank, (security, position) in enumerate(sorted(portfolio.positions.items()), 1):
                if self._is_defensive(security):
                    continue
                quantity = int(position.shares * scale) // self.params.board_lot * self.params.board_lot
                price = position.last_price
                # Keep the original enumeration rank even when an entry is
                # filtered out, so stock-only plans remain byte-identical.
                if quantity > 0 and price > 0:
                    entries.append((rank, security, quantity, price))
            targets = tuple(
                TargetPosition(security, rank, quantity, quantity, price, 0.)
                for rank, security, quantity, price in entries
            )
            rank = max((target.rank for target in targets), default=0) + 1
            defensive = self._defensive_target(portfolio, rank)
            if defensive is not None:
                targets = (*targets, defensive)
            diagnostics = {
                "reason": "daily_risk_reduction",
                "budget": cap,
                "sell_only": True,
            }
            if self.defensive_code:
                diagnostics.update(self._defensive_diagnostics(defensive))
                if self._must_hold_defensive(portfolio):
                    diagnostics["defensive_hold_security"] = self.defensive_code
            return TargetPlan(day, asof, targets, len(targets), False, diagnostics,
                              f"risk-{day:%Y%m%d}")
        if active is not None and not active.keep_existing:
            # The defensive leg is sized by the plan, not by this risk budget;
            # only the stock targets participate in the cap.
            stock_targets = [
                target for target in active.targets if not self._is_defensive(target.security)
            ]
            planned = sum(t.executable_shares * t.reference_price for t in stock_targets)
            if planned > cap + 1e-8:
                scale = cap / planned
                targets = tuple(
                    replace(t, executable_shares=q, signal_shares=q)
                    for t in stock_targets
                    if (q := int(t.executable_shares * scale) // self.params.board_lot * self.params.board_lot) > 0
                )
                rank = max((target.rank for target in targets), default=0) + 1
                defensive = self._defensive_target(portfolio, rank)
                if defensive is not None:
                    targets = (*targets, defensive)
                diagnostics = {
                    "reason": "pending_plan_risk_cap",
                    "budget": cap,
                }
                if self.defensive_code:
                    diagnostics.update(self._defensive_diagnostics(defensive))
                    if self._must_hold_defensive(portfolio):
                        diagnostics["defensive_hold_security"] = self.defensive_code
                return TargetPlan(day, asof, targets, active.valid_candidate_count, False,
                                  diagnostics, f"risk-{day:%Y%m%d}")
        return None
