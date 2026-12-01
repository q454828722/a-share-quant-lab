"""Deterministic conversion of a ranked signal into a frozen target plan."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from datetime import date
from math import floor, isfinite
from typing import Any

from contracts.models import PortfolioState, SecurityId, StrategyParams, TargetPlan, TargetPosition
from contracts.strategy import SelectedSecurity, Selection

_NO_DATES = "signal_date and asof_date are required for an empty candidate set"


def follow_share_change(plan: TargetPlan | None, security: SecurityId, held_before: int, held_after: int,
                        lot: int) -> TargetPlan | None:
    """Carry a split or bonus issue into a window-only target of a plan that is still executing.

    A window-only target is a share count fixed on the plan day.  When the holding's
    share count changes inside the execution window (513100.SH 1:5 would do it on a
    rebalance month), the stale count reads as an overweight and the state machine
    sells the difference.  The target keeps its value: shares x after/before (whole
    lots), reference price x before/after.  Every other plan is returned as it is.
    """
    if plan is None or held_before <= 0 or held_after <= 0 or held_after == held_before:
        return plan
    if security.code not in (plan.diagnostics.get("window_only_target_securities") or ()):
        return plan

    def scaled(shares: int) -> int:
        return shares * held_after // held_before // lot * lot

    return replace(plan, targets=tuple(
        replace(target, signal_shares=scaled(target.signal_shares), executable_shares=scaled(target.executable_shares),
                reference_price=target.reference_price * held_before / held_after)
        if target.security == security else target
        for target in plan.targets
    ))


class TargetPlanner:
    """Build lot-sized, budget-capped targets from a point-in-time selection.

    Prices are deliberately an explicit input.  Thus a plan is a frozen record of
    the signal-time decision and is never resized from a later execution price.
    """

    def __init__(self, params: StrategyParams | None = None) -> None:
        self.params = params or StrategyParams()

    def plan(
        self,
        selection: Selection | Any,
        prices: Mapping[SecurityId | str, float],
        portfolio: PortfolioState | float,
        *,
        signal_date: date | None = None,
        asof_date: date | None = None,
        risk_exposure: float | None = None,
    ) -> TargetPlan:
        """Return a plan using at most the available investable value.

        ``risk_exposure`` (0..1) scales gross exposure from the baseline
        ``cash_buffer_ratio``; it is derived externally from point-in-time
        market volatility (e.g. trailing benchmark vol) and never from future
        prices.  None keeps the legacy constant cash buffer.
        """
        selection = self._coerce(selection)
        # Explicit items (a total-asset ``weight`` or a frozen ``shares`` count) are
        # sized apart from the equal-weight book.  Without any, and without an
        # ``equal_weight_fraction``, everything below is the historical path.
        explicit = tuple(item for item in selection.selected if item.weight is not None or item.shares is not None)
        if any(item.weight is not None and item.shares is not None for item in explicit):
            raise ValueError("a selected security may carry weight or shares, not both")
        candidates = selection.selected
        if explicit:
            candidates = tuple(item for item in candidates if item.weight is None and item.shares is None)
        valid_count = selection.valid_candidate_count
        keep_existing = selection.keep_existing
        keep_reason = selection.reason
        default_dates = selection.dates
        if keep_existing:
            return TargetPlan(signal_date or self._default(default_dates, 0), asof_date or self._default(default_dates, 1), (), valid_count, True,
                              self._with_strategy({"reason": keep_reason or "insufficient_valid_candidates", "budget": 0.0}, selection))

        total_value = portfolio.total_value if isinstance(portfolio, PortfolioState) else float(portfolio)
        if not isfinite(total_value) or total_value < 0:
            raise ValueError("portfolio value must be finite and non-negative")
        # Volatility-target exposure: risk_exposure scales the investable
        # budget down when the market regime is volatile (higher cash buffer).
        # The value is always between 0 and 1; None keeps legacy behaviour.
        exposure = 1.0
        if risk_exposure is not None:
            if not isfinite(risk_exposure) or not 0 <= risk_exposure <= 1:
                raise ValueError("risk_exposure must be finite and in [0, 1]")
            exposure = float(risk_exposure)
        cash_ratio = 1.0 - (1.0 - self.params.cash_buffer_ratio) * exposure
        # The equal-weight book is sized from ``core_value``: the whole account
        # unless the strategy reserves part of it for explicit items.
        core_value = total_value
        fraction = selection.equal_weight_fraction
        if fraction is not None:
            if not isfinite(fraction) or not 0 <= fraction <= 1:
                raise ValueError("equal_weight_fraction must be finite and in [0, 1]")
            core_value = total_value * float(fraction)
        budget = core_value * (1.0 - cash_ratio)
        max_value = core_value * self.params.max_single_weight
        equal_value = min(budget / self.params.target_count, max_value)
        remaining = budget
        targets: list[TargetPosition] = []
        skipped: list[str] = []
        skipped_missing_price: list[str] = []

        for candidate in candidates:
            if len(targets) >= self.params.target_count:
                break
            try:
                price = self._price(prices, candidate.security)
            except ValueError:
                # A missing configured rebalance-time bar makes this candidate
                # untradeable. Continue down the deterministic ranking instead
                # of aborting the whole rebalance or inventing a later price.
                skipped_missing_price.append(candidate.security.code)
                continue
            signal = self._closest_lot(equal_value, price, max_value)
            executable = min(signal, self._floor_lot(remaining, price))
            # A lot which is zero after cash budgeting is never emitted as a target.
            if executable <= 0:
                skipped.append(candidate.security.code)
                continue
            rank = len(targets) + 1
            targets.append(TargetPosition(candidate.security, rank, signal, executable, price, candidate.score if candidate.score is not None else 0.0))
            remaining -= executable * price

        diagnostics = {
            "budget": budget,
            "invested_notional": budget - remaining,
            "cash_buffer": core_value - budget,
            "equal_weight_notional": equal_value,
            "skipped_expensive_or_unfunded": tuple(skipped),
            "skipped_missing_reference_price": tuple(skipped_missing_price),
        }
        # Losing too many candidates to missing execution bars is equivalent to
        # an insufficient executable universe: retain the existing portfolio.
        keep_existing_after_prices = len(targets) < self.params.minimum_valid_targets
        if keep_existing_after_prices:
            diagnostics = {**diagnostics, "reason": "insufficient_executable_candidates"}
            targets = []
        elif explicit:
            written = self._explicit_targets(explicit, prices, portfolio, total_value, targets, diagnostics)
            valid_count += written
        if explicit or fraction is not None:
            diagnostics["core_value"] = core_value
        diagnostics = self._with_strategy(diagnostics, selection)
        return TargetPlan(signal_date or self._default(default_dates, 0), asof_date or self._default(default_dates, 1), tuple(targets), valid_count,
                          keep_existing_after_prices, diagnostics)

    build = plan

    def _explicit_targets(self, explicit: tuple[SelectedSecurity, ...], prices: Mapping[SecurityId | str, float],
                          portfolio: PortfolioState | float, total_value: float,
                          targets: list[TargetPosition], diagnostics: dict[str, Any]) -> int:
        """Append explicit targets after the equal-weight ones; return how many were written.

        ``weight`` items: weight x total assets, nearest whole lot, outside the
        single-name cap and ``risk_exposure``; tradeable in the execution window
        only.  ``shares`` items are frozen holdings: a target that emits no order.
        """
        positions = portfolio.positions if isinstance(portfolio, PortfolioState) else {}
        lot = self.params.board_lot
        frozen: list[str] = []
        window_only: list[str] = []
        missing_price: list[str] = []
        zero_lot: list[str] = []
        before = len(targets)
        for item in explicit:
            position = positions.get(item.security)
            held = 0 if position is None else int(position.shares)
            shares = item.shares
            try:
                price = self._price(prices, item.security)
            except ValueError:
                # No executable reference price: an existing holding is kept as
                # it is (frozen at the last mark); nothing new is opened.
                missing_price.append(item.security.code)
                if held <= 0 or position is None or not position.last_price > 0:
                    continue
                price, shares = float(position.last_price), held
            if shares is None:
                lower = max(0, int(floor(float(item.weight) * total_value / price / lot)) * lot)
                upper = lower + lot
                target_value = float(item.weight) * total_value
                shares = upper if abs(upper * price - target_value) < abs(lower * price - target_value) else lower
                if shares <= 0:
                    zero_lot.append(item.security.code)
                    continue
                window_only.append(item.security.code)
            else:
                if isinstance(shares, bool) or not isinstance(shares, int) or shares < 0:
                    raise ValueError("explicit shares must be a non-negative int")
                if shares == 0:
                    continue
                frozen.append(item.security.code)
            targets.append(TargetPosition(item.security, len(targets) + 1, shares, shares, price,
                                          item.score if item.score is not None else 0.0))
        diagnostics["frozen_target_securities"] = tuple(frozen)
        diagnostics["window_only_target_securities"] = tuple(window_only)
        diagnostics["explicit_missing_reference_price"] = tuple(missing_price)
        diagnostics["explicit_zero_lot"] = tuple(zero_lot)
        return len(targets) - before

    @staticmethod
    def _with_strategy(diagnostics: dict[str, Any], selection: Selection) -> dict[str, Any]:
        """Carry non-empty strategy diagnostics under the ``strategy`` key."""
        if selection.diagnostics:
            diagnostics["strategy"] = dict(selection.diagnostics)
        return diagnostics

    def _closest_lot(self, target_value: float, price: float, cap: float) -> int:
        lot = self.params.board_lot
        upper = self._floor_lot(cap, price)
        lower = self._floor_lot(target_value, price)
        upper_candidate = min(upper, lower + lot)
        if upper_candidate <= 0:
            return 0
        if lower <= 0:
            return upper_candidate
        return upper_candidate if abs(upper_candidate * price - target_value) < abs(lower * price - target_value) else lower

    def _floor_lot(self, value: float, price: float) -> int:
        return max(0, int(floor(value / price / self.params.board_lot)) * self.params.board_lot)

    @staticmethod
    def _price(prices: Mapping[SecurityId | str, float], security: SecurityId) -> float:
        value = prices.get(security, prices.get(security.code))
        try:
            price = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"missing reference price for {security.code}") from exc
        if not isfinite(price) or price <= 0:
            raise ValueError(f"reference price must be finite and positive for {security.code}")
        return price

    @staticmethod
    def _default(dates: tuple[date, date] | None, index: int) -> date:
        if dates is None:
            raise ValueError(_NO_DATES)
        return dates[index]

    @staticmethod
    def _coerce(selection: Any) -> Selection:
        """Accept a ``Selection``, a legacy signal selection, or a bare candidate sequence (duck-typed)."""
        if isinstance(selection, Selection):
            if selection.dates is None:
                for item in selection.selected:
                    row = getattr(item.payload, "snapshot", None)
                    if row is not None:
                        return replace(selection, dates=(row.signal_date, row.asof_date))
                    break
                raise ValueError(_NO_DATES)
            return selection
        if hasattr(selection, "selected") and hasattr(selection, "evaluation"):
            candidates = tuple(selection.selected)
            dates = None
            if candidates:
                row = candidates[0].snapshot
                dates = (row.signal_date, row.asof_date)
            elif selection.evaluation.screens:
                row = selection.evaluation.screens[0].snapshot
                dates = (row.signal_date, row.asof_date)
            if dates is None:
                raise ValueError(_NO_DATES)
            return Selection(
                tuple(SelectedSecurity(c.security, score=getattr(c, "score", None), payload=c) for c in candidates),
                selection.valid_candidate_count, selection.keep_existing, selection.reason, dates=dates,
            )
        candidates = tuple(selection)
        if not candidates:
            raise ValueError(_NO_DATES)
        row = candidates[0].snapshot
        dates = (row.signal_date, row.asof_date)
        return Selection(
            tuple(SelectedSecurity(c.security, score=getattr(c, "score", None), payload=c) for c in candidates),
            len(candidates), dates=dates,
        )
