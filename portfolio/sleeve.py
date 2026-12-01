"""Defensive ETF sleeve (``params.defensive_etf``) held inside the account.

The sleeve is no longer an external cash box: the ETF is a normal account
position traded through the broker.  This module only owns the two decisions
that belong to the sleeve itself:

* the *last* target of a rebalance plan (net change only), and
* the reporting value of the account's defensive ETF holding.

Everything else -- orders, settlement, fees, dividends, valuation -- goes
through the same broker and market-data path as a stock.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime, time
from math import ceil, floor, isfinite
from typing import Any

from contracts.instruments import InstrumentRegistry
from contracts.models import (
    ExecutionPhase,
    OrderIntent,
    PortfolioState,
    RejectReason,
    SecurityId,
    Side,
    StrategyParams,
    TargetPlan,
    TargetPosition,
)

from .overlays import DiagnosticRecorder


class DefensiveSleeve:
    def __init__(self, market_data: Any, params: StrategyParams,
                 record: DiagnosticRecorder,
                 buy_cost: Callable[[int, float], float] | None = None) -> None:
        self.market_data = market_data
        self.params = params
        self.record = record
        self.buy_cost = buy_cost or self._default_buy_cost
        self._no_price_days: set[date] = set()
        code = (params.defensive_etf or "").strip()
        self.code = code
        self.security = SecurityId(code) if code else None
        registry = getattr(market_data, "instruments", None)
        self.instruments = registry if isinstance(registry, InstrumentRegistry) else InstrumentRegistry.load_default()
        self.lot_size = (
            self.instruments.rules_for(self.security).lot_size
            if self.security is not None
            else params.board_lot
        )

    @property
    def enabled(self) -> bool:
        return self.security is not None

    def is_etf(self, security: SecurityId) -> bool:
        return self.instruments.is_etf(security)

    def lot_size_for(self, security: SecurityId) -> int:
        """Instrument rule lot size for an ETF; the configured board lot otherwise."""
        if not self.instruments.is_etf(security):
            return self.params.board_lot
        return self.instruments.rules_for(security).lot_size

    def held_shares(self, portfolio: PortfolioState) -> int:
        if self.security is None:
            return 0
        position = portfolio.positions.get(self.security)
        return position.shares if position is not None else 0

    def etf_value(self, portfolio: PortfolioState) -> float:
        """Close market value of the defensive ETF position (receivables excluded)."""
        if self.security is None:
            return 0.0
        position = portfolio.positions.get(self.security)
        return position.shares * position.last_price if position is not None else 0.0

    def attach_target(
        self,
        plan: TargetPlan,
        portfolio: PortfolioState,
        *,
        schedule: Any,
        signal_day: date,
        execution_day: date,
        frequency: Any,
        bars_at: Callable[[Sequence[SecurityId], date, Any], Mapping[SecurityId, Any]],
    ) -> TargetPlan:
        """Append the defensive ETF as the last, net-change-only target.

        ``keep_existing`` plans keep their holdings without a target.  When the
        ETF reference price is unavailable the existing position is also kept
        unchanged (the execution state machine recognises the hold marker)
        instead of being interpreted as an unwanted zero target.
        """
        if not self.enabled:
            return plan
        held = self.held_shares(portfolio)
        base = {
            "defensive_target_security": self.code,
            "defensive_target_shares": held,
            "defensive_reference_price": None,
        }
        if plan.keep_existing:
            return replace(plan, diagnostics={**plan.diagnostics, **base})
        price = self._reference_price(schedule, signal_day, execution_day, frequency, bars_at)
        if price is None:
            self.record("defensive_etf_no_price", execution_day, security=self.code)
            return replace(plan, diagnostics={
                **plan.diagnostics,
                **base,
                "defensive_hold_security": self.code,
            })
        planned_buys = sum(target.executable_shares * target.reference_price for target in plan.targets)
        total_value = portfolio.total_value
        available = (
            total_value
            - planned_buys * (1.0 + self.params.slippage_rate)
            - self.params.defensive_cash_reserve * total_value
        )
        shares = max(0, int(floor(available / price / self.lot_size)) * self.lot_size)
        target = TargetPosition(
            self.security,
            len(plan.targets) + 1,
            shares,
            shares,
            price,
            0.0,
        )
        return replace(plan, targets=(*plan.targets, target), diagnostics={
            **plan.diagnostics,
            **base,
            "defensive_target_shares": shares,
            "defensive_reference_price": price,
        })

    def _default_buy_cost(self, shares: int, price: float) -> float:
        """Fallback matching ``ExecutionStateMachine._buy_cost``."""
        notional = shares * price * (1.0 + self.params.slippage_rate)
        return (
            notional
            + max(self.params.min_commission, notional * self.params.commission_rate)
            + notional * self.params.transfer_fee_rate
        )

    def _planned_shares(self, plan: TargetPlan) -> int | None:
        """Frozen plan target, or None when the sleeve must not trade."""
        if self.security is None or plan.keep_existing:
            return None
        if plan.diagnostics.get("defensive_hold_security") == self.code:
            return None
        for target in plan.targets:
            if target.security == self.security:
                return int(target.executable_shares)
        if plan.diagnostics.get("defensive_target_security") == self.code:
            return int(plan.diagnostics.get("defensive_target_shares") or 0)
        return None

    def _bar_price(self, day: date, bars: Mapping[SecurityId, Any]) -> float | None:
        """Today's ETF execution reference (the intraday bar exposes the open)."""
        bar = bars.get(self.security) if self.security is not None else None
        price = float(bar.open) if bar is not None else 0.0
        if isfinite(price) and price > 0:
            return price
        if self.security is not None and day not in self._no_price_days:
            self._no_price_days.add(day)
            self.record("defensive_etf_no_price", day, security=self.code)
        return None

    def _visible_price(self, security: SecurityId, bars: Mapping[SecurityId, Any] | None) -> float | None:
        """Open of the bar the fill model will use in this phase, if visible.

        ``bars`` is the mapping the runner has already fetched for the phase
        (sell bar before stock buys; buy bar after re-fetch under NextClose).
        A missing bar (halted / no same-day row) returns ``None`` so the frozen
        plan reference remains the reservation price.  This never reads a later
        bar: the caller passes exactly the bar it is about to trade on.
        """
        bar = bars.get(security) if bars else None
        price = float(bar.open) if bar is not None else 0.0
        return price if isfinite(price) and price > 0 else None

    def _required_cash(
        self,
        plan: TargetPlan,
        portfolio: PortfolioState,
        bars: Mapping[SecurityId, Any] | None = None,
    ) -> float:
        """Cash still needed for every unfinished stock purchase.

        Reservation price is ``max(plan reference, visible bar open)``.  Under
        ``BarOpenSchedule`` the sell phase sees the same 10:00 bar that fills
        the sale; under ``NextCloseSchedule`` the buy phase re-fetches the
        10:15 bar and uses its close-as-open fill price.  Both are bars the
        runner already holds at that instant, so this is not future data.
        """
        required = 0.0
        for target in plan.targets:
            if target.security == self.security:
                continue
            current = portfolio.positions.get(target.security)
            missing = max(target.executable_shares - (current.shares if current else 0), 0)
            if not missing:
                continue
            price = float(target.reference_price)
            visible = self._visible_price(target.security, bars)
            if visible is not None and visible > price:
                price = visible
            required += self.buy_cost(missing, price)
        return required

    def _etf_buy_cost(self, shares: int, price: float) -> float:
        """Cash needed for an ETF purchase, including its own commission.

        Mirrors ``ReferenceBroker``: the commission base is the
        slippage-adjusted notional and the minimum commission applies per
        order.  Registered ETFs are exempt from stamp tax and transfer fee.
        """
        if shares <= 0 or price <= 0:
            return 0.0
        notional = shares * price * (1.0 + self.params.etf_slippage_rate)
        commission = max(self.params.min_commission, notional * self.params.commission_rate)
        rules = self.instruments.rules_for(self.security) if self.security is not None else None
        transfer = notional * self.params.transfer_fee_rate if rules is not None and rules.transfer_fee else 0.0
        return notional + commission + transfer

    def cap_shares(
        self,
        plan: TargetPlan,
        portfolio: PortfolioState,
        price: float,
        bars: Mapping[SecurityId, Any] | None = None,
    ) -> int:
        """Largest defensible holding from *actual* account state.

        The stock book is protected first: only cash left after the reserve and
        every unfinished stock purchase (at ``max(reference, visible bar)``
        plus the state machine's ``_buy_cost``) may stay in the ETF.  The final
        purchase quantity is then fitted against cash including the ETF's own
        commission (and minimum commission), stepping down by whole lots.
        """
        if self.security is None or price <= 0:
            return 0
        held = self.held_shares(portfolio)
        etf_value = held * price
        total_value = portfolio.total_value - self.etf_value(portfolio) + etf_value
        reserve = self.params.defensive_cash_reserve * total_value
        required = self._required_cash(plan, portfolio, bars)
        budget = portfolio.cash + etf_value - reserve - required
        denominator = price * (1.0 + self.params.etf_slippage_rate)
        if budget <= 0 or denominator <= 0:
            return 0
        whole = int(floor(budget / denominator / self.lot_size)) * self.lot_size
        # Only the incremental purchase needs cash; sell-downs are never
        # blocked by the commission test.
        available_cash = portfolio.cash - reserve - required
        while whole > held and self._etf_buy_cost(whole - held, price) > available_cash + 1e-9:
            whole -= self.lot_size
        return max(whole, 0)

    def _etf_sell_proceeds(self, shares: int, price: float) -> float:
        """Net cash from an ETF sale (commission is charged on the gross)."""
        if shares <= 0 or price <= 0:
            return 0.0
        gross = shares * price * (1.0 - self.params.etf_slippage_rate)
        commission = max(self.params.min_commission, gross * self.params.commission_rate)
        rules = self.instruments.rules_for(self.security) if self.security is not None else None
        transfer = gross * self.params.transfer_fee_rate if rules is not None and rules.transfer_fee else 0.0
        return gross - commission - transfer

    def _unfinished_stock_buys(self, plan: TargetPlan, portfolio: PortfolioState) -> bool:
        """Whether any planned stock purchase still has shares to fill."""
        for target in plan.targets:
            if target.security == self.security or target.executable_shares <= 0:
                continue
            current = portfolio.positions.get(target.security)
            held = current.shares if current is not None else 0
            if target.executable_shares > held:
                return True
        return False

    def daily_target(
        self, plan: TargetPlan, portfolio: PortfolioState, price: float
    ) -> int | None:
        planned = self._planned_shares(plan)
        if planned is None:
            return None
        return min(planned, self.cap_shares(plan, portfolio, price))

    def _order(
        self,
        plan: TargetPlan,
        timestamp: datetime,
        day_index: int,
        side: Side,
        shares: int,
    ) -> OrderIntent:
        assert self.security is not None
        order_id = f"{plan.plan_id}-{day_index:02d}-{self.code}-{side.value}-defensive"
        phase = ExecutionPhase.SELL if side is Side.SELL else ExecutionPhase.BUY
        return OrderIntent(order_id, timestamp, self.security, side, shares, phase,
                           plan_id=plan.plan_id)

    def sell_orders(
        self,
        plan: TargetPlan,
        portfolio: PortfolioState,
        day: date,
        day_index: int,
        bars: Mapping[SecurityId, Any],
        timestamp: datetime,
    ) -> tuple[OrderIntent, ...]:
        """Sell only for a real cash gap or a planned-target overweight.

        ``defensive_cash_reserve`` constrains purchases only; it never forces
        an ETF sale.  In the liquidation-extension (RETRY) phase no further
        stock purchases are attempted, so the funding requirement is zero and
        only an overweight over the frozen plan target can still sell.
        """
        planned = self._planned_shares(plan)
        price = self._bar_price(day, bars)
        if planned is None or price is None:
            return ()
        held = self.held_shares(portfolio)
        if held <= 0:
            return ()
        retry = day_index >= self.params.execution_window_days
        required = 0.0 if retry else self._required_cash(plan, portfolio, bars)
        cash_gap = max(required - portfolio.cash, 0.0)

        overweight = 0
        if held > planned:
            difference = held - planned
            overweight = held if planned == 0 else (difference // self.lot_size) * self.lot_size
        funding = 0
        if cash_gap > 0:
            proceeds_per_share = price * (1.0 - self.params.etf_slippage_rate)
            if proceeds_per_share > 0:
                needed = int(ceil(cash_gap / proceeds_per_share))
                funding = ((needed + self.lot_size - 1) // self.lot_size) * self.lot_size
                # Include the sale's own commission (minimum applies per order).
                while funding < held and self._etf_sell_proceeds(funding, price) < cash_gap:
                    funding += self.lot_size
        shares = max(overweight, funding)
        if shares <= 0:
            return ()
        shares = min(shares, held)
        if shares * price < self.params.min_trade_value:
            return ()
        reason = "overweight" if overweight >= funding else "cash_gap"
        self.record(
            "defensive_etf_sell", day, security=self.code, shares=shares, reason=reason,
            held=held, planned=planned, cash=portfolio.cash, required=required,
            price=price, retry=retry,
        )
        return (self._order(plan, timestamp, day_index, Side.SELL, shares),)

    def buy_orders(
        self,
        plan: TargetPlan,
        portfolio: PortfolioState,
        day: date,
        day_index: int,
        bars: Mapping[SecurityId, Any],
        timestamp: datetime,
        *,
        allow: bool = True,
        rejections: Sequence[Any] = (),
    ) -> tuple[OrderIntent, ...]:
        """Buy up to ``min(plan, today's cap)`` after every stock buy was tried.

        While the execution window still has sessions left and any planned
        stock purchase is unfinished, the ETF does not buy: an early purchase
        would only be sold again when the next stock fill needs the cash.  The
        last window session (or the moment all stock targets are complete) is
        the earliest purchase point.
        """
        if not allow or plan.diagnostics.get("sell_only"):
            return ()
        planned = self._planned_shares(plan)
        price = self._bar_price(day, bars)
        if planned is None or price is None:
            return ()
        last_window_day = day_index >= self.params.execution_window_days - 1
        if not last_window_day and self._unfinished_stock_buys(plan, portfolio):
            return ()
        target = min(planned, self.cap_shares(plan, portfolio, price, bars))
        held = self.held_shares(portfolio)
        if target <= held:
            return ()
        shares = ((target - held) // self.lot_size) * self.lot_size
        if shares <= 0 or shares * price < self.params.min_trade_value:
            return ()
        if self._cash_rejected_stock(day, rejections):
            return ()
        return (self._order(plan, timestamp, day_index, Side.BUY, shares),)

    def _cash_rejected_stock(self, day: date, rejections: Sequence[Any]) -> bool:
        """No ETF purchase on a day a stock buy was rejected for lack of cash."""
        for rejection in rejections:
            order = rejection.order
            if (
                order.side is Side.BUY
                and order.security != self.security
                and rejection.reason is RejectReason.CASH
                and order.timestamp.date() == day
            ):
                return True
        return False

    def _reference_price(
        self,
        schedule: Any,
        signal_day: date,
        execution_day: date,
        frequency: Any,
        bars_at: Callable[[Sequence[SecurityId], date, Any], Mapping[SecurityId, Any]],
    ) -> float | None:
        assert self.security is not None
        try:
            prices = schedule.reference_prices(
                (self.security,), signal_day, execution_day, self.market_data, frequency, bars_at
            )
        except (KeyError, ValueError, FileNotFoundError, OSError):
            return None
        value = prices.get(self.security, prices.get(self.code))
        if value is None:
            return None
        try:
            price = float(value)
        except (TypeError, ValueError):
            return None
        return price if isfinite(price) and price > 0 else None

    def corporate_actions(
        self, day: date, positions: Mapping[SecurityId, Any]
    ) -> tuple[Any, ...]:
        """ETF events for the held registered ETFs, ordered by code then action id."""
        held = tuple(sorted(
            (security for security in positions if self.instruments.is_etf(security)),
            key=lambda security: security.code,
        ))
        if not held:
            return ()
        loader = getattr(self.market_data, "etf_corporate_actions", None)
        if not callable(loader):
            return ()
        events = loader(day, held)
        return tuple(sorted(events, key=lambda event: (event.security.code, event.action_id)))

    def missing_daily_rows(
        self, day: date, positions: Mapping[SecurityId, Any]
    ) -> tuple[SecurityId, ...]:
        """Held ETFs without a daily row for ``day`` (yellow-line diagnostic)."""
        held = tuple(sorted(
            (security for security in positions if self.instruments.is_etf(security)),
            key=lambda security: security.code,
        ))
        if not held:
            return ()
        loader = getattr(self.market_data, "closing_bars", None)
        if callable(loader):
            bars = loader(held, day)
        else:
            bars = self.market_data.bars(
                held,
                datetime.combine(day, time.min),
                datetime.combine(day, time.max),
                "15m",
            )
        present = {
            bar.security
            for bar in bars
            if bar.timestamp.date() == day
        }
        return tuple(security for security in held if security not in present)

    def incomplete_daily_rows(
        self, day: date, positions: Mapping[SecurityId, Any], plan: TargetPlan | None = None
    ) -> tuple[str, ...]:
        """Held/targeted ETF rows with missing daily fields (once per day).

        Covers the defensive ETF (held or targeted) and every other registered
        ETF the account holds, e.g. the satellites of a multi-leg strategy.
        """
        wanted: list[SecurityId] = []
        if self.security is not None:
            position = positions.get(self.security)
            held = position is not None and position.shares > 0
            targeted = plan is not None and any(
                target.security == self.security for target in plan.targets
            )
            if held or targeted:
                wanted.append(self.security)
        wanted.extend(sorted(
            (security for security, position in positions.items()
             if security != self.security and position is not None and position.shares > 0
             and self.instruments.is_etf(security)),
            key=lambda security: security.code,
        ))
        if not wanted:
            return ()
        loader = getattr(self.market_data, "etf_data_gaps", None)
        if not callable(loader):
            return ()
        try:
            gaps = loader(tuple(wanted))
        except TypeError:
            gaps = loader()
        return tuple(sorted({
            gap.security.code for gap in gaps
            if gap.trade_date == day and gap.security in wanted
        }))
