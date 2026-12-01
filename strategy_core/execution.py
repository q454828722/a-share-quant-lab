"""A deterministic, calendar-driven rebalance order state machine."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

from contracts.models import (
    ExecutionPhase,
    OrderIntent,
    PortfolioState,
    SecurityId,
    Side,
    StrategyParams,
    TargetPlan,
)
from strategy_core.domain import (
    closeable_sell_shares,
    target_shares,
    trade_unit,
    validate_target_plan,
)


@dataclass
class ExecutionStateMachine:
    """Generate intents for a fixed plan, without relying on wall-clock time.

    ``day_index`` is zero based.  Days 0..``execution_window_days - 1`` can buy;
    subsequent extension days only try to complete required sells.
    """

    params: StrategyParams = field(default_factory=StrategyParams)
    diagnostics: list[dict[str, object]] = field(default_factory=list, init=False)
    # Optional per-instrument lot size.  None keeps the global board_lot for
    # every security, which is the historical stock-only behaviour.
    lot_size_for: Callable[[SecurityId], int] | None = None

    def phase_for_day(self, day_index: int) -> ExecutionPhase:
        if day_index < 0 or day_index >= self.params.execution_window_days + self.params.liquidation_extension_days:
            raise ValueError("day_index is outside the execution window")
        return ExecutionPhase.SELL if day_index < self.params.execution_window_days else ExecutionPhase.RETRY

    def generate(
        self, plan: TargetPlan, portfolio: PortfolioState, timestamp: datetime, day_index: int,
        *, count_pending_sell_proceeds: bool = True,
    ) -> tuple[OrderIntent, ...]:
        validate_target_plan(plan)
        phase = self.phase_for_day(day_index)
        self.diagnostics = []
        # ``keep_existing`` is an explicit no-rebalance decision.  An empty
        # target tuple must not be interpreted as a zero-target liquidation,
        # including during the liquidation extension.
        if plan.keep_existing:
            return ()
        target_map = {t.security: t for t in plan.targets}
        # The defensive sleeve owns its own orders (actual cash, daily cap); the
        # stock state machine must never emit them.  Without the diagnostic the
        # path below is byte-for-byte the historical stock-only behaviour.
        defensive_code = plan.diagnostics.get("defensive_target_security")
        # A defensive ETF without an executable reference price is deliberately
        # absent from the plan; it must keep its existing holding (not be sold
        # as an unwanted position).
        held_defensive = plan.diagnostics.get("defensive_hold_security")
        # Explicit targets (see ``TargetPlanner._explicit_targets``).  A frozen
        # target never trades: its share count was copied from the holding at
        # plan time, so a later split (513100.SH 1:5 on 2022-01-14) would
        # otherwise read as an overweight and sell 4/5 of the position.  A
        # window-only target trades inside the execution window, never in the
        # liquidation extension.  Both keys absent: historical behaviour.
        skipped = set(plan.diagnostics.get("frozen_target_securities") or ())
        if phase is ExecutionPhase.RETRY:
            skipped.update(plan.diagnostics.get("window_only_target_securities") or ())
        sells: list[tuple[SecurityId, int]] = []
        for security in sorted(portfolio.positions, key=lambda x: x.code):
            if defensive_code == security.code or security.code in skipped:
                continue
            position = portfolio.positions[security]
            desired = target_shares(plan, security)
            if desired == 0 and held_defensive == security.code and security not in target_map:
                continue
            delta = position.shares - desired
            immediately_sellable = closeable_sell_shares(position, max(delta, 0))
            # A complete exit may submit the entire odd-lot remainder. Partial
            # reductions stay board-lot aligned.
            lot = self._lot_size(security)
            shares = (
                position.shares
                if desired == 0 and immediately_sellable >= position.shares
                else trade_unit(immediately_sellable, lot)
            )
            if shares:
                sells.append((security, shares))

        # Unwanted holdings first, then overweights; security code makes ties stable.
        sells.sort(key=lambda item: (item[0] in target_map, item[0].code))
        executable_sells = [
            (security, shares) for security, shares in sells
            if shares * portfolio.positions[security].last_price >= self.params.min_trade_value
        ]
        intents = [self._intent(plan, timestamp, day_index, security, Side.SELL, shares, phase)
                   for security, shares in executable_sells]
        if phase is ExecutionPhase.RETRY:
            return tuple(intents)

        available_cash = portfolio.cash
        if count_pending_sell_proceeds:
            # Single-call mode: sells and buys share one batch.  The runner
            # generates buys *after* the sell batch has already filled, so it
            # disables this: re-generated residual sells are never submitted
            # and their notional must not fund a buy (partial-fill CASH bug).
            available_cash += sum(
                shares * portfolio.positions[security].last_price
                for security, shares in executable_sells
            )
        # Rank drives buy priority; plan quantities stay frozen, only the submitted
        # delta is lowered by full lots if current cash cannot cover it.
        for target in sorted(plan.targets, key=lambda t: (t.rank, t.security.code)):
            if defensive_code == target.security.code or target.security.code in skipped:
                continue
            current = portfolio.positions.get(target.security)
            held = 0 if current is None else current.shares
            lot = self._lot_size(target.security)
            requested = trade_unit(max(target.executable_shares - held, 0), lot)
            if not requested:
                continue
            price = target.reference_price
            fitted = self._cash_fit(requested, price, available_cash, lot)
            if fitted < requested:
                self.diagnostics.append({"security": target.security.code, "requested_shares": requested,
                                         "fitted_shares": fitted, "reason": "cash_shortage"})
            if fitted and fitted * price >= self.params.min_trade_value:
                intents.append(self._intent(plan, timestamp, day_index, target.security, Side.BUY, fitted, ExecutionPhase.BUY))
                available_cash -= self._buy_cost(fitted, price)
        return tuple(intents)

    generate_orders = generate
    orders_for_day = generate

    def _lot_size(self, security: SecurityId) -> int:
        if self.lot_size_for is None:
            return self.params.board_lot
        return int(self.lot_size_for(security))

    def _cash_fit(self, shares: int, price: float, cash: float, lot: int | None = None) -> int:
        lot = self.params.board_lot if lot is None else lot
        quantity = shares
        while quantity and self._buy_cost(quantity, price) > cash + 1e-9:
            quantity -= lot
        return quantity

    def buy_cost(self, shares: int, price: float) -> float:
        """Public estimate used by the defensive sleeve's stock reservation."""
        return self._buy_cost(shares, price)

    def _buy_cost(self, shares: int, price: float) -> float:
        notional = shares * price * (1.0 + self.params.slippage_rate)
        return notional + max(self.params.min_commission, notional * self.params.commission_rate) + notional * self.params.transfer_fee_rate

    @staticmethod
    def _intent(plan: TargetPlan, timestamp: datetime, day: int, security: SecurityId, side: Side,
                shares: int, phase: ExecutionPhase) -> OrderIntent:
        order_id = f"{plan.plan_id}-{day:02d}-{security.code}-{side.value}"
        return OrderIntent(order_id, timestamp, security, side, shares, phase, plan_id=plan.plan_id)


RebalanceExecutor = ExecutionStateMachine
