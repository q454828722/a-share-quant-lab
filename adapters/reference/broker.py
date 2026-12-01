"""A small, deterministic mainland-China equity execution simulator."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime
from math import floor

from adapters.execution_checks import capacity_shares, check_fill
from adapters.ledger_core import CashJournalEntry, CorporateActionCore
from adapters.personal_tax import PersonalTaxLedger
from contracts.instruments import STOCK_RULES, InstrumentRegistry
from contracts.models import (
    Bar,
    CorporateActionApplication,
    CorporateActionEvent,
    DailyMarketState,
    FillEvent,
    InstrumentRules,
    OrderIntent,
    PortfolioState,
    Position,
    RejectedOrder,
    RejectReason,
    SecurityId,
    Side,
    StrategyParams,
)


class ReferenceBroker:
    """In-memory implementation of :class:`contracts.ports.BrokerPort`.

    Cash is kept at full float precision (``cash_precision = None``), unlike the
    Hikyuu adapter which rounds the account balance to cents after every cash
    movement.  The conservation checker reads this attribute to replay the same
    arithmetic instead of widening its tolerance.

    By default orders are all-or-nothing.  This makes a rejected order (and the
    reason for it) reproducible, instead of silently changing a strategy's intent.
    With ``params.partial_fill`` an order beyond bar/ADV capacity is truncated to
    whole lots and the remainder is left to later execution-window sessions.
    """

    cash_precision: int | None = None

    def __init__(
        self,
        initial_cash: float = 0.0,
        params: StrategyParams | None = None,
        *,
        max_adv_participation: float | None = None,
        board_lot: int | None = None,
        commission_rate: float | None = None,
        min_commission: float | None = None,
        slippage_rate: float | None = None,
        instruments: InstrumentRegistry | None = None,
    ) -> None:
        p = params or StrategyParams()
        self._params = p
        self._instruments = instruments
        self._tax = PersonalTaxLedger() if p.account_tax_model == "cn_individual_fifo" else None
        self._bar_filled_shares: dict[tuple[SecurityId, datetime | date], int] = {}
        self._cash = float(initial_cash)
        self._positions: dict[SecurityId, Position] = {}
        self._orders: list[OrderIntent] = []
        self._pending: list[OrderIntent] = []
        self._fills: list[FillEvent] = []
        self._rejections: list[RejectedOrder] = []
        self._cash_journal: list[CashJournalEntry] = []
        self._tax_payments: list[float] = []
        self._marks: dict[SecurityId, float] = {}
        self._requested_notional: dict[SecurityId, float] = {}
        self.max_adv_participation = p.max_daily_adv_participation if max_adv_participation is None else max_adv_participation
        self.board_lot = p.board_lot if board_lot is None else board_lot
        self.commission_rate = p.commission_rate if commission_rate is None else commission_rate
        self.min_commission = p.min_commission if min_commission is None else min_commission
        self.slippage_rate = p.slippage_rate if slippage_rate is None else slippage_rate
        # Corporate actions may have a legal ex-date, a later observed market
        # date, and still later cash/share settlement dates.  The shared core
        # keeps the entitlement snapshot from the legal accounting session.
        self._corporate_actions = CorporateActionCore(self, p, self._tax)

    def _is_etf(self, security: SecurityId) -> bool:
        """Only an explicitly registered ETF leaves the legacy stock path."""
        return self._instruments is not None and self._instruments.is_etf(security)

    def _rules_for(self, security: SecurityId) -> InstrumentRules:
        if self._instruments is None:
            return STOCK_RULES
        return self._instruments.rules_for(security)

    def begin_day(self, value: date) -> None:
        if self._tax is not None:
            self._tax.begin_day(value)
        # Shares bought on an earlier trading day become sellable at this open.
        self._positions = {
            s: replace(p, closeable_shares=p.shares, acquired_today=0)
            for s, p in self._positions.items()
        }
        self._requested_notional = {}
        self._bar_filled_shares = {}
        self._corporate_actions.begin_day(value)

    def apply_corporate_action(self, event: CorporateActionEvent) -> CorporateActionApplication:
        return self._corporate_actions.apply(event)

    def _record_cash(self, kind: str, index: int, amount: float) -> None:
        """Append one ordered, nominal cash movement to the audit journal."""
        self._cash_journal.append(CashJournalEntry(kind, index, float(amount)))

    def _ledger_record_application(
        self,
        index: int,
        application: CorporateActionApplication,
    ) -> None:
        self._record_cash("application", index, application.cash_dividend)

    def _ledger_cash(self) -> float:
        return self._cash

    def _ledger_holding(self, security: SecurityId) -> int:
        position = self._positions.get(security)
        return position.shares if position is not None else 0

    def _ledger_is_not_held(self, security: SecurityId, shares: int) -> bool:
        return security not in self._positions

    def _ledger_credit_cash(self, amount: float) -> None:
        self._cash += amount

    def _ledger_credit_shares(
        self,
        security: SecurityId,
        shares: int,
        grant_tax: Callable[[], None],
    ) -> None:
        grant_tax()
        position = self._positions.get(security)
        if position is not None:
            new_shares = position.shares + shares
            self._positions[security] = replace(
                position,
                shares=new_shares,
                closeable_shares=position.closeable_shares + shares,
                average_cost=(position.average_cost * position.shares / new_shares) if new_shares else 0.0,
            )
        else:
            # Entitlement is captured at the accounting session; a later sale
            # must not erase the holder's listed shares.
            mark = self._marks.get(security, 0.0)
            self._positions[security] = Position(security, shares, shares, 0.0, mark, 0)

    def _ledger_round_shares(self, value: float) -> int:
        return floor(value)

    def _ledger_receivable_mark(self, security: SecurityId) -> float:
        position = self._positions.get(security)
        return (
            position.last_price
            if position is not None
            else self._marks.get(security, 0.0)
        )

    def _ledger_broker_reference(self) -> str:
        return ""

    def _ledger_dividend_taxable(self, security: SecurityId) -> bool:
        return self._rules_for(security).dividend_taxable

    def _ledger_include_pending_shares(self, security: SecurityId) -> bool:
        # Only a registered ETF can receive a later event while an earlier
        # share distribution is still awaiting its listing date.
        return self._is_etf(security)

    def _ledger_adjust_ex_price(
        self,
        security: SecurityId,
        cash_per_share: float,
        share_ratio: float,
    ) -> None:
        # Stocks and ETFs alike: the 9:30 mark on the ex-date must be the
        # ex-reference price, otherwise the account value that sizes the
        # monthly plan is overstated by shares * (cash + ratio * prior close).
        position = self._positions.get(security)
        reference = (
            position.last_price
            if position is not None
            else self._marks.get(security)
        )
        if reference is None or reference <= 0:
            return
        adjusted = reference - cash_per_share
        if share_ratio > 0:
            adjusted /= 1.0 + share_ratio
        adjusted = max(adjusted, 0.0)
        if position is not None:
            self._positions[security] = replace(position, last_price=adjusted)
        self._marks[security] = adjusted

    def _ledger_prepare_application(self, event: CorporateActionEvent, effective: date) -> None:
        pass

    def _ledger_verify_share_credit(
        self,
        security: SecurityId,
        held_before: int,
        free_shares: int,
        held_after: int,
    ) -> None:
        pass

    def _ledger_verify_conservation(self, security: SecurityId, delta: float) -> None:
        pass

    def _ledger_collect_tax(self, tax: PersonalTaxLedger) -> None:
        amount = tax.collect(self._cash)
        if amount:
            self._cash -= amount
            self._tax_payments.append(amount)
            self._record_cash("tax", len(self._tax_payments) - 1, -amount)

    def _ledger_before_tax_close(self, value: date) -> None:
        pass

    def _ledger_unsupported_error(self, message: str) -> Exception:
        return ValueError(message)

    def submit(self, order: OrderIntent) -> None:
        self._orders.append(order)
        self._pending.append(order)

    def _reject(self, order: OrderIntent, reason: RejectReason, detail: str = "") -> None:
        self._rejections.append(RejectedOrder(order, reason, detail))

    def process(self, timestamp: datetime, bars: Mapping[SecurityId, Bar], states: Mapping[SecurityId, DailyMarketState]) -> Sequence[FillEvent]:
        emitted: list[FillEvent] = []
        pending, self._pending = self._pending, []
        for order in pending:
            bar, state = bars.get(order.security), states.get(order.security)
            if bar is None or state is None:
                self._reject(order, RejectReason.NO_BAR)
                continue
            if state.paused:
                self._reject(order, RejectReason.PAUSED)
                continue
            # Risk-warning names cannot be opened, but an existing position must
            # remain sellable subject to pause, T+1 and limit-down constraints.
            if state.is_st and order.side is Side.BUY:
                self._reject(order, RejectReason.ST)
                continue
            if bar.open <= 0:
                self._reject(order, RejectReason.INVALID_PRICE)
                continue
            if order.target_shares <= 0:
                self._reject(order, RejectReason.INVALID_LOT)
                continue
            etf = self._is_etf(order.security)
            rules = self._rules_for(order.security)
            lot_size = rules.lot_size if etf else self.board_lot
            if order.side is Side.BUY and state.up_limit is not None and bar.open >= state.up_limit:
                self._reject(order, RejectReason.LIMIT_UP)
                continue
            if order.side is Side.SELL and state.down_limit is not None and bar.open <= state.down_limit:
                self._reject(order, RejectReason.LIMIT_DOWN)
                continue
            position = self._positions.get(order.security)
            held = position.shares if position else 0
            closeable = position.closeable_shares if position else 0
            is_full_exit = order.side is Side.SELL and order.target_shares == held
            if order.target_shares % lot_size and not is_full_exit:
                self._reject(order, RejectReason.INVALID_LOT)
                continue
            if order.side is Side.SELL and order.target_shares > closeable:
                self._reject(order, RejectReason.T_PLUS_ONE)
                continue
            slippage = self._params.etf_slippage_rate if etf else self.slippage_rate
            price = bar.open * (1 + slippage if order.side is Side.BUY else 1 - slippage)
            # An ETF intraday bar carries the previous session's full-day
            # volume at every cutoff.  Capacity must therefore accumulate per
            # (security, session), not per timestamp, or the same volume could
            # be consumed again at each sell/buy/retry moment of the day.
            key = (order.security, timestamp.date() if etf else timestamp)
            partial = self._params.partial_fill
            invalid = check_fill(order, timestamp, bar, state, price,
                                 self._bar_filled_shares.get(key, 0), self._params.max_bar_participation,
                                 check_capacity=not partial, supported=etf)
            if invalid is not None:
                self._reject(order, *invalid)
                continue
            if partial:
                # Truncate to the remaining bar/ADV capacity; the execution window
                # re-submits the unfilled remainder on its later sessions.
                fillable = capacity_shares(
                    order, bar, state,
                    used_bar_shares=self._bar_filled_shares.get(key, 0),
                    requested_notional=self._requested_notional.get(order.security, 0.0),
                    bar_participation=self._params.max_bar_participation,
                    adv_participation=self.max_adv_participation,
                    board_lot=lot_size,
                )
                if fillable <= 0:
                    self._reject(order, RejectReason.ADV_CAPACITY, "partial fill: no remaining capacity")
                    continue
                order = replace(order, target_shares=fillable)
            requested = order.target_shares * bar.open
            if order.max_notional is not None and requested > order.max_notional + 1e-9:
                self._reject(order, RejectReason.ADV_CAPACITY, "order max_notional")
                continue
            prior = self._requested_notional.get(order.security, 0.0)
            if state.adv20 is not None and prior + requested > state.adv20 * self.max_adv_participation + 1e-9:
                self._reject(order, RejectReason.ADV_CAPACITY)
                continue
            # Capacity is consumed by every valid request, including one which then
            # cannot be funded, so splitting a day's demand cannot bypass the cap.
            self._requested_notional[order.security] = prior + requested
            gross = order.target_shares * price
            commission = max(self.min_commission, gross * self.commission_rate)
            transfer_fee = gross * self._params.transfer_fee_rate if rules.transfer_fee else 0.0
            stamp_tax = (
                gross * (0.0005 if timestamp.date() >= date(2023, 8, 28) else 0.001)
                if order.side is Side.SELL and rules.stamp_tax
                else 0.0
            )
            if order.side is Side.BUY and self._cash + 1e-9 < gross + commission + transfer_fee:
                self._reject(order, RejectReason.CASH)
                continue
            self._marks[order.security] = price
            same_day_sellable = etf and rules.t_plus_zero
            if order.side is Side.BUY:
                self._cash -= gross + commission + transfer_fee
                if position:
                    new_shares = position.shares + order.target_shares
                    avg = (position.average_cost * position.shares + gross + commission + transfer_fee) / new_shares
                    self._positions[order.security] = replace(
                        position,
                        shares=new_shares,
                        closeable_shares=position.closeable_shares
                        + (order.target_shares if same_day_sellable else 0),
                        average_cost=avg,
                        last_price=price,
                        acquired_today=position.acquired_today + order.target_shares,
                    )
                else:
                    self._positions[order.security] = Position(
                        order.security,
                        order.target_shares,
                        order.target_shares if same_day_sellable else 0,
                        (gross + commission + transfer_fee) / order.target_shares,
                        price,
                        order.target_shares,
                    )
            else:
                self._cash += gross - commission - stamp_tax - transfer_fee
                remaining = held - order.target_shares
                if remaining:
                    assert position is not None
                    # A T+0 instrument can sell shares acquired earlier on the
                    # same session; acquired_today must never exceed the shares
                    # that remain (validate_position enforces that invariant).
                    self._positions[order.security] = replace(
                        position,
                        shares=remaining,
                        closeable_shares=closeable - order.target_shares,
                        acquired_today=min(position.acquired_today, remaining),
                        last_price=price,
                    )
                else:
                    del self._positions[order.security]
            self._bar_filled_shares[key] = self._bar_filled_shares.get(key, 0) + order.target_shares
            fill = FillEvent(order.order_id, timestamp, order.security, order.side, order.target_shares, price, commission, stamp_tax, abs(price - bar.open), transfer_fee)
            self._fills.append(fill)
            costs = fill.commission + fill.stamp_tax + fill.transfer_fee
            self._record_cash(
                "fill",
                len(self._fills) - 1,
                -(gross + costs) if order.side is Side.BUY else gross - costs,
            )
            if self._tax is not None and self._ledger_dividend_taxable(order.security):
                self._tax.trade(order.security, order.target_shares if order.side is Side.BUY else -order.target_shares)
            emitted.append(fill)
        return tuple(emitted)

    def transfer_cash(self, timestamp: datetime, amount: float) -> None:
        """Move cash between the stock account and an external sleeve (+ in, - out)."""
        if amount < 0 and self._cash + 1e-9 < -amount:
            raise ValueError("insufficient cash for transfer")
        self._cash += amount

    def portfolio(self, timestamp: datetime) -> PortfolioState:
        return PortfolioState(
            timestamp,
            self._cash,
            dict(self._positions),
            self._corporate_actions.receivables(),
            tax_liability=self._tax.liability(timestamp.date()) if self._tax is not None else 0.0,
            tax_paid=self._tax.paid if self._tax is not None else 0.0,
        )

    def mark_to_market(self, prices: Mapping[SecurityId, float]) -> None:
        """Persist closing marks for holdings and unlisted-share receivables."""
        self._marks.update({security: float(price) for security, price in prices.items()})
        self._positions = {
            security: replace(position, last_price=float(prices.get(security, position.last_price)))
            for security, position in self._positions.items()
        }

    def close_day(self, value: date) -> None:
        self._corporate_actions.close_day(value)

    def orders(self) -> Sequence[OrderIntent]: return tuple(self._orders)
    def fills(self) -> Sequence[FillEvent]: return tuple(self._fills)
    def rejections(self) -> Sequence[RejectedOrder]: return tuple(self._rejections)
    def cash_journal(self) -> Sequence[CashJournalEntry]: return tuple(self._cash_journal)
    def tax_payments(self) -> Sequence[float]: return tuple(self._tax_payments)
    def corporate_action_applications(self) -> Sequence[CorporateActionApplication]:
        return self._corporate_actions.applications()


Broker = ReferenceBroker
