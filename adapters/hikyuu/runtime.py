"""Hikyuu-backed implementation of :class:`contracts.ports.BrokerPort`.

This module deliberately has no in-memory-account fallback.  Hikyuu's
``TradeManager`` is created at construction time and is the source of truth for
cash, positions and transactions.  The small amount of state kept here is only
execution metadata that TradeManager does not model (queued intents, daily ADV
consumption, and the contract's T+1 closeable-share view).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime
from importlib import import_module
from pathlib import Path
from tempfile import gettempdir
from typing import Any

from adapters.execution_checks import capacity_shares, check_fill
from adapters.ledger_core import CashJournalEntry, CorporateActionCore
from adapters.personal_tax import PersonalTaxLedger
from contracts.models import (
    Bar,
    CorporateActionApplication,
    CorporateActionEvent,
    DailyMarketState,
    FillEvent,
    OrderIntent,
    PortfolioState,
    Position,
    RejectedOrder,
    RejectReason,
    SecurityId,
    Side,
    StrategyParams,
)


class HikyuuRuntimeError(RuntimeError):
    """The installed Hikyuu runtime cannot provide a safe broker operation."""


class HikyuuUnavailableError(HikyuuRuntimeError):
    """Raised instead of silently substituting an application-owned account."""


def _load_hikyuu() -> Any:
    try:
        return import_module("hikyuu")
    except Exception as exc:
        raise HikyuuUnavailableError(
            "Hikyuu 2.8.1 is required for HikyuuBroker; no Python-account fallback is available"
        ) from exc


class HikyuuBroker:
    """A conservative mainland-equity execution adapter backed by TradeManager.

    ``TradeManager`` stores cash rounded to cents after every movement; the
    attribute below lets the independent conservation ledger replay the same
    rounding rather than compare full-precision arithmetic with a wide
    tolerance.

    ``TradeManager.buy`` / ``sell`` are called for every accepted fill.  A false
    or failed Hikyuu call is an explicit runtime error; it is never converted to
    a locally simulated transaction.
    """

    cash_precision: int | None = 2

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
        trade_manager: Any | None = None,
        registry_dir: str | Path | None = None,
    ) -> None:
        self._hk = _load_hikyuu()
        self._params = params or StrategyParams()
        self._tax = PersonalTaxLedger() if self._params.account_tax_model == "cn_individual_fifo" else None
        if self._tax is not None and trade_manager is not None:
            raise ValueError("personal tax requires a fresh account with complete acquisition history")
        self._bar_filled_shares: dict[tuple[SecurityId, datetime], int] = {}
        self.max_adv_participation = (
            self._params.max_daily_adv_participation
            if max_adv_participation is None
            else max_adv_participation
        )
        self.board_lot = self._params.board_lot if board_lot is None else board_lot
        self.commission_rate = self._params.commission_rate if commission_rate is None else commission_rate
        self.min_commission = self._params.min_commission if min_commission is None else min_commission
        self.slippage_rate = self._params.slippage_rate if slippage_rate is None else slippage_rate
        self._cost_type: Any | None = None
        self._active_cost: Any | None = None
        self._tm = (
            trade_manager
            if trade_manager is not None
            else self._new_trade_manager(float(initial_cash))
        )
        for name in ("buy", "sell", "cash", "get_position"):
            if not callable(getattr(self._tm, name, None)):
                raise HikyuuRuntimeError(f"TradeManager lacks required method: {name}")
        self._orders: list[OrderIntent] = []
        self._pending: list[OrderIntent] = []
        self._fills: list[FillEvent] = []
        self._rejections: list[RejectedOrder] = []
        self._cash_journal: list[CashJournalEntry] = []
        self._tax_payments: list[float] = []
        # Keep entitlement snapshots until explicit cash/share settlement dates;
        # TradeManager remains the sole cash and holding authority.
        self._requested_notional: dict[SecurityId, float] = {}
        self._acquired_today: dict[SecurityId, int] = {}
        self._marks: dict[SecurityId, float] = {}
        self._stocks: dict[SecurityId, Any] = {}
        self._registry_dir = Path(registry_dir) if registry_dir is not None else Path(gettempdir()) / "local_backtest_hikyuu_registry_v2"
        self._last_timestamp = datetime(1990, 1, 1)
        self._corporate_actions = CorporateActionCore(self, self._params, self._tax)

    def _new_trade_manager(self, initial_cash: float) -> Any:
        dt_type = getattr(self._hk, "Datetime", None)
        factory = getattr(self._hk, "crtTM", None)
        if factory is None or dt_type is None:
            raise HikyuuRuntimeError("Hikyuu lacks crtTM or Datetime")
        cost = self._cost_for(date(1990, 1, 1))
        self._active_cost = cost  # keep the Python virtual trampoline alive
        try:
            return factory(date=dt_type(199001010000), init_cash=initial_cash,
                           cost_func=cost, name="HIKYUU_BROKER")
        except Exception as exc:
            raise HikyuuRuntimeError(f"cannot construct Hikyuu TradeManager: {exc}") from exc

    def _cost_for(self, value: date) -> Any:
        """Create the exact date-aware Hikyuu cost model used for a trade.

        Hikyuu permits changing ``TradeManager.cost_func`` between records.  We
        therefore retain Hikyuu as the sole cash/cost authority while applying
        the statutory 2023-08-28 stamp-tax change and configured transfer fee.
        A complete historical transfer-fee schedule remains uncertified.
        """
        if self._cost_type is None:
            hk = self._hk
            transfer_rate = self._params.transfer_fee_rate

            class DateAwareAshareCost(hk.TradeCostBase):  # type: ignore[misc, name-defined]
                def __init__(cost_self, commission_rate: float, minimum: float) -> None:
                    super().__init__("LocalDateAwareAshareCost")
                    cost_self.commission_rate = commission_rate
                    cost_self.minimum = minimum

                def get_buy_cost(cost_self, _moment: Any, _stock: Any, price: float, number: float) -> Any:
                    gross = float(price) * float(number)
                    commission = max(cost_self.minimum, gross * cost_self.commission_rate)
                    transfer = gross * transfer_rate
                    return hk.CostRecord(commission, 0.0, transfer, 0.0, commission + transfer)

                def get_sell_cost(cost_self, moment: Any, _stock: Any, price: float, number: float) -> Any:
                    gross = float(price) * float(number)
                    commission = max(cost_self.minimum, gross * cost_self.commission_rate)
                    stamp_rate = 0.0005 if moment.date() >= date(2023, 8, 28) else 0.001
                    stamp = gross * stamp_rate
                    transfer = gross * transfer_rate
                    return hk.CostRecord(commission, stamp, transfer, 0.0, commission + stamp + transfer)

                # Hikyuu 2.8.1's public Python API is snake_case, while its
                # pybind virtual trampoline resolves the original C++ names.
                # Providing both forms supports direct calls and TM dispatch.
                def getBuyCost(cost_self, moment: Any, stock: Any, price: float, number: float) -> Any:
                    return cost_self.get_buy_cost(moment, stock, price, number)

                def getSellCost(cost_self, moment: Any, stock: Any, price: float, number: float) -> Any:
                    return cost_self.get_sell_cost(moment, stock, price, number)

                def _clone(cost_self) -> Any:
                    return DateAwareAshareCost(cost_self.commission_rate, cost_self.minimum)

            self._cost_type = DateAwareAshareCost
        try:
            return self._cost_type(self.commission_rate, self.min_commission)
        except Exception as exc:
            raise HikyuuRuntimeError(f"cannot configure date-aware Hikyuu costs: {exc}") from exc

    def _datetime(self, value: datetime) -> Any:
        try:
            return self._hk.Datetime(value.strftime("%Y%m%d%H%M"))
        except Exception as exc:
            raise HikyuuRuntimeError(f"cannot convert timestamp for Hikyuu: {value!s}: {exc}") from exc

    def _stock(self, security: SecurityId) -> Any:
        cached = self._stocks.get(security)
        if cached is not None:
            return cached
        getter = getattr(self._hk, "get_stock", None)
        if not callable(getter):
            raise HikyuuRuntimeError("Hikyuu lacks getStock; cannot map SecurityId")
        code, exchange = security.code.split(".")
        try:
            stock = getter(f"{exchange.lower()}{code}")
        except Exception as exc:
            raise HikyuuRuntimeError(f"cannot resolve {security.code} in Hikyuu: {exc}") from exc
        if stock is None or not bool(stock) or not bool(getattr(stock, "valid", False)):
            # TradeManager rejects a bare Stock even though its Python truth
            # value is true. Register a tiny, deterministic identity KData
            # source through Hikyuu's official temporary-CSV driver. Actual
            # execution bars still come exclusively from MarketDataPort.
            # Main-board SH/SZ equity codes occupy disjoint numeric prefixes, so
            # the six-digit code is a stable unique key in Hikyuu's TMP market.
            registry_code = code
            temporary = getter(f"tmp{registry_code}")
            if temporary is not None and bool(temporary) and bool(getattr(temporary, "valid", False)):
                stock = temporary
            else:
                self._registry_dir.mkdir(parents=True, exist_ok=True)
                day_file = self._registry_dir / f"{registry_code}_day.csv"
                minute_file = self._registry_dir / f"{registry_code}_min.csv"
                day_content = (
                    "Date,Open,High,Low,Close,Amount,Volume\n"
                    "1990-01-02,1,1,1,1,0,0\n2099-12-30,1,1,1,1,0,0\n"
                )
                minute_content = (
                    "Datetime,Open,High,Low,Close,Amount,Volume\n"
                    "1990-01-02 10:00:00,1,1,1,1,0,0\n"
                    "2099-12-30 10:00:00,1,1,1,1,0,0\n"
                )
                day_file.write_text(day_content, encoding="utf-8")
                minute_file.write_text(minute_content, encoding="utf-8")
                stock = self._hk.sm.add_temp_csv_stock(
                    registry_code, str(day_file), str(minute_file),
                    0.01, 0.01, 2, self.board_lot, 1_000_000,
                )
            if stock is None or not bool(stock):
                raise HikyuuRuntimeError(f"cannot register security {security.code} with Hikyuu")
        self._stocks[security] = stock
        return stock

    @staticmethod
    def _number(value: Any, *names: str, default: float = 0.0) -> float:
        for name in names:
            candidate = getattr(value, name, None)
            if callable(candidate):
                candidate = candidate()
            if candidate is not None:
                try:
                    return float(candidate)
                except (TypeError, ValueError):
                    pass
        return default

    def _cash(self) -> float:
        return float(self._tm.cash(self._datetime(self._last_timestamp)))

    def _held(self, security: SecurityId) -> tuple[int, float]:
        position = self._tm.get_position(self._datetime(self._last_timestamp), self._stock(security))
        shares = int(self._number(position, "number", "total_number"))
        total_number = self._number(position, "total_number", default=float(shares))
        buy_money = self._number(position, "buy_money")
        average = buy_money / total_number if total_number > 0 else 0.0
        return shares, average

    def begin_day(self, value: date) -> None:
        if self._tax is not None:
            self._tax.begin_day(value)
        self._last_timestamp = datetime.combine(value, datetime.min.time())
        self._requested_notional = {}
        self._bar_filled_shares = {}
        self._acquired_today = {}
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
        return self._cash()

    def _ledger_holding(self, security: SecurityId) -> int:
        shares, _average = self._held(security)
        return shares

    def _ledger_is_not_held(self, security: SecurityId, shares: int) -> bool:
        return shares <= 0

    def _ledger_credit_cash(self, amount: float) -> None:
        if amount and not self._tm.checkin(self._datetime(self._last_timestamp), amount):
            raise HikyuuRuntimeError("TradeManager.checkin rejected cash dividend")

    def _ledger_credit_shares(
        self,
        security: SecurityId,
        shares: int,
        grant_tax: Callable[[], None],
    ) -> None:
        if not self._tm.checkin_stock(
            self._datetime(self._last_timestamp), self._stock(security), 1e-8, shares
        ):
            raise HikyuuRuntimeError("TradeManager.checkin_stock rejected stock distribution")
        grant_tax()

    def _ledger_round_shares(self, value: float) -> int:
        return int(value)

    def _ledger_receivable_mark(self, security: SecurityId) -> float:
        _shares, average = self._held(security)
        return self._marks.get(security, average)

    def _ledger_broker_reference(self) -> str:
        return "hikyuu:TradeManager"

    def _ledger_dividend_taxable(self, security: SecurityId) -> bool:
        # Hikyuu stays a pure-stock account: every accepted instrument is taxable.
        return True

    def _ledger_include_pending_shares(self, security: SecurityId) -> bool:
        # Stock events keep the historical entitlement (holdings only).
        return False

    def _ledger_adjust_ex_price(
        self,
        security: SecurityId,
        cash_per_share: float,
        share_ratio: float,
    ) -> None:
        # Same ex-reference adjustment as the reference account.  Only the
        # local mark changes; TradeManager stays the cash/holding authority.
        reference = self._marks.get(security)
        if reference is None or reference <= 0:
            return
        adjusted = reference - cash_per_share
        if share_ratio > 0:
            adjusted /= 1.0 + share_ratio
        self._marks[security] = max(adjusted, 0.0)

    def _ledger_prepare_application(self, event: CorporateActionEvent, effective: date) -> None:
        self._last_timestamp = datetime.combine(
            event.entitlement_session or effective, datetime.min.time()
        )

    def _ledger_verify_share_credit(
        self,
        security: SecurityId,
        held_before: int,
        free_shares: int,
        held_after: int,
    ) -> None:
        expected_held = held_before + free_shares
        if free_shares and held_after != expected_held:
            raise HikyuuRuntimeError(
                f"TradeManager corporate action holdings mismatch for {security.code}: "
                f"expected {expected_held}, got {held_after}"
            )

    def _ledger_verify_conservation(self, security: SecurityId, delta: float) -> None:
        if abs(delta) > 0.01:
            raise HikyuuRuntimeError(
                f"corporate action did not conserve account state for {security.code}: "
                f"delta={delta:.6f}"
            )

    def _ledger_collect_tax(self, tax: PersonalTaxLedger) -> None:
        available = max(self._cash(), 0.0)
        amount = min(available, tax.payable)
        if amount and not self._tm.checkout(self._datetime(self._last_timestamp), amount):
            raise HikyuuRuntimeError("TradeManager.checkout rejected dividend tax")
        tax.collect(available)
        if amount:
            # Keep the unrounded payment; the checker replays checkout's rounding.
            self._tax_payments.append(amount)
            self._record_cash("tax", len(self._tax_payments) - 1, -amount)

    def _ledger_before_tax_close(self, value: date) -> None:
        self._last_timestamp = datetime.combine(value, datetime.min.time()).replace(hour=15)

    def _ledger_unsupported_error(self, message: str) -> Exception:
        return HikyuuRuntimeError(message)

    def submit(self, order: OrderIntent) -> None:
        self._orders.append(order)
        self._pending.append(order)

    def _reject(self, order: OrderIntent, reason: RejectReason, detail: str = "") -> None:
        self._rejections.append(RejectedOrder(order, reason, detail))

    def _trade(self, order: OrderIntent, timestamp: datetime, price: float) -> Any:
        method = self._tm.buy if order.side is Side.BUY else self._tm.sell
        try:
            self._active_cost = self._cost_for(timestamp.date())
            self._tm.cost_func = self._active_cost
            result = method(self._datetime(timestamp), self._stock(order.security), price, order.target_shares)
        except Exception as exc:
            raise HikyuuRuntimeError(f"TradeManager.{order.side.value} failed for {order.order_id}: {exc}") from exc
        if result is None:
            raise HikyuuRuntimeError(
                f"TradeManager.{order.side.value} rejected {order.order_id}; refusing local-account fallback"
            )
        return result

    @staticmethod
    def _trade_costs(trade: Any) -> tuple[float, float, float]:
        """Extract TradeManager's recorded commission and stamp tax exactly."""
        cost = getattr(trade, "cost", None)
        if cost is None:
            raise HikyuuRuntimeError("TradeManager trade record has no cost; cannot emit authoritative FillEvent")
        try:
            commission = float(cost.commission)
            stamp_tax = float(cost.stamptax)
            transfer_fee = float(cost.transferfee)
        except (AttributeError, TypeError, ValueError) as exc:
            raise HikyuuRuntimeError("TradeManager CostRecord lacks commission/stamptax") from exc
        return commission, stamp_tax, transfer_fee

    def process(
        self,
        timestamp: datetime,
        bars: Mapping[SecurityId, Bar],
        states: Mapping[SecurityId, DailyMarketState],
    ) -> Sequence[FillEvent]:
        emitted: list[FillEvent] = []
        pending, self._pending = self._pending, []
        self._last_timestamp = timestamp
        for order in pending:
            bar, state = bars.get(order.security), states.get(order.security)
            if bar is None or state is None:
                self._reject(order, RejectReason.NO_BAR)
                continue
            if state.paused:
                self._reject(order, RejectReason.PAUSED)
                continue
            if state.is_st and order.side is Side.BUY:
                self._reject(order, RejectReason.ST)
                continue
            if order.target_shares <= 0:
                self._reject(order, RejectReason.INVALID_LOT)
                continue
            if bar.open <= 0:
                self._reject(order, RejectReason.INVALID_PRICE)
                continue
            if order.side is Side.BUY and state.up_limit is not None and bar.open >= state.up_limit:
                self._reject(order, RejectReason.LIMIT_UP)
                continue
            if order.side is Side.SELL and state.down_limit is not None and bar.open <= state.down_limit:
                self._reject(order, RejectReason.LIMIT_DOWN)
                continue
            held, _ = self._held(order.security)
            closeable = held - self._acquired_today.get(order.security, 0)
            full_exit = order.side is Side.SELL and order.target_shares == held
            if order.target_shares % self.board_lot and not full_exit:
                self._reject(order, RejectReason.INVALID_LOT)
                continue
            if order.side is Side.SELL and order.target_shares > closeable:
                self._reject(order, RejectReason.T_PLUS_ONE)
                continue
            price = bar.open * (1 + self.slippage_rate if order.side is Side.BUY else 1 - self.slippage_rate)
            key = (order.security, timestamp)
            partial = self._params.partial_fill
            invalid = check_fill(order, timestamp, bar, state, price,
                                 self._bar_filled_shares.get(key, 0), self._params.max_bar_participation,
                                 check_capacity=not partial)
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
                    board_lot=self.board_lot,
                )
                if fillable <= 0:
                    self._reject(order, RejectReason.ADV_CAPACITY, "partial fill: no remaining capacity")
                    continue
                order = replace(order, target_shares=fillable)
            requested = order.target_shares * bar.open
            if order.max_notional is not None and requested > order.max_notional + 1e-9:
                self._reject(order, RejectReason.ADV_CAPACITY, "order max_notional")
                continue
            previous = self._requested_notional.get(order.security, 0.0)
            if state.adv20 is not None and previous + requested > state.adv20 * self.max_adv_participation + 1e-9:
                self._reject(order, RejectReason.ADV_CAPACITY)
                continue
            self._requested_notional[order.security] = previous + requested
            gross = order.target_shares * price
            commission = max(self.min_commission, gross * self.commission_rate)
            transfer_fee = gross * self._params.transfer_fee_rate
            if order.side is Side.BUY and self._cash() + 1e-9 < gross + commission + transfer_fee:
                self._reject(order, RejectReason.CASH)
                continue
            trade = self._trade(order, timestamp, price)
            held_after, _ = self._held(order.security)
            expected_held = (
                held + order.target_shares
                if order.side is Side.BUY
                else held - order.target_shares
            )
            if held_after != expected_held:
                raise HikyuuRuntimeError(
                    f"TradeManager returned without applying {order.order_id}: "
                    f"expected holdings {expected_held}, got {held_after}"
                )
            commission, stamp_tax, transfer_fee = self._trade_costs(trade)
            self._bar_filled_shares[key] = self._bar_filled_shares.get(key, 0) + order.target_shares
            if order.side is Side.BUY:
                self._acquired_today[order.security] = self._acquired_today.get(order.security, 0) + order.target_shares
            self._marks[order.security] = price
            fill = FillEvent(
                order.order_id, timestamp, order.security, order.side,
                order.target_shares, price, commission, stamp_tax,
                abs(price - bar.open),
                transfer_fee,
            )
            self._fills.append(fill)
            costs = fill.commission + fill.stamp_tax + fill.transfer_fee
            gross = price * fill.shares
            self._record_cash(
                "fill",
                len(self._fills) - 1,
                -(gross + costs) if order.side is Side.BUY else gross - costs,
            )
            if self._tax is not None:
                self._tax.trade(order.security, order.target_shares if order.side is Side.BUY else -order.target_shares)
            emitted.append(fill)
        return tuple(emitted)

    def portfolio(self, timestamp: datetime) -> PortfolioState:
        self._last_timestamp = timestamp
        positions: dict[SecurityId, Position] = {}
        for security in self._stocks:
            shares, average = self._held(security)
            if shares:
                acquired = self._acquired_today.get(security, 0)
                positions[security] = Position(security, shares, max(0, shares - acquired), average,
                                               self._marks.get(security, average), acquired)
        return PortfolioState(
            timestamp,
            self._cash(),
            positions,
            self._corporate_actions.receivables(),
            tax_liability=self._tax.liability(timestamp.date()) if self._tax is not None else 0.0,
            tax_paid=self._tax.paid if self._tax is not None else 0.0,
        )

    def transfer_cash(self, timestamp: datetime, amount: float) -> None:
        """Move cash between the stock account and an external sleeve (+ in, - out)."""
        if not amount:
            return
        moment = self._datetime(timestamp)
        ok = self._tm.checkin(moment, amount) if amount > 0 else self._tm.checkout(moment, -amount)
        if not ok:
            raise HikyuuRuntimeError(f"TradeManager rejected cash transfer {amount:.2f} at {timestamp}")
        self._last_timestamp = timestamp

    def mark_to_market(self, prices: Mapping[SecurityId, float]) -> None:
        self._marks.update({security: float(price) for security, price in prices.items()})

    def close_day(self, value: date) -> None:
        self._corporate_actions.close_day(value)

    def orders(self) -> Sequence[OrderIntent]: return tuple(self._orders)
    def fills(self) -> Sequence[FillEvent]: return tuple(self._fills)
    def rejections(self) -> Sequence[RejectedOrder]: return tuple(self._rejections)
    def cash_journal(self) -> Sequence[CashJournalEntry]: return tuple(self._cash_journal)
    def tax_payments(self) -> Sequence[float]: return tuple(self._tax_payments)
    def corporate_action_applications(self) -> Sequence[CorporateActionApplication]:
        return self._corporate_actions.applications()


Broker = HikyuuBroker
