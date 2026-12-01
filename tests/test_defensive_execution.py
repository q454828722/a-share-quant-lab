"""Daily ETF sizing inside the account: stock money is protected every session."""

from __future__ import annotations

from datetime import date, datetime, time
from typing import Any, cast

import pytest

from adapters.reference.broker import ReferenceBroker
from contracts.instruments import InstrumentRegistry
from contracts.models import (
    Bar,
    CorporateActionEvent,
    DailyMarketState,
    DataSnapshotManifest,
    EvidenceStatus,
    PortfolioState,
    Position,
    ReconciliationStatus,
    RejectReason,
    SecurityId,
    Side,
    StrategyParams,
    TargetPlan,
    TargetPosition,
)
from contracts.ports import MarketDataPort
from contracts.strategy import SelectedSecurity, Selection
from orchestration.config import BacktestConfig
from orchestration.runner import BacktestRunner
from portfolio.sleeve import DefensiveSleeve

STOCK = SecurityId("000001.SZ")
STOCK_B = SecurityId("000002.SZ")
ETF = SecurityId("511010.SH")
INSTRUMENTS = InstrumentRegistry({"511010.SH": "BOND_ETF"})
D0, D1, D2 = date(2024, 4, 1), date(2024, 4, 2), date(2024, 4, 3)
PRIOR = date(2024, 3, 29)


class _Market:
    def __init__(
        self,
        days: tuple[date, ...],
        prices: dict[SecurityId, dict[date, float]],
        *,
        closes: dict[SecurityId, dict[date, float]] | None = None,
        prior_prices: dict[SecurityId, float] | None = None,
        paused: set[tuple[SecurityId, date]] | None = None,
        etf_volumes: dict[date, float] | None = None,
        etf_events: tuple[CorporateActionEvent, ...] = (),
        down_limits: dict[tuple[SecurityId, date], float] | None = None,
        etf_gaps: dict[date, tuple[str, ...]] | None = None,
    ) -> None:
        self.days = days
        self.prices = prices
        self.closes = closes or {}
        self.prior_prices = prior_prices or {sec: next(iter(rows.values())) for sec, rows in prices.items()}
        self.paused = paused or set()
        self.etf_volumes = etf_volumes or {}
        self.etf_events = etf_events
        self.down_limits = down_limits or {}
        self.etf_gaps = etf_gaps or {}
        self.instruments = INSTRUMENTS

    def trading_days(self, start: date, end: date) -> tuple[date, ...]:
        return tuple(day for day in self.days if start <= day <= end)

    def previous_trading_day(self, value: date) -> date:
        earlier = [day for day in self.days if day < value]
        return earlier[-1] if earlier else PRIOR

    def prices_for(self, security: SecurityId) -> dict[date, float]:
        return self.prices[security]

    def _price(self, security: SecurityId, day: date) -> float | None:
        if day == PRIOR:
            return self.prior_prices.get(security)
        return self.prices.get(security, {}).get(day)

    def _close(self, security: SecurityId, day: date) -> float | None:
        return self.closes.get(security, {}).get(day, self._price(security, day))

    def _bar(self, security: SecurityId, day: date, stamp: datetime,
             price: float | None) -> Bar:
        volume = self.etf_volumes.get(day, 1_000_000.0) if security == ETF else 1_000_000.0
        assert price is not None
        return Bar(security, stamp, price, price, price, price, volume, volume * price)

    def bars(self, securities: tuple[SecurityId, ...], start: datetime,
             end: datetime, frequency: str) -> tuple[Bar, ...]:
        output: list[Bar] = []
        for day in (PRIOR, *self.days):
            if not start.date() <= day <= end.date():
                continue
            for security in securities:
                price = self._price(security, day)
                if price is None:
                    continue
                stamp = end if day == end.date() else datetime.combine(day, time(15))
                if start <= stamp <= end:
                    output.append(self._bar(security, day, stamp, price))
        return tuple(output)

    def execution_bars_at(self, securities: tuple[SecurityId, ...], day: date,
                          cutoff: time) -> tuple[Bar, ...]:
        output: list[Bar] = []
        for security in securities:
            price = self._price(security, day)
            if price is not None:
                output.append(self._bar(security, day, datetime.combine(day, cutoff), price))
        return tuple(output)

    def closing_bars(self, securities: tuple[SecurityId, ...], day: date) -> tuple[Bar, ...]:
        output: list[Bar] = []
        for security in securities:
            price = self._close(security, day)
            if price is not None:
                output.append(self._bar(security, day, datetime.combine(day, time(15)), price))
        return tuple(output)

    def daily_market_state(self, securities: tuple[SecurityId, ...],
                           value: date) -> dict[SecurityId, DailyMarketState]:
        return {
            security: DailyMarketState(
                security, value, (security, value) in self.paused, False, None,
                self.down_limits.get((security, value)), 1_000_000_000_000,
            )
            for security in securities
        }

    def corporate_actions(self, value: date) -> tuple[Any, ...]:
        return ()

    def etf_corporate_actions(self, day: date, securities: tuple[SecurityId, ...]) -> tuple[Any, ...]:
        return tuple(event for event in self.etf_events
                     if event.entitlement_session == day and event.security in securities)

    def etf_data_gaps(self, codes: tuple[SecurityId, ...] | None = None) -> tuple[Any, ...]:
        from types import SimpleNamespace

        return tuple(
            SimpleNamespace(security=ETF, trade_date=day, missing_fields=fields)
            for day, fields in self.etf_gaps.items()
            if codes is None or ETF in codes
        )

    def benchmark_prices(self, start: date, end: date) -> tuple[Any, ...]:
        return ()

    def snapshot_manifest(self) -> DataSnapshotManifest:
        return DataSnapshotManifest("snapshot", datetime(2024, 1, 1), (), self.days[-1])


class _AllStrategy:
    name = "fixed"

    def __init__(self, securities: tuple[SecurityId, ...]) -> None:
        self.securities = securities

    def select(self, context: Any) -> Selection:
        return Selection(
            tuple(SelectedSecurity(security) for security in self.securities),
            len(self.securities), dates=(context.execution_day, context.asof_date),
        )


class _FixedPlanner:
    def __init__(self, targets: tuple[TargetPosition, ...]) -> None:
        self.targets = targets

    def plan(self, selection: Any, prices: Any, portfolio: Any, *, signal_date: date,
             asof_date: date, risk_exposure: float | None = None) -> TargetPlan:
        return TargetPlan(signal_date, asof_date, self.targets, len(self.targets), False, {})


def _params(**values: Any) -> StrategyParams:
    defaults: dict[str, Any] = dict(
        target_count=1, minimum_valid_targets=1, min_listing_days=1,
        min_avg_money_20d=1, min_trade_value=1, max_single_weight=1.0,
        daily_risk_control=False, risk_mode="none", cash_buffer_ratio=0.0,
        commission_rate=0.0, min_commission=0.0, slippage_rate=0.0,
        etf_slippage_rate=0.0, transfer_fee_rate=0.0, defensive_cash_reserve=0.0,
    )
    defaults.update(values)
    return StrategyParams(**defaults)


def _run(
    market: _Market,
    params: StrategyParams,
    targets: tuple[TargetPosition, ...],
    *,
    cash: float = 10_000.0,
    positions: dict[SecurityId, Position] | None = None,
    runtime: dict[str, Any] | None = None,
) -> tuple[Any, ReferenceBroker, BacktestRunner]:
    initial_value = cash + sum(position.market_value for position in (positions or {}).values())
    config = BacktestConfig(
        start=market.days[0], end=market.days[-1], initial_cash=initial_value,
        params=params, runtime=runtime or {},
    )
    broker = ReferenceBroker(cash, params, instruments=INSTRUMENTS)
    if positions:
        broker._positions.update(positions)  # type: ignore[attr-defined]
    runner = BacktestRunner(
        cast(MarketDataPort, market), broker, config,
        strategy=_AllStrategy(tuple(market.prices)),
        target_planner=_FixedPlanner(targets),  # type: ignore[arg-type]
    )
    return runner.run(), broker, runner


def _stock(shares: int = 500, price: float = 10.0, rank: int = 1) -> TargetPosition:
    return TargetPosition(STOCK, rank, shares, shares, price, 0.0)


def _fills(result: Any, security: SecurityId, side: Side | None = None) -> list[Any]:
    return [fill for fill in result.fills
            if fill.security == security and (side is None or fill.side is side)]


def test_stock_resumes_after_etf_capacity_failure_and_price_rise() -> None:
    """Auditor's three-day example: the ETF must never eat the stock's 5,000 CNY."""
    days = (D0, D1, D2)
    market = _Market(
        days,
        {STOCK: {D0: 10.0, D1: 10.0, D2: 10.0}, ETF: {D0: 1.0, D1: 1.03, D2: 1.03}},
        paused={(STOCK, D0), (STOCK, D1)},
        etf_volumes={D0: 10_000.0, D1: 1_000_000_000.0, D2: 1_000_000_000.0},
    )
    params = _params(defensive_etf=ETF.code, defensive_cash_reserve=0.01)
    result, _broker, _runner = _run(market, params, (_stock(),), cash=10_000.0)

    stock_fills = _fills(result, STOCK)
    assert [(fill.timestamp.date(), fill.shares) for fill in stock_fills] == [(D2, 500)]
    assert all(fill.timestamp.date() != D0 for fill in _fills(result, ETF))
    assert sum(fill.shares for fill in _fills(result, ETF, Side.BUY)) == 4_700
    # The ETF may not buy while the stock purchase is still unfinished; the
    # full 10,000 therefore stays in cash until the stock fills on day 2.
    assert result.equity[1]["cash"] == pytest.approx(10_000.0)


def test_no_etf_buy_when_a_stock_buy_was_rejected_for_cash() -> None:
    """A CASH rejection is a hard no-buy signal for the same session's ETF."""
    market = _Market(
        (D0, D1, D2),
        {STOCK: {D0: 10.0, D1: 10.0, D2: 10.4}, ETF: {D0: 1.0, D1: 1.0, D2: 1.0}},
        paused={(STOCK, D0), (STOCK, D1)},
        etf_volumes={D0: 500.0, D1: 500.0, D2: 1_000_000_000.0},
    )
    params = _params(defensive_etf=ETF.code)
    result, _broker, _runner = _run(market, params, (_stock(),), cash=5_100.0)

    stock_rejections = [
        rejection for rejection in result.rejections
        if rejection.order.security == STOCK and rejection.reason is RejectReason.CASH
    ]
    assert stock_rejections
    assert _fills(result, STOCK) == []
    assert _fills(result, ETF, Side.BUY) == []


def test_etf_is_oversold_to_fund_a_stock_buy_then_bought_back() -> None:
    """Failed stock sell -> ETF below plan target; later sale -> ETF restored."""
    market = _Market(
        (D0, D1),
        {STOCK: {D0: 10.0, D1: 10.0}, STOCK_B: {D0: 10.0, D1: 10.0},
         ETF: {D0: 1.0, D1: 1.0}},
        down_limits={(STOCK, D0): 10.0},
    )
    params = _params(defensive_etf=ETF.code, defensive_cash_reserve=0.01)
    targets = (
        TargetPosition(STOCK, 1, 0, 0, 10.0, 0.0),
        TargetPosition(STOCK_B, 2, 500, 500, 10.0, 0.0),
    )
    result, _broker, _runner = _run(
        market, params, targets, cash=1.0,
        positions={STOCK: Position(STOCK, 1_000, 1_000, 10.0, 10.0),
                   ETF: Position(ETF, 5_000, 5_000, 1.0, 1.0)},
    )

    etf_fills = _fills(result, ETF)
    assert [(fill.side.value, fill.shares, fill.timestamp.date()) for fill in etf_fills] == [
        ("sell", 5_000, D0), ("buy", 9_800, D1),
    ]
    assert [(fill.timestamp.date(), fill.shares) for fill in _fills(result, STOCK)] == [(D1, 1_000)]
    assert [(fill.timestamp.date(), fill.shares) for fill in _fills(result, STOCK_B)] == [(D0, 500)]
    assert result.plans[0].diagnostics["defensive_target_shares"] == 9_800


def test_nonzero_slippage_target_and_daily_cap_are_numeric() -> None:
    market = _Market(
        (D0,),
        {STOCK: {D0: 10.0}, ETF: {D0: 1.0}},
    )
    params = _params(
        defensive_etf=ETF.code, defensive_cash_reserve=0.01,
        slippage_rate=0.001, etf_slippage_rate=0.0005,
    )
    result, _broker, runner = _run(market, params, (_stock(),), cash=10_000.0)

    plan = result.plans[0]
    etf_target = next(target for target in plan.targets if target.security == ETF)
    # (10,000 - 500*10*1.001 - 100) / (1 * 1.0005) = 4,892.55 -> 4,800 shares.
    assert etf_target.executable_shares == 4_800
    sleeve = DefensiveSleeve(market, params, lambda *args, **kwargs: None,
                             buy_cost=runner.execution.buy_cost)
    opening = PortfolioState(datetime.combine(D0, time(9, 30)), 10_000.0, {})
    assert sleeve.cap_shares(plan, opening, 1.0) == 4_800
    stock_fill = _fills(result, STOCK)[0]
    etf_fill = _fills(result, ETF)[0]
    assert stock_fill.price == pytest.approx(10.01)
    assert etf_fill.price == pytest.approx(1.0005)
    assert etf_fill.shares == 4_800


def test_next_close_schedule_runs_the_etf_sleeve() -> None:
    market = _Market(
        (D0,),
        {STOCK: {D0: 10.0}, ETF: {D0: 1.02}},
        prior_prices={STOCK: 10.0, ETF: 1.0},
    )
    params = _params(defensive_etf=ETF.code, defensive_cash_reserve=0.01)
    result, _broker, _runner = _run(
        market, params, (_stock(),), cash=10_000.0,
        runtime={"execution_price_model": "next_close"},
    )

    plan = result.plans[0]
    etf_target = next(target for target in plan.targets if target.security == ETF)
    # Plan reference is the prior close (1.00); the session cap uses today's open (1.02).
    assert plan.diagnostics["defensive_reference_price"] == 1.0
    assert etf_target.executable_shares == 4_900
    etf_fill = _fills(result, ETF)[0]
    assert (etf_fill.timestamp.date(), etf_fill.timestamp.time()) == (D0, time(10, 15))
    assert etf_fill.shares == 4_800
    assert etf_fill.price == pytest.approx(1.02)
    assert _fills(result, STOCK)[0].timestamp.time() == time(10, 15)


def test_runner_level_etf_dividend_keeps_nav_continuous() -> None:
    days = (D0, D1, D2)
    event = CorporateActionEvent(
        ETF, D1, cash_per_share=0.05, record_date=D0, available_date=D1,
        payment_date=D2, market_effective_date=D1, accounting_date=D1,
        evidence_status=EvidenceStatus.PRIMARY_VERIFIED,
        reconciliation_status=ReconciliationStatus.EXACT,
    )
    market = _Market(
        days,
        {ETF: {D0: 1.0, D1: 0.95, D2: 0.95}},
        etf_events=(event,),
    )
    params = _params(defensive_etf=ETF.code, defensive_cash_reserve=0.01)
    result, _broker, _runner = _run(
        market, params, (TargetPosition(STOCK, 1, 0, 0, 10.0, 0.0),), cash=10_000.0,
    )

    day0, day1, day2 = result.equity
    assert day0["etf_value"] == pytest.approx(9_900.0)
    assert day1["etf_value"] == pytest.approx(9_405.0)
    assert day1["receivable_value"] == pytest.approx(495.0)
    assert day1["equity"] == pytest.approx(10_000.0)
    assert day1["cash"] == pytest.approx(100.0)
    assert day2["receivable_value"] == pytest.approx(0.0)
    assert day2["cash"] == pytest.approx(595.0)
    assert day2["equity"] == pytest.approx(10_000.0)


def test_runner_records_one_etf_incomplete_daily_row_diagnostic() -> None:
    market = _Market(
        (D0,),
        {STOCK: {D0: 10.0}, ETF: {D0: 1.0}},
        etf_gaps={D0: ("pre_close", "vol", "amount")},
    )
    params = _params(defensive_etf=ETF.code, defensive_cash_reserve=0.0)
    result, _broker, _runner = _run(market, params, (_stock(),), cash=10_000.0)

    gaps = [
        item for item in result.metadata["runtime_diagnostics"]
        if item["kind"] == "etf_incomplete_daily_row"
    ]
    assert gaps == [
        {"kind": "etf_incomplete_daily_row", "date": D0.isoformat(), "security": ETF.code}
    ]


def test_etf_sell_timestamp_is_not_earlier_than_the_stock_fill_it_uses() -> None:
    """Auditor's counterexample: only the 10:00 stock price changes.

    ``NextCloseSchedule`` freezes the plan reference at the prior close, so the
    09:35 information set is identical in both runs.  The ETF order must be
    timestamped at the stock-sell fill instant (10:00), never at the earlier
    decision time, and its id must not collide with a stock order id.
    """
    def run(stock_sell_price: float) -> tuple[Any, Any]:
        market = _Market(
            (D0,),
            {STOCK: {D0: stock_sell_price}, STOCK_B: {D0: 10.0}, ETF: {D0: 1.0}},
            prior_prices={STOCK: 10.0, STOCK_B: 10.0, ETF: 1.0},
        )
        params = _params(defensive_etf=ETF.code)
        targets = (
            TargetPosition(STOCK, 1, 0, 0, 10.0, 0.0),
            TargetPosition(STOCK_B, 2, 1_500, 1_500, 10.0, 0.0),
        )
        result, broker, _runner = _run(
            market, params, targets, cash=0.0,
            positions={STOCK: Position(STOCK, 1_000, 1_000, 10.0, 10.0),
                       ETF: Position(ETF, 20_000, 20_000, 1.0, 1.0)},
            runtime={"execution_price_model": "next_close"},
        )
        return result, broker

    result_10, broker_10 = run(10.0)
    result_95, _broker_95 = run(9.5)

    sells_10 = [fill for fill in _fills(result_10, ETF) if fill.side is Side.SELL]
    sells_95 = [fill for fill in _fills(result_95, ETF) if fill.side is Side.SELL]
    assert len(sells_10) == len(sells_95) == 1
    # The size really depends on the 10:00 stock fill, but the timestamp is
    # the fill instant itself, so the order is causally well defined.
    assert sells_10[0].shares != sells_95[0].shares

    stock_sell = _fills(result_10, STOCK, Side.SELL)[0]
    assert stock_sell.timestamp.time() == time(10, 0)
    etf_order = next(order for order in broker_10.orders() if order.security == ETF)
    assert etf_order.timestamp.time() == time(10, 0)
    assert etf_order.timestamp >= stock_sell.timestamp
    stock_ids = {order.order_id for order in broker_10.orders() if order.security != ETF}
    assert etf_order.order_id not in stock_ids


def test_etf_funding_uses_the_visible_bar_when_the_stock_gaps_up() -> None:
    """Auditor's 11 CNY variant: the 10 CNY plan reference under-reserves."""
    market = _Market(
        (D0, D1, D2),
        {STOCK: {D0: 10.0, D1: 10.0, D2: 11.0}, ETF: {D0: 1.0, D1: 1.0, D2: 1.03}},
        paused={(STOCK, D0), (STOCK, D1)},
    )
    params = _params(defensive_etf=ETF.code, defensive_cash_reserve=0.01)
    result, _broker, _runner = _run(
        market, params, (_stock(),), cash=5_159.0,
        positions={ETF: Position(ETF, 4_700, 4_700, 1.0, 1.0)},
    )

    assert [(fill.timestamp.date(), fill.shares) for fill in _fills(result, STOCK)] == [(D2, 500)]
    assert not [
        rejection for rejection in result.rejections
        if rejection.order.security == STOCK and rejection.reason is RejectReason.CASH
    ]
    etf_sells = _fills(result, ETF, Side.SELL)
    assert [(fill.timestamp.date(), fill.shares) for fill in etf_sells] == [(D2, 400)]
    assert _fills(result, ETF, Side.BUY) == []
    assert result.equity[-1]["etf_value"] == pytest.approx(4_300 * 1.03)


def test_etf_buy_quantity_fits_its_own_minimum_commission() -> None:
    """Auditor's 20,011 CNY / 200-share example: 200 costs 20,015, 100 costs 10,010."""
    days = (D0, D1, D2, date(2024, 4, 5), date(2024, 4, 8))
    market = _Market(days, {STOCK: {day: 10.0 for day in days}, ETF: {day: 100.0 for day in days}})
    params = _params(
        defensive_etf=ETF.code, defensive_cash_reserve=0.0,
        etf_slippage_rate=0.0005, commission_rate=0.0002, min_commission=5.0,
    )
    targets = (TargetPosition(STOCK, 1, 0, 0, 10.0, 0.0),)
    result, broker, _runner = _run(market, params, targets, cash=20_011.0)

    etf_buys = _fills(result, ETF, Side.BUY)
    assert [(fill.timestamp.date(), fill.shares, fill.price) for fill in etf_buys] == [
        (D0, 100, pytest.approx(100.05))
    ]
    assert not [
        rejection for rejection in result.rejections
        if rejection.order.security == ETF and rejection.reason is RejectReason.CASH
    ]
    assert result.equity[-1]["cash"] == pytest.approx(20_011.0 - 10_010.0)
    assert result.plans[0].diagnostics["defensive_target_shares"] == 200


def test_liquidation_extension_etf_sell_uses_the_retry_fill_instant() -> None:
    """A retry-phase overweight sale is timestamped at 14:45, not at 09:35."""
    days = (D0, D1, D2, date(2024, 4, 5), date(2024, 4, 8), date(2024, 4, 9))
    market = _Market(
        days,
        {STOCK: {day: 10.0 for day in days}, ETF: {day: 1.0 for day in days}},
        paused={(ETF, day) for day in days[:5]},
    )
    params = _params(defensive_etf=ETF.code, execution_window_days=5)
    targets = (TargetPosition(STOCK, 1, 1_000, 1_000, 10.0, 0.0),)
    result, broker, _runner = _run(
        market, params, targets, cash=0.0,
        positions={ETF: Position(ETF, 20_000, 20_000, 1.0, 1.0)},
    )

    etf_sells = _fills(result, ETF, Side.SELL)
    assert len(etf_sells) == 1
    assert etf_sells[0].timestamp == datetime(2024, 4, 9, 14, 45)
    order = next(order for order in broker.orders()
                 if order.order_id == etf_sells[0].order_id)
    assert order.timestamp == datetime(2024, 4, 9, 14, 45)


def test_same_day_etf_buy_after_sell_is_blocked() -> None:
    """With ``allow=True`` this day would sell 10,100 then buy 100 shares."""
    market = _Market((D0,), {STOCK: {D0: 9.0}, ETF: {D0: 1.0}})
    params = _params(defensive_etf=ETF.code, defensive_cash_reserve=0.0,
                     commission_rate=0.0002, min_commission=5.0)
    targets = (TargetPosition(STOCK, 1, 1_000, 1_000, 10.0, 0.0),)
    result, _broker, _runner = _run(
        market, params, targets, cash=0.0,
        positions={ETF: Position(ETF, 20_000, 20_000, 1.0, 1.0)},
    )

    assert [(fill.side.value, fill.shares) for fill in _fills(result, ETF)] == [("sell", 10_100)]
    assert not _fills(result, ETF, Side.BUY)


def test_runner_survives_a_share_receivable_without_a_spot_position() -> None:
    """Delayed ETF share credit with the spot position fully sold must not crash."""
    event = CorporateActionEvent(
        ETF, D0, bonus_ratio=0.5, available_date=D0, market_effective_date=D0,
        accounting_date=D0, listing_date=date(2024, 4, 10),
        evidence_status=EvidenceStatus.PRIMARY_VERIFIED,
        reconciliation_status=ReconciliationStatus.EXACT,
    )
    market = _Market(
        (D0, D1, D2),
        {STOCK: {D0: 10.0, D1: 10.0, D2: 10.0}, ETF: {D0: 1.0, D1: 1.0, D2: 1.0}},
        paused={(STOCK, day) for day in (D0, D1, D2)},
        etf_events=(event,),
    )
    params = _params(defensive_etf=ETF.code)
    targets = (TargetPosition(STOCK, 1, 100, 100, 10.0, 0.0),)
    result, broker, _runner = _run(
        market, params, targets, cash=0.0,
        positions={ETF: Position(ETF, 1_000, 1_000, 1.0, 1.0)},
    )

    assert _fills(result, ETF, Side.SELL) and _fills(result, ETF, Side.SELL)[0].shares == 1_000
    assert all(not position.shares for position in broker.portfolio(datetime(2024, 4, 3, 15)).positions.values())
    assert result.equity[-1]["receivable_value"] == pytest.approx(500.0)


def test_cash_gap_sell_requires_the_unfinished_stock_purchase() -> None:
    """A reserve-only shortfall never sells; a genuine stock gap does."""
    market = _Market((D0,), {STOCK: {D0: 10.0}, ETF: {D0: 1.0}})
    params = _params(defensive_etf=ETF.code, defensive_cash_reserve=0.01)
    sleeve = DefensiveSleeve(market, params, lambda *args, **kwargs: None)
    bars = {STOCK: Bar(STOCK, datetime.combine(D0, time(10)), 10.0, 10.0, 10.0, 10.0, 1e6, 1e7),
            ETF: Bar(ETF, datetime.combine(D0, time(10)), 1.0, 1.0, 1.0, 1.0, 1e6, 1e6)}
    quiet_plan = TargetPlan(
        D0, PRIOR, (), 0, False,
        {"defensive_target_security": ETF.code, "defensive_target_shares": 10_000,
         "defensive_reference_price": 1.0},
    )
    gap_plan = TargetPlan(
        D0, PRIOR,
        (TargetPosition(STOCK, 1, 500, 500, 10.0, 0.0),),
        1, False,
        {"defensive_target_security": ETF.code, "defensive_target_shares": 10_000,
         "defensive_reference_price": 1.0},
    )
    portfolio = PortfolioState(datetime.combine(D0, time(9, 35)), 90.0,
                               {ETF: Position(ETF, 10_000, 10_000, 1.0, 1.0)})
    # Cash 90 < 1% reserve (~101) but no unfinished stock purchase: no sale.
    assert sleeve.sell_orders(quiet_plan, portfolio, D0, 0, bars,
                              datetime.combine(D0, time(10))) == ()
    # The same cash is short of the 5,000 stock purchase: sell the gap only.
    orders = sleeve.sell_orders(gap_plan, portfolio, D0, 0, bars,
                                datetime.combine(D0, time(10)))
    assert [order.target_shares for order in orders] == [5_000]
    # A liquidation-extension day cannot fund a stock buy that no longer exists.
    assert sleeve.sell_orders(gap_plan, portfolio, D0, 5, bars,
                              datetime.combine(D0, time(14, 45))) == ()
