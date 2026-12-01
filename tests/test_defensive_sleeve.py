"""Defensive ETF inside the account: target sizing, net change and risk control."""

from __future__ import annotations

from datetime import date, datetime, time
from pathlib import Path
from typing import Any, cast

import pytest

from adapters.reference.broker import ReferenceBroker
from contracts.instruments import InstrumentRegistry
from contracts.models import (
    Bar,
    DailyMarketState,
    DataSnapshotManifest,
    FactorSnapshot,
    PortfolioState,
    Position,
    SecurityId,
    StrategyParams,
    TargetPlan,
    TargetPosition,
)
from contracts.ports import MarketDataPort
from orchestration.config import BacktestConfig
from orchestration.runner import BacktestRunner
from portfolio.daily_risk import DailyRiskControl
from portfolio.sleeve import DefensiveSleeve
from strategy_core.execution import ExecutionStateMachine

STOCK = SecurityId("000001.SZ")
ETF = SecurityId("511010.SH")
DAYS = (date(2024, 4, 1), date(2024, 4, 2))
INSTRUMENTS = InstrumentRegistry({"511010.SH": "BOND_ETF"})


class _DefensiveMarket:
    def __init__(self) -> None:
        self.security = STOCK
        self.days = DAYS
        self.instruments = INSTRUMENTS
        self.etf_open = {DAYS[0]: 1.0, DAYS[1]: 1.0}
        self.etf_close = {DAYS[0]: 1.0, DAYS[1]: 1.0}
        self.etf_missing_days: set[date] = set()
        self.stock_paused = False
        self.stock_volume = 1_000_000.0
        self.etf_events: tuple[Any, ...] = ()

    def trading_days(self, start: date, end: date) -> tuple[date, ...]:
        return tuple(day for day in self.days if start <= day <= end)

    def previous_trading_day(self, value: date) -> date:
        if value <= DAYS[0]:
            return date(2024, 3, 29)
        return DAYS[0]

    def factor_snapshot(self, asof: date) -> tuple[FactorSnapshot, ...]:
        values = {
            "has_asof_market_row": True, "listed_days": 500, "pe_ttm": 10,
            "q_revenue_yoy_vendor": 10, "q_net_profit_consolidated_yoy": 10,
            "q_roe": 2, "liquid_days_20d": 20, "avg_amount_20d_yuan": 1_000_000,
            "dividend_source": "actual_event", "dividend_event_count_3y": 2,
            "dividend_years_3y": 2, "annualized_dividend_yield": 0.1,
        }
        return (FactorSnapshot(self.security, DAYS[0], asof, values),)

    def _stock_bar(self, security: SecurityId, day: date, moment: time) -> Bar:
        return Bar(security, datetime.combine(day, moment), 10, 10, 10, 10,
                   self.stock_volume, self.stock_volume * 10)

    def _etf_bar(self, day: date, cutoff: time) -> Bar | None:
        if day in self.etf_missing_days:
            return None
        price = self.etf_open.get(day, 1.0) if cutoff < time(15) else self.etf_close.get(day, 1.0)
        return Bar(ETF, datetime.combine(day, cutoff), price, price, price, price,
                   1_000_000_000, 1_000_000_000 * price)

    def execution_bars_at(self, securities: tuple[SecurityId, ...], day: date,
                          cutoff: time) -> tuple[Bar, ...]:
        output: list[Bar] = []
        for security in securities:
            if security == ETF:
                bar = self._etf_bar(day, cutoff)
                if bar is not None:
                    output.append(bar)
            else:
                output.append(self._stock_bar(security, day, cutoff))
        return tuple(output)

    def closing_bars(self, securities: tuple[SecurityId, ...], day: date) -> tuple[Bar, ...]:
        output: list[Bar] = []
        for security in securities:
            if security == ETF:
                bar = self._etf_bar(day, time(15))
                if bar is not None:
                    output.append(bar)
            else:
                output.append(self._stock_bar(security, day, time(15)))
        return tuple(output)

    def bars(self, securities: tuple[SecurityId, ...], start: datetime,
             end: datetime, frequency: str) -> tuple[Bar, ...]:
        output: list[Bar] = []
        for day in self.days:
            if not start.date() <= day <= end.date():
                continue
            for security in securities:
                if security == ETF:
                    bar = self._etf_bar(day, end.time())
                    if bar is not None:
                        output.append(bar)
                else:
                    output.append(self._stock_bar(security, day, time(10)))
        return tuple(output)

    def daily_market_state(self, securities: tuple[SecurityId, ...],
                           value: date) -> dict[SecurityId, DailyMarketState]:
        return {
            security: DailyMarketState(
                security, value,
                paused=(self.stock_paused if security != ETF else False),
                is_st=False, up_limit=None, down_limit=None, adv20=1_000_000_000_000,
            )
            for security in securities
        }

    def corporate_actions(self, value: date) -> tuple[Any, ...]:
        return ()

    def etf_corporate_actions(self, day: date, securities: tuple[SecurityId, ...]) -> tuple[Any, ...]:
        return tuple(event for event in self.etf_events if event.entitlement_session == day
                     and event.security in securities)

    def benchmark_prices(self, start: date, end: date) -> tuple[Any, ...]:
        return ()

    def snapshot_manifest(self) -> DataSnapshotManifest:
        return DataSnapshotManifest("snapshot", datetime(2024, 1, 1), (), DAYS[-1])


def _params(**kw: Any) -> StrategyParams:
    values: dict[str, Any] = dict(
        target_count=1, minimum_valid_targets=1, min_listing_days=1,
        min_avg_money_20d=1, min_trade_value=1, max_single_weight=0.5,
        daily_risk_control=False, risk_mode="none", cash_buffer_ratio=0.03,
        commission_rate=0.0, min_commission=0.0, slippage_rate=0.0,
        etf_slippage_rate=0.0, transfer_fee_rate=0.0,
    )
    values.update(kw)
    return StrategyParams(**values)


def _run(market: _DefensiveMarket, params: StrategyParams, cash: float = 10_000.0,
         tmp_path: Path | None = None, positions: dict[SecurityId, Position] | None = None) -> Any:
    opening_value = cash + sum(position.market_value for position in (positions or {}).values())
    config = BacktestConfig(
        start=DAYS[0], end=DAYS[1], initial_cash=opening_value, params=params,
        artifact_dir=tmp_path,
    )
    broker = ReferenceBroker(cash, params, instruments=INSTRUMENTS)
    if positions:
        broker._positions.update(positions)  # type: ignore[attr-defined]
    return BacktestRunner(cast(MarketDataPort, market), broker, config).run()


def test_defensive_target_is_last_and_uses_planned_stock_notional(tmp_path: Path) -> None:
    params = _params(defensive_etf=ETF.code, defensive_cash_reserve=0.01)
    result = _run(_DefensiveMarket(), params, tmp_path=tmp_path)

    plan = result.plans[0]
    assert [target.security for target in plan.targets] == [STOCK, ETF]
    assert [target.rank for target in plan.targets] == [1, 2]
    # (10_000 - 500*10*(1+0) - 1% * 10_000) / 1.00 = 4_900 shares.
    assert plan.targets[1].executable_shares == 4_900
    assert plan.targets[1].executable_shares % 100 == 0
    assert plan.targets[1].score == 0.0
    assert plan.diagnostics["defensive_target_shares"] == 4_900
    assert plan.diagnostics["defensive_reference_price"] == 1.0
    # ETF is bought inside the account; the 1% cash reserve remains.
    assert result.equity[0]["cash"] == pytest.approx(100.0)
    assert result.equity[0]["etf_value"] == pytest.approx(4_900.0)


def test_lot_floor_uses_the_etf_lot_size(tmp_path: Path) -> None:
    market = _DefensiveMarket()
    market.etf_open[DAYS[0]] = 1.03
    result = _run(market, _params(defensive_etf=ETF.code, defensive_cash_reserve=0.01),
                  tmp_path=tmp_path)
    target = result.plans[0].targets[1]
    assert target.executable_shares == 4_700  # 4_900 / 1.03 -> 4_757.28 -> 4,700
    assert target.executable_shares % 100 == 0


def test_overweight_etf_sells_only_the_excess_before_stock_buys(tmp_path: Path) -> None:
    market = _DefensiveMarket()
    params = _params(defensive_etf=ETF.code, defensive_cash_reserve=0.01)
    result = _run(market, params, cash=4_000.0, tmp_path=tmp_path,
                  positions={ETF: Position(ETF, 6_000, 6_000, 1.0, 1.0)})

    etf_fills = [fill for fill in result.fills if fill.security == ETF]
    assert [(fill.side.value, fill.shares) for fill in etf_fills] == [("sell", 1_100)]
    assert sum(1 for fill in result.fills if fill.security == STOCK) == 1
    assert result.equity[0]["cash"] == pytest.approx(100.0)
    assert result.equity[0]["etf_value"] == pytest.approx(4_900.0)


def test_underweight_etf_is_bought_after_all_stock_buys(tmp_path: Path) -> None:
    result = _run(_DefensiveMarket(), _params(defensive_etf=ETF.code), tmp_path=tmp_path)
    orders = [order for order in result.order_intents if order.side.value == "buy"]
    assert [order.security for order in orders] == [STOCK, ETF]
    assert [fill.security for fill in result.fills] == [STOCK, ETF]


def test_unfilled_stock_order_keeps_its_cash_and_does_not_flow_into_etf(tmp_path: Path) -> None:
    market = _DefensiveMarket()
    market.stock_paused = True
    result = _run(market, _params(defensive_etf=ETF.code, defensive_cash_reserve=0.01),
                  tmp_path=tmp_path)

    assert not any(fill.security == STOCK for fill in result.fills)
    # The purchase is unfinished throughout this two-session window, so the
    # ETF waits for the last execution session and does not buy at all here.
    etf_shares = sum(fill.shares for fill in result.fills if fill.security == ETF)
    assert etf_shares == 0
    assert result.equity[0]["cash"] == pytest.approx(10_000.0)


def test_keep_existing_plan_does_not_add_or_liquidate_the_etf() -> None:
    market = _DefensiveMarket()
    params = _params(defensive_etf=ETF.code)
    sleeve = DefensiveSleeve(market, params, lambda *args, **kwargs: None)
    plan = TargetPlan(DAYS[0], date(2024, 3, 29), (), 0, True, {"reason": "insufficient"})
    portfolio = PortfolioState(
        datetime(2024, 4, 1, 9, 30), 9_000.0,
        {ETF: Position(ETF, 1_000, 1_000, 1.0, 1.0)},
    )
    attached = sleeve.attach_target(
        plan, portfolio, schedule=object(), signal_day=date(2024, 3, 29),
        execution_day=DAYS[0], frequency="15m", bars_at=lambda *args: {},
    )
    assert attached.targets == ()
    assert attached.diagnostics["defensive_target_shares"] == 1_000
    assert ExecutionStateMachine(params).generate(
        attached, portfolio, datetime(2024, 4, 1, 9, 35), 0
    ) == ()


def test_missing_etf_price_keeps_the_existing_position_and_records_diagnostics(
    tmp_path: Path,
) -> None:
    market = _DefensiveMarket()
    market.etf_missing_days.add(DAYS[0])
    result = _run(market, _params(defensive_etf=ETF.code), cash=9_000.0, tmp_path=tmp_path,
                  positions={ETF: Position(ETF, 1_000, 1_000, 1.0, 1.0)})

    assert not any(fill.security == ETF for fill in result.fills)
    plan = result.plans[0]
    assert all(target.security != ETF for target in plan.targets)
    assert plan.diagnostics["defensive_target_shares"] == 1_000
    assert plan.diagnostics["defensive_reference_price"] is None
    kinds = [item["kind"] for item in result.metadata["runtime_diagnostics"]]
    assert "defensive_etf_no_price" in kinds
    assert "etf_missing_daily_row" in kinds
    # One missing row keeps the prior close, it does not zero the mark.
    assert result.equity[0]["etf_value"] == pytest.approx(1_000.0)


def test_below_minimum_trade_value_does_not_trade_the_etf(tmp_path: Path) -> None:
    result = _run(
        _DefensiveMarket(),
        _params(defensive_etf=ETF.code, defensive_cash_reserve=0.01, min_trade_value=1_500,
                max_single_weight=0.1),
        cash=1_200.0, tmp_path=tmp_path,
        positions={ETF: Position(ETF, 8_800, 8_800, 1.0, 1.0)},
    )
    # Target is 8,900 (+100 shares, 100 CNY) -> below the 1,500 minimum.
    assert result.plans[0].targets[1].executable_shares == 8_900
    assert not any(fill.security == ETF for fill in result.fills)


def test_daily_risk_keeps_the_defensive_holding_and_excludes_it_from_gross(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market = _DefensiveMarket()
    params = _params(defensive_etf=ETF.code, daily_risk_control=True)
    broker = ReferenceBroker(2_000, params, instruments=INSTRUMENTS)
    broker._positions[STOCK] = Position(STOCK, 1_000, 1_000, 10.0, 10.0)  # type: ignore[attr-defined]
    broker._positions[ETF] = Position(ETF, 1_000, 1_000, 1.0, 1.0)  # type: ignore[attr-defined]
    diagnostics: list[dict[str, Any]] = []
    monkeypatch.setattr("portfolio.daily_risk.exposure_for", lambda *args, **kwargs: 0.3)
    control = DailyRiskControl(market, broker, params, 2_000,
                               lambda kind, day, **kw: diagnostics.append({"kind": kind, **kw}))
    plan = control.plan(DAYS[0], None, ())
    assert plan is not None and plan.diagnostics["sell_only"] is True
    targets = {target.security: target.executable_shares for target in plan.targets}
    assert targets[ETF] == 1_000  # not scaled, not dropped
    assert 0 < targets[STOCK] < 1_000
    budget = next(item for item in diagnostics if item["kind"] == "daily_risk_budget")
    assert budget["gross"] == pytest.approx(10_000.0)  # ETF is not a risk position


def test_pending_plan_risk_cap_pins_the_defensive_holding(monkeypatch: pytest.MonkeyPatch) -> None:
    market = _DefensiveMarket()
    params = _params(defensive_etf=ETF.code, daily_risk_control=True)
    broker = ReferenceBroker(20_000, params, instruments=INSTRUMENTS)
    broker._positions[ETF] = Position(ETF, 1_000, 1_000, 1.0, 1.0)  # type: ignore[attr-defined]
    active = TargetPlan(
        DAYS[0], date(2024, 3, 29),
        (
            TargetPosition(STOCK, 1, 1_000, 1_000, 10.0, 0.0),
            TargetPosition(ETF, 2, 1_000, 1_000, 1.0, 0.0),
        ),
        1, False,
        {"defensive_target_security": ETF.code, "defensive_target_shares": 1_000,
         "defensive_reference_price": 1.0},
    )
    monkeypatch.setattr("portfolio.daily_risk.exposure_for", lambda *args, **kwargs: 0.3)
    control = DailyRiskControl(market, broker, params, 2_000, lambda *args, **kwargs: None)
    plan = control.plan(DAYS[0], active, ())
    assert plan is not None
    assert plan.diagnostics["reason"] == "pending_plan_risk_cap"
    targets = {target.security: target.executable_shares for target in plan.targets}
    assert targets[ETF] == 1_000
    assert 0 < targets[STOCK] < 1_000


def test_daily_risk_appends_the_etf_after_the_largest_retained_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Filtering a middle stock target must not make the ETF reuse its rank."""
    from strategy_core.domain import validate_target_plan

    market = _DefensiveMarket()
    params = _params(defensive_etf=ETF.code, daily_risk_control=True)
    broker = ReferenceBroker(0, params, instruments=INSTRUMENTS)
    broker._positions[STOCK] = Position(STOCK, 100, 100, 10.0, 10.0)  # type: ignore[attr-defined]
    second = SecurityId("000002.SZ")
    broker._positions[second] = Position(second, 1_000, 1_000, 10.0, 10.0)  # type: ignore[attr-defined]
    broker._positions[ETF] = Position(ETF, 100, 100, 1.0, 1.0)  # type: ignore[attr-defined]
    active = TargetPlan(
        DAYS[0], date(2024, 3, 29),
        (
            TargetPosition(STOCK, 1, 100, 100, 10.0, 0.0),
            TargetPosition(second, 2, 1_000, 1_000, 10.0, 0.0),
            TargetPosition(ETF, 3, 100, 100, 1.0, 0.0),
        ),
        2, False,
        {"defensive_target_security": ETF.code, "defensive_target_shares": 100,
         "defensive_reference_price": 1.0},
    )
    monkeypatch.setattr("portfolio.daily_risk.exposure_for", lambda *args, **kwargs: 0.15)
    control = DailyRiskControl(market, broker, params, 11_100, lambda *args, **kwargs: None)
    plan = control.plan(DAYS[0], active, ())

    assert plan is not None
    assert [(target.security.code, target.rank) for target in plan.targets] == [
        ("000002.SZ", 2), (ETF.code, 3),
    ]
    validate_target_plan(plan)


def test_daily_risk_keeps_a_markless_etf_instead_of_liquidating_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market = _DefensiveMarket()
    params = _params(defensive_etf=ETF.code, daily_risk_control=True)
    broker = ReferenceBroker(1_000, params, instruments=INSTRUMENTS)
    broker._positions[STOCK] = Position(STOCK, 1_000, 1_000, 10.0, 10.0)  # type: ignore[attr-defined]
    broker._positions[ETF] = Position(ETF, 100, 100, 0.0, 0.0)  # type: ignore[attr-defined]
    monkeypatch.setattr("portfolio.daily_risk.exposure_for", lambda *args, **kwargs: 0.3)
    control = DailyRiskControl(market, broker, params, 11_000, lambda *args, **kwargs: None)
    plan = control.plan(DAYS[0], None, ())

    assert plan is not None
    assert plan.diagnostics["defensive_hold_security"] == ETF.code
    assert all(target.security != ETF for target in plan.targets)
    orders = ExecutionStateMachine(params).generate(
        plan, broker.portfolio(datetime(2024, 4, 1, 9, 30)), datetime(2024, 4, 1, 9, 35), 0
    )
    assert all(order.security != ETF for order in orders if order.side.value == "sell")


def test_pending_plan_risk_cap_appends_the_etf_after_the_largest_retained_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pending-buy cap must not give the ETF a filtered stock's rank."""
    from strategy_core.domain import validate_target_plan

    market = _DefensiveMarket()
    params = _params(defensive_etf=ETF.code, daily_risk_control=True)
    broker = ReferenceBroker(10_000, params, instruments=INSTRUMENTS)
    first = SecurityId("000001.SZ")
    tiny = SecurityId("000002.SZ")
    third = SecurityId("000003.SZ")
    for security, shares in ((first, 500), (tiny, 50), (third, 500)):
        broker._positions[security] = Position(security, shares, shares, 10.0, 10.0)  # type: ignore[attr-defined]
    broker._positions[ETF] = Position(ETF, 100, 100, 1.0, 1.0)  # type: ignore[attr-defined]
    active = TargetPlan(
        DAYS[0], date(2024, 3, 29),
        (
            TargetPosition(first, 1, 1_000, 1_000, 10.0, 0.0),
            TargetPosition(tiny, 2, 50, 50, 10.0, 0.0),
            TargetPosition(third, 3, 1_000, 1_000, 10.0, 0.0),
            TargetPosition(ETF, 4, 100, 100, 1.0, 0.0),
        ),
        3, False,
        {"defensive_target_security": ETF.code, "defensive_target_shares": 100,
         "defensive_reference_price": 1.0},
    )
    monkeypatch.setattr("portfolio.daily_risk.exposure_for", lambda *args, **kwargs: 0.75)
    control = DailyRiskControl(market, broker, params, 20_600, lambda *args, **kwargs: None)
    plan = control.plan(DAYS[0], active, ())

    assert plan is not None
    assert plan.diagnostics["reason"] == "pending_plan_risk_cap"
    # rank 2 is scaled to zero and filtered; the ETF must take max(1, 3) + 1 = 4.
    assert [(target.security.code, target.rank) for target in plan.targets] == [
        (first.code, 1), (third.code, 3), (ETF.code, 4),
    ]
    validate_target_plan(plan)
