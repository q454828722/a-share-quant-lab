from datetime import date, datetime, time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from adapters.reference.broker import ReferenceBroker
from contracts.models import (
    Bar,
    DailyMarketState,
    DataSnapshotManifest,
    ExecutionPhase,
    FactorSnapshot,
    OrderIntent,
    SecurityId,
    Side,
    StrategyParams,
)
from contracts.ports import MarketDataPort
from orchestration.config import BacktestConfig
from orchestration.runner import BacktestRunner


class _Market:
    def __init__(self) -> None:
        self.security = SecurityId("000001.SZ")
        self.days = (date(2024, 4, 1), date(2024, 4, 2))

    def trading_days(self, start: date, end: date) -> tuple[date, ...]: return self.days
    def previous_trading_day(self, value: date) -> date: return date(2024, 3, 29)
    def factor_snapshot(self, asof: datetime) -> tuple[FactorSnapshot, ...]:
        values = {"has_asof_market_row": True, "listed_days": 500, "pe_ttm": 10,
                  "q_revenue_yoy_vendor": 10, "q_net_profit_consolidated_yoy": 10,
                  "q_roe": 2, "liquid_days_20d": 20, "avg_amount_20d_yuan": 1_000_000,
                  "dividend_source": "actual_event", "dividend_event_count_3y": 2,
                  "dividend_years_3y": 2, "annualized_dividend_yield": 0.1}
        return (FactorSnapshot(self.security, date(2024, 4, 1), asof, values),)
    def bars(self, securities: tuple[SecurityId, ...], start: datetime, end: datetime, frequency: str) -> list[Bar]:
        output: list[Bar] = []
        for security in securities:
            for day in self.days:
                for moment, open_price, close in ((time(10), 10.0, 10.0), (time(14, 45), 11.0, 11.0), (time(15), 12.0, 12.0)):
                    stamp = datetime.combine(day, moment)
                    if start <= stamp <= end:
                        output.append(Bar(security, stamp, open_price, open_price + 2, open_price - 1, close, 1_000, 1_000_000))
        return output
    def daily_market_state(self, securities: tuple[SecurityId, ...], value: date) -> dict[SecurityId, DailyMarketState]:
        return {s: DailyMarketState(s, value, False, False, None, None, 1_000_000) for s in securities}
    def corporate_actions(self, value: date) -> tuple[Any, ...]: return ()
    def benchmark_prices(self, start: date, end: date) -> tuple[Any, ...]: return ()
    def snapshot_manifest(self) -> DataSnapshotManifest: return DataSnapshotManifest("snapshot", datetime(2024, 1, 1), (), self.days[-1])


def test_runner_is_deterministic_and_uses_1000_bar_for_morning_execution(tmp_path: Path) -> None:
    params = StrategyParams(target_count=1, minimum_valid_targets=1, min_listing_days=1,
                            min_avg_money_20d=1, min_trade_value=1, max_single_weight=1)
    config = BacktestConfig(start=date(2024, 4, 1), end=date(2024, 4, 2), initial_cash=2_000,
                            params=params, artifact_dir=tmp_path)
    market = _Market()
    runner = BacktestRunner(cast(MarketDataPort, market), ReferenceBroker(config.initial_cash, params), config)
    result = runner.run()
    assert result.run_id == runner.run_id
    assert result.fills[0].timestamp == datetime(2024, 4, 1, 10, 0)
    assert result.equity[-1]["equity"] > config.initial_cash
    assert result.corporate_action_applications == ()
    assert result.order_intents
    assert all(order.plan_id == result.plans[0].plan_id for order in result.order_intents)
    assert list(tmp_path.glob(f"{result.run_id}.success.json"))


def test_runner_sizes_plan_from_configured_rebalance_bar(tmp_path: Path) -> None:
    params = StrategyParams(target_count=1, minimum_valid_targets=1, min_listing_days=1,
                            min_avg_money_20d=1, min_trade_value=1, max_single_weight=1,
                            rebalance_time="14:45")
    config = BacktestConfig(start=date(2024, 4, 1), end=date(2024, 4, 2), initial_cash=2_000,
                            params=params, artifact_dir=tmp_path)
    market = _Market()
    runner = BacktestRunner(cast(MarketDataPort, market), ReferenceBroker(config.initial_cash, params), config)

    result = runner.run()

    assert result.plans[0].targets[0].reference_price == 11.0
    assert result.fills[0].timestamp == datetime(2024, 4, 1, 14, 45)


def test_bars_at_falls_back_per_security_and_omits_true_no_bar() -> None:
    one, two, missing = SecurityId("000001.SZ"), SecurityId("000002.SZ"), SecurityId("000003.SZ")
    day = date(2024, 4, 1)
    target = datetime.combine(day, time(10))
    source = SimpleNamespace(
        bars=lambda securities, start, end, frequency: [
            Bar(one, target, 10, 10, 10, 10, 1, 1),
            Bar(two, datetime.combine(day, time(9, 45)), 11, 11, 11, 11, 1, 1),
            Bar(missing, datetime.combine(date(2024, 3, 29), time(15)), 12, 12, 12, 12, 1, 1),
        ]
    )
    params = StrategyParams(target_count=1, minimum_valid_targets=1)
    config = BacktestConfig(start=day, end=day, params=params)
    runner = BacktestRunner(cast(MarketDataPort, source), ReferenceBroker(0, params), config)

    bars = runner._bars_at((one, two, missing), day, time(10))

    assert bars[one].timestamp == target
    assert bars[two].timestamp == datetime.combine(day, time(9, 45))
    assert missing not in bars


def test_close_marks_become_zero_after_stale_limit_and_recover() -> None:
    security = SecurityId("000001.SZ")
    first = date(2024, 4, 1)
    recovery = date(2024, 4, 4)
    params = StrategyParams(execution_window_days=1, liquidation_extension_days=1, stale_mark_after_days=2)
    broker = ReferenceBroker(10_000, params)
    broker.begin_day(first)
    timestamp = datetime.combine(first, time(10))
    broker.submit(
        OrderIntent("buy", timestamp, security, Side.BUY, 100, ExecutionPhase.BUY)
    )
    bar = Bar(security, timestamp, 10, 10, 10, 10, 1_000, 10_000)
    state = DailyMarketState(security, first, False, False, None, None, 1_000_000)
    broker.process(timestamp, {security: bar}, {security: state})
    source = SimpleNamespace(
        closing_bars=lambda securities, day: (
            [Bar(security, datetime.combine(day, time(15)), 12, 12, 12, 12, 1, 1)]
            if day == recovery
            else []
        ),
        delisting_dates=lambda securities: {},
    )
    config = BacktestConfig(start=first, end=recovery, params=params)
    runner = BacktestRunner(cast(MarketDataPort, source), broker, config)

    broker.begin_day(date(2024, 4, 2))
    assert runner._mark_close(date(2024, 4, 2)).positions[security].last_price > 0
    broker.begin_day(date(2024, 4, 3))
    assert runner._mark_close(date(2024, 4, 3)).positions[security].last_price == 0
    broker.begin_day(recovery)
    assert runner._mark_close(recovery).positions[security].last_price == 12
    kinds = [item["kind"] for item in runner._runtime_diagnostics]
    assert kinds == ["stale_no_bar_zero_mark", "valuation_recovered"]


def test_metadata_records_the_booking_session_of_every_corporate_action() -> None:
    """One date per application record; a delayed credit is dated on its settlement session."""
    from contracts.models import CorporateActionEvent, EvidenceStatus, ReconciliationStatus

    class _DelayedMarket(_Market):
        def __init__(self) -> None:
            super().__init__()
            self.days = (date(2024, 4, 1), date(2024, 4, 2), date(2024, 4, 3))

        def corporate_actions(self, value: date) -> tuple[Any, ...]:
            if value != date(2024, 4, 2):
                return ()
            return (CorporateActionEvent(
                self.security, date(2024, 4, 2), cash_per_share=0.1, bonus_ratio=0.5, action_id="delayed",
                payment_date=date(2024, 4, 3), listing_date=date(2024, 4, 3),
                market_effective_date=date(2024, 4, 2), available_date=date(2024, 3, 29),
                evidence_status=EvidenceStatus.PRIMARY_VERIFIED, reconciliation_status=ReconciliationStatus.EXACT,
            ),)

    params = StrategyParams(target_count=1, minimum_valid_targets=1, min_listing_days=1,
                            min_avg_money_20d=1, min_trade_value=1, max_single_weight=1)
    # No artifact_dir: the success marker cannot serialise a record's frozenset ``kinds`` (existing limit).
    config = BacktestConfig(start=date(2024, 4, 1), end=date(2024, 4, 3), initial_cash=2_000, params=params)
    result = BacktestRunner(cast(MarketDataPort, _DelayedMarket()),
                            ReferenceBroker(config.initial_cash, params), config).run()
    records = result.corporate_action_applications
    booked = result.metadata["corporate_action_booking_dates"]
    assert len(booked) == len(records) == 2
    assert [record.disposition for record in records] == ["pending_settlement", "applied"]
    assert records[1].free_shares > 0 and records[1].ex_date == date(2024, 4, 2)
    # The entitlement is booked on the ex-date; the credit settles inside begin_day of the next session.
    assert booked == ("2024-04-02", "2024-04-03")
