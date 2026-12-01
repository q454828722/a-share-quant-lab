"""ETF point-in-time bar views, PIT state, dividend inference and settlement."""

from __future__ import annotations

import os
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from pathlib import Path

import duckdb
import pytest

from adapters.duckdb.runtime import DuckDBMarketData, DuckDBMarketDataSources
from adapters.reference.broker import ReferenceBroker
from contracts.instruments import (
    BOND_ETF_RULES,
    DEFAULT_INSTRUMENT_RULES,
    InstrumentRegistry,
)
from contracts.models import (
    AssetClass,
    Bar,
    CorporateActionEvent,
    CorporateActionKind,
    DailyMarketState,
    EvidenceStatus,
    ExecutionPhase,
    OrderIntent,
    Position,
    ReconciliationStatus,
    SecurityId,
    Side,
)

DATA_ROOT = Path(os.environ.get("ASHARE_DATA_ROOT", "data"))  # real-data smoke tests skip when absent
ETF_DAILY = DATA_ROOT / "ETF数据" / "etf_daily.parquet"
TRADE_CALENDAR = DATA_ROOT / "补充数据/trade_calendar.parquet"
BOND = SecurityId("511010.SH")
TEN_YEAR = SecurityId("511260.SH")
NASDAQ = SecurityId("513100.SH")


def _write_etf_daily(path: Path, rows: list[tuple[object, ...]]) -> None:
    writer = duckdb.connect()
    writer.execute(
        """CREATE TABLE etf_daily (
            ts_code VARCHAR, trade_date DATE, open DOUBLE, high DOUBLE, low DOUBLE,
            close DOUBLE, pre_close DOUBLE, vol DOUBLE, amount DOUBLE, adj_factor DOUBLE
        )"""
    )
    writer.executemany("INSERT INTO etf_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    writer.execute("COPY etf_daily TO ? (FORMAT PARQUET)", [str(path)])
    writer.close()


def _write_etf_daily_missing_pre_close(path: Path) -> None:
    """A structurally invalid ETF file: it exists but has no ``pre_close``."""
    writer = duckdb.connect()
    writer.execute(
        """CREATE TABLE etf_daily (
            ts_code VARCHAR, trade_date DATE, open DOUBLE, high DOUBLE, low DOUBLE,
            close DOUBLE, vol DOUBLE, amount DOUBLE, adj_factor DOUBLE
        )"""
    )
    writer.execute(
        "INSERT INTO etf_daily VALUES ('511010.SH', DATE '2024-01-02', 1, 1, 1, 1, 1, 1, 1)"
    )
    writer.execute("COPY etf_daily TO ? (FORMAT PARQUET)", [str(path)])
    writer.close()


def _write_stock_minute(path: Path, rows: list[tuple[object, ...]]) -> None:
    writer = duckdb.connect()
    writer.execute(
        """CREATE TABLE minute (
            datetime TIMESTAMP, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
            volume DOUBLE, amount DOUBLE
        )"""
    )
    writer.executemany("INSERT INTO minute VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    writer.execute("COPY minute TO ? (FORMAT PARQUET)", [str(path)])
    writer.close()


def _adapter(
    tmp_path: Path,
    rows: list[tuple[object, ...]],
    assignments: dict[str, str] | None = None,
) -> DuckDBMarketData:
    path = tmp_path / "etf_daily.parquet"
    _write_etf_daily(path, rows)
    return DuckDBMarketData(
        duckdb.connect(),
        DuckDBMarketDataSources(data_root=tmp_path, etf_daily_path=path),
        build_views=False,
        instruments=InstrumentRegistry(assignments or {"511010.SH": "BOND_ETF"}),
    )


def _install_corporate_actions(adapter: DuckDBMarketData, days: list[date]) -> None:
    connection = adapter.connection
    connection.execute("CREATE TABLE trade_calendar (trade_date DATE)")
    if days:
        connection.executemany("INSERT INTO trade_calendar VALUES (?)", [(day,) for day in days])
    connection.execute(
        """CREATE TABLE corporate_actions (
            security_id VARCHAR, ex_date DATE, market_effective_date DATE,
            cash_per_share DOUBLE, bonus_ratio DOUBLE, transfer_ratio DOUBLE,
            available_date DATE, source VARCHAR, action_id VARCHAR, action_kind VARCHAR,
            announcement_date DATE, record_date DATE, payment_date DATE,
            rights_ratio DOUBLE, rights_price DOUBLE, subscription_start DATE,
            subscription_end DATE, listing_date DATE, split_ratio DOUBLE,
            successor_security VARCHAR, source_url VARCHAR, source_sha256 VARCHAR,
            evidence_status VARCHAR, reconciliation_status VARCHAR,
            taxable_stock_per_share DOUBLE
        )"""
    )


def _install_real_trade_calendar(
    adapter: DuckDBMarketData,
    start: date = date(2009, 1, 5),
    end: date = date(2026, 12, 31),
) -> None:
    relation = "read_parquet('" + str(TRADE_CALENDAR).replace("'", "''") + "')"
    adapter.connection.execute("DROP TABLE IF EXISTS trade_calendar")
    adapter.connection.execute(
        f"""CREATE TABLE trade_calendar AS
            SELECT DISTINCT CAST(trade_date AS DATE) AS trade_date
            FROM {relation}
            WHERE is_open AND CAST(trade_date AS DATE) BETWEEN ? AND ?
            ORDER BY 1""",
        [start, end],
    )


def _insert_stock_action(
    adapter: DuckDBMarketData,
    security: str,
    action_id: str,
    ex_date: date,
) -> None:
    adapter.connection.execute(
        """INSERT INTO corporate_actions (
            security_id, ex_date, market_effective_date, cash_per_share,
            available_date, source, action_id, action_kind, payment_date,
            evidence_status, reconciliation_status, taxable_stock_per_share
        ) VALUES (?, ?, ?, 0.1, ?, 'test', ?, 'cash_dividend', ?, 'primary_verified', 'exact', 0.1)""",
        [security, ex_date, ex_date, date(2024, 1, 2), action_id, ex_date],
    )


def _real_adapter() -> DuckDBMarketData:
    return DuckDBMarketData(
        duckdb.connect(), DuckDBMarketDataSources(), build_views=False
    )


def test_etf_bar_views_are_point_in_time(tmp_path: Path) -> None:
    rows = [
        ("511010.SH", date(2024, 1, 2), 99.5, 99.6, 99.4, 99.408, 99.841, 46249.2, 459291.069, 1.003),
        ("511010.SH", date(2024, 1, 3), 99.6, 100.0, 99.5, 99.9, 99.408, 100.0, 1000.0, 1.003),
    ]
    adapter = _adapter(tmp_path, rows)

    # Before the open there is no bar for the current session.
    assert not adapter.bars(
        [BOND], datetime(2024, 1, 2, 8, 0), datetime(2024, 1, 2, 8, 30), "15m"
    )
    assert not adapter.execution_bars_at([BOND], date(2024, 1, 2), time(8, 0))

    # First session, no previous row: open-only view, zero capacity estimate.
    early = adapter.execution_bars_at([BOND], date(2024, 1, 2), time(10, 0))[0]
    assert early.timestamp == datetime(2024, 1, 2, 10, 0)
    assert (early.open, early.high, early.low, early.close) == (99.5, 99.5, 99.5, 99.5)
    assert early.volume == 0.0
    assert early.amount == 0.0
    assert early.adj_factor == 1.0
    assert early.close != 99.408  # the daily close is not exposed intraday

    # The open=close transformation used by NextCloseSchedule cannot recover a
    # future close from the intraday view.
    transformed = replace(early, open=early.close)
    assert transformed.open == 99.5

    # Both the 10:00 and 14:45 requests are intraday views.
    late = adapter.execution_bars_at([BOND], date(2024, 1, 2), time(14, 45))[0]
    assert (late.open, late.close) == (99.5, 99.5)

    # At/after 15:00 the complete daily bar is visible.
    closing = adapter.closing_bars([BOND], date(2024, 1, 2))[0]
    assert closing.timestamp == datetime(2024, 1, 2, 23, 59, 59)
    assert closing.close == pytest.approx(99.408)
    assert closing.volume == pytest.approx(4_624_920.0)  # lots of 100 -> shares
    assert closing.amount == pytest.approx(459_291_069.0)  # thousand CNY -> CNY

    daily = adapter.bars(
        [BOND], datetime(2024, 1, 2, 9, 30), datetime(2024, 1, 2, 15, 0), "1d"
    )[0]
    assert daily.timestamp == datetime(2024, 1, 2, 15, 0)
    assert daily.close == pytest.approx(99.408)

    # On day 2 the intraday capacity estimate comes from the previous session.
    intraday = adapter.bars(
        [BOND], datetime(2024, 1, 3, 9, 30), datetime(2024, 1, 3, 10, 0), "15m"
    )[0]
    assert intraday.timestamp == datetime(2024, 1, 3, 10, 0)
    assert (intraday.open, intraday.high, intraday.low, intraday.close) == (
        99.6,
        99.6,
        99.6,
        99.6,
    )
    assert intraday.volume == pytest.approx(4_624_920.0)
    assert intraday.amount == pytest.approx(459_291_069.0)
    assert intraday.adj_factor == pytest.approx(1.003)
    assert replace(intraday, open=intraday.close).open == 99.6
    assert intraday.close != 99.9

    # A multi-day window: earlier sessions close, the end session is intraday.
    window = adapter.bars(
        [BOND], datetime(2024, 1, 2, 9, 30), datetime(2024, 1, 3, 10, 0), "15m"
    )
    assert [(bar.timestamp, bar.close) for bar in window] == [
        (datetime(2024, 1, 2, 15, 0), 99.408),
        (datetime(2024, 1, 3, 10, 0), 99.6),
    ]

    # An end before 09:30 on the only day yields no bar; the next day still works.
    assert not adapter.bars(
        [BOND], datetime(2024, 1, 3, 8, 0), datetime(2024, 1, 3, 8, 30), "15m"
    )
    assert adapter.bars(
        [BOND], datetime(2024, 1, 3, 15, 0), datetime(2024, 1, 3, 23, 59, 59), "1d"
    )[0].close == pytest.approx(99.9)

    assert not adapter.bars(
        [BOND], datetime(2024, 1, 4, 9, 30), datetime(2024, 1, 4, 10, 0), "15m"
    )


def test_etf_state_adv20_and_paused_do_not_read_current_volume(tmp_path: Path) -> None:
    rows = [
        (
            "511010.SH",
            date(2024, 1, day),
            100.0,
            101.0,
            99.0,
            100.0,
            99.841,
            100.0,
            float(day),
            1.0,
        )
        for day in range(1, 22)
    ]
    # A row with zero volume is still a session; it is not "no bar".
    rows.append(("511010.SH", date(2024, 1, 22), 100.0, 100.0, 100.0, 100.0, 100.0, 0.0, 22.0, 1.0))
    adapter = _adapter(tmp_path, rows)

    state = adapter.daily_market_state([BOND], date(2024, 1, 21))[BOND]

    assert not state.paused
    assert not state.is_st
    assert state.up_limit == pytest.approx(109.825)
    assert state.down_limit == pytest.approx(89.857)
    # Rows 1..20 only: avg(1..20) thousand CNY = 10.5 thousand CNY = 10,500 CNY.
    assert state.adv20 == pytest.approx(10_500.0)

    # The current session's zero volume no longer marks it paused.
    suspended_row = adapter.daily_market_state([BOND], date(2024, 1, 22))[BOND]
    assert not suspended_row.paused
    assert suspended_row.up_limit == pytest.approx(110.0)
    assert suspended_row.down_limit == pytest.approx(90.0)

    # No row at all is the pause signal.
    missing = adapter.daily_market_state([BOND], date(2024, 1, 23))[BOND]
    assert missing.paused
    assert missing.up_limit is None and missing.down_limit is None
    assert missing.adv20 is not None


def test_etf_price_limits_read_instrument_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [
        ("511010.SH", date(2024, 1, 2), 100.0, 100.0, 100.0, 100.0, 99.841, 100.0, 100.0, 1.0)
    ]
    adapter = _adapter(tmp_path, rows)
    custom = replace(BOND_ETF_RULES, price_limit_ratio=0.05)
    monkeypatch.setitem(DEFAULT_INSTRUMENT_RULES, AssetClass.BOND_ETF, custom)

    state = adapter.daily_market_state([BOND], date(2024, 1, 2))[BOND]

    # 99.841 * 1.05 = 104.83305 -> 104.833; * 0.95 = 94.84895 -> 94.849.
    assert state.up_limit == pytest.approx(104.833)
    assert state.down_limit == pytest.approx(94.849)


def test_etf_dividends_splits_and_ignored_factor_noise(tmp_path: Path) -> None:
    rows = [
        ("511010.SH", date(2024, 1, 2), 10.4, 10.6, 10.3, 10.5, 10.4, 100.0, 1000.0, 1.00),
        # Normal dividend: D1 = 10.5 - 10.0 = 0.5, D2 = 10.5 * (1 - 1/1.0505)
        # = 0.50476.  The 0.00476 gap is inside 0.002 * 10.5 = 0.021, so the
        # event must use D1 = 0.5, not D2.
        ("511010.SH", date(2024, 1, 3), 9.9, 10.2, 9.8, 10.0, 10.0, 120.0, 1200.0, 1.0505),
        # adj_factor falls but pre_close does not: D1 = 0 factor noise.  It is
        # neither a dividend event nor an anomaly, only an ignored change.
        ("511010.SH", date(2024, 1, 4), 10.0, 10.3, 9.9, 10.2, 10.0, 80.0, 800.0, 1.0405),
        # D1 = 0.2 but factor-implied cash is 0.0439; the gap is far above
        # 0.002 * 10.2, so this stays a yellow-line anomaly.
        ("511010.SH", date(2024, 1, 5), 10.1, 10.4, 10.0, 10.3, 10.0, 90.0, 900.0, 1.045),
        # 1-for-5 split: 10.3 / 2.06 = 5, factor jumps 1.045 -> 5.225.
        ("511010.SH", date(2024, 1, 8), 2.05, 2.10, 2.00, 2.08, 2.06, 500.0, 1000.0, 5.225),
    ]
    adapter = _adapter(tmp_path, rows)
    _install_corporate_actions(
        adapter,
        [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4), date(2024, 1, 5), date(2024, 1, 8)],
    )
    _insert_stock_action(adapter, "600000.SH", "stock-b", date(2024, 1, 3))
    _insert_stock_action(adapter, "000001.SZ", "stock-a", date(2024, 1, 3))

    events, anomalies = adapter.etf_dividend_events()
    assert len(events) == 2
    event, split = events
    assert event.security == BOND
    assert event.ex_date == date(2024, 1, 3)
    assert event.cash_per_share == pytest.approx(0.5)
    # pre_close/new factor are visible only at the ex-date open; no backfill.
    assert event.available_date == date(2024, 1, 3)
    assert event.record_date == date(2024, 1, 2)
    # 2024-01-04, 01-05, 01-08 are the next three calendar sessions.
    assert event.payment_date == date(2024, 1, 8)
    assert "estimated" in event.source
    assert event.kinds == frozenset({CorporateActionKind.CASH_DIVIDEND})
    assert event.evidence_status is EvidenceStatus.SECONDARY_CORROBORATED
    assert event.reconciliation_status is ReconciliationStatus.ROUNDING_BOUND

    assert split.security == BOND
    assert split.ex_date == date(2024, 1, 8)
    assert split.cash_per_share == 0.0
    assert split.transfer_ratio == pytest.approx(4.0)
    assert split.transfer_ratio + 1.0 == pytest.approx(5.0)
    assert split.kinds == frozenset({CorporateActionKind.CAPITALIZATION})
    assert split.listing_date == date(2024, 1, 8)
    assert split.available_date == date(2024, 1, 8)
    assert split.record_date == date(2024, 1, 5)

    assert [(item.ex_date, item.reason) for item in anomalies] == [
        (date(2024, 1, 5), "两种算法相差超过前收盘的 0.2%"),
    ]
    assert anomalies[0].price_gap_cash == pytest.approx(0.2)
    assert anomalies[0].factor_implied_cash == pytest.approx(10.2 * (1 - 1.0405 / 1.045))

    ignored = adapter.etf_ignored_factor_changes()
    assert [(item.ex_date, item.reason) for item in ignored] == [
        (date(2024, 1, 4), "D1 非正（除息参考价未下调），按因子噪声忽略"),
    ]
    assert ignored[0].price_gap_cash == pytest.approx(0.0)
    assert ignored[0].factor_implied_cash == pytest.approx(10.0 * (1 - 1.0505 / 1.0405))

    # The default return stays stock-only (SQL order: security_id, action_id).
    same_day = adapter.corporate_actions(date(2024, 1, 3))
    assert [item.security.code for item in same_day] == ["000001.SZ", "600000.SH"]
    assert not adapter.corporate_actions(date(2024, 1, 8))

    # ETF events are only reachable through the explicit ETF method, which
    # filters by both the day and the requested ETF securities.
    assert [
        item.security.code
        for item in adapter.etf_corporate_actions(
            date(2024, 1, 3), [BOND, SecurityId("600000.SH")]
        )
    ] == ["511010.SH"]
    assert not adapter.etf_corporate_actions(date(2024, 1, 3), [SecurityId("600000.SH")])
    assert [
        item.kinds
        for item in adapter.etf_corporate_actions(date(2024, 1, 8), [BOND])
    ] == [frozenset({CorporateActionKind.CAPITALIZATION})]
    assert len(adapter.etf_dividend_anomalies()) == 1


def test_capitalization_split_terms_are_supported_by_the_account() -> None:
    """A 1:5 split expressed as CAPITALIZATION + transfer_ratio=4.

    This exercises the account-facing terms against a stock holding.  The
    dedicated real-data test below does the same with the actual 513100.SH
    event; the ledger path is security-agnostic.
    """
    security = SecurityId("600000.SH")
    purchase_day = date(2024, 1, 2)
    ex_date = date(2024, 1, 3)
    broker = ReferenceBroker(10_000)
    broker.begin_day(purchase_day)
    timestamp = datetime(2024, 1, 2, 9, 30)
    bars = {security: Bar(security, timestamp, 10.0, 10.1, 9.9, 10.0, 1_000, 10_000)}
    states = {security: DailyMarketState(security, purchase_day, False, False, None, None, 1_000_000)}
    broker.submit(OrderIntent("buy", timestamp, security, Side.BUY, 100, ExecutionPhase.BUY))
    broker.process(timestamp, bars, states)
    before = broker.portfolio(datetime(2024, 1, 2, 10, 0))

    event = CorporateActionEvent(
        security,
        ex_date,
        cash_per_share=0.0,
        transfer_ratio=4.0,
        taxable_stock_per_share=0.0,
        available_date=ex_date,
        listing_date=ex_date,
        action_id="split-1-for-5",
        kinds=frozenset({CorporateActionKind.CAPITALIZATION}),
        evidence_status=EvidenceStatus.SECONDARY_CORROBORATED,
        reconciliation_status=ReconciliationStatus.EXACT,
        market_effective_date=ex_date,
        accounting_date=ex_date,
    )
    broker.begin_day(ex_date)
    application = broker.apply_corporate_action(event)
    after = broker.portfolio(datetime(2024, 1, 3, 10, 0))

    assert before.positions[security].shares == 100
    assert after.positions[security].shares == 500
    assert after.positions[security].closeable_shares == 500
    assert after.positions[security].average_cost == pytest.approx(
        before.positions[security].average_cost / 5
    )
    assert after.cash == pytest.approx(before.cash)
    assert application.cash_dividend == 0.0
    assert application.free_shares == 400
    assert after.corporate_action_receivables == ()


@pytest.mark.skipif(not ETF_DAILY.is_file(), reason="real ETF data is not available")
def test_real_511010_intraday_view_never_exposes_the_close() -> None:
    adapter = _real_adapter()

    # 2025-09-22 opened at 141.400 and closed at 141.497.
    for cutoff in (time(10, 0), time(14, 45)):
        bar = adapter.execution_bars_at([BOND], date(2025, 9, 22), cutoff)[0]
        assert (bar.open, bar.high, bar.low, bar.close) == (141.4, 141.4, 141.4, 141.4)
        assert bar.close != 141.497
        assert replace(bar, open=bar.close).open == 141.4
        # Previous session (2025-09-19) full-day volume/amount.
        assert bar.volume == pytest.approx(2_242_400.0)
        assert bar.amount == pytest.approx(317_255_213.0)
        assert bar.adj_factor == pytest.approx(1.012)

    assert not adapter.execution_bars_at([BOND], date(2025, 9, 22), time(8, 0))
    assert not adapter.bars(
        [BOND], datetime(2025, 9, 22, 8, 0), datetime(2025, 9, 22, 8, 30), "15m"
    )

    closing = adapter.closing_bars([BOND], date(2025, 9, 22))[0]
    assert closing.timestamp == datetime(2025, 9, 22, 23, 59, 59)
    assert closing.close == pytest.approx(141.497)
    assert closing.volume == pytest.approx(4_620_700.0)


@pytest.mark.skipif(not ETF_DAILY.is_file(), reason="real ETF data is not available")
def test_real_511010_daily_bar_and_state() -> None:
    adapter = _real_adapter()

    # 2013-03-25 is the first row, so the intraday view has no previous volume.
    intraday = adapter.execution_bars_at([BOND], date(2013, 3, 25), time(10, 0))[0]
    assert intraday.timestamp == datetime(2013, 3, 25, 10, 0)
    assert (intraday.open, intraday.close) == (99.5, 99.5)
    assert intraday.volume == 0.0
    assert intraday.amount == 0.0

    closing = adapter.bars(
        [BOND], datetime(2013, 3, 25, 9, 30), datetime(2013, 3, 25, 15, 0), "15m"
    )[0]
    assert closing.timestamp == datetime(2013, 3, 25, 15, 0)
    assert closing.open == pytest.approx(99.5)
    assert closing.close == pytest.approx(99.408)
    assert closing.volume == pytest.approx(4_624_920.0)
    assert closing.amount == pytest.approx(459_291_069.0)
    assert closing.adj_factor == pytest.approx(1.0)

    state = adapter.daily_market_state([BOND], date(2013, 3, 25))[BOND]
    assert not state.paused
    assert state.up_limit == pytest.approx(109.825)
    assert state.down_limit == pytest.approx(89.857)
    assert state.adv20 is None

    recent = adapter.daily_market_state([BOND], date(2026, 6, 18))[BOND]
    assert not recent.paused
    assert recent.adv20 is not None and recent.adv20 > 0


@pytest.mark.skipif(not ETF_DAILY.is_file(), reason="real ETF data is not available")
def test_real_corporate_actions_are_etf_only_through_the_explicit_method() -> None:
    adapter = _real_adapter()
    _install_corporate_actions(adapter, [])
    _install_real_trade_calendar(adapter)
    _insert_stock_action(adapter, "600000.SH", "stock-20250923", date(2025, 9, 23))

    etf_codes = set(InstrumentRegistry.load_default().assignments)
    stock_only = adapter.corporate_actions(date(2025, 9, 23))
    assert [item.security.code for item in stock_only] == ["600000.SH"]
    assert not {item.security.code for item in stock_only} & etf_codes

    events = adapter.etf_corporate_actions(date(2025, 9, 23), [BOND, TEN_YEAR])
    assert [(event.security.code, event.ex_date, event.cash_per_share) for event in events] == [
        ("511010.SH", date(2025, 9, 23), pytest.approx(1.45)),
        ("511260.SH", date(2025, 9, 23), pytest.approx(1.36)),
    ]
    for event in events:
        assert event.available_date == date(2025, 9, 23)
        assert event.record_date == date(2025, 9, 22)
        assert event.payment_date == date(2025, 9, 26)
    assert not adapter.etf_corporate_actions(date(2025, 9, 23), [SecurityId("600000.SH")])
    assert not adapter.etf_corporate_actions(date(2025, 9, 24), [BOND, TEN_YEAR])


@pytest.mark.skipif(not ETF_DAILY.is_file(), reason="real ETF data is not available")
def test_real_511010_dividend_cash_settles_on_estimated_payment_date() -> None:
    adapter = _real_adapter()
    _install_corporate_actions(adapter, [])
    _install_real_trade_calendar(adapter)

    events, _anomalies = adapter.etf_dividend_events()
    event = next(
        item
        for item in events
        if item.security == BOND and item.ex_date == date(2025, 9, 23)
    )
    assert event.available_date == date(2025, 9, 23)
    assert event.payment_date == date(2025, 9, 26)

    broker = ReferenceBroker(10_000)
    # The reference broker rejects ETF orders in this stage, so seed the
    # 1,000-share holding directly to exercise the settlement path.
    broker._positions[BOND] = Position(BOND, 1_000, 1_000, 140.0, 140.0)
    broker.begin_day(date(2025, 9, 23))
    application = broker.apply_corporate_action(event)

    on_ex_date = broker.portfolio(datetime(2025, 9, 23, 10, 0))
    assert on_ex_date.cash == pytest.approx(10_000.0)
    assert application.cash_dividend == 0.0
    assert len(on_ex_date.corporate_action_receivables) == 1
    receivable = on_ex_date.corporate_action_receivables[0]
    assert receivable.action_id == event.action_id
    assert receivable.cash_amount == pytest.approx(1_450.0)

    # The next two sessions do not pay yet.
    for day in (date(2025, 9, 24), date(2025, 9, 25)):
        broker.begin_day(day)
        assert broker.portfolio(datetime.combine(day, time(10, 0))).cash == pytest.approx(10_000.0)

    broker.begin_day(date(2025, 9, 26))
    settled = broker.portfolio(datetime(2025, 9, 26, 10, 0))
    assert settled.cash == pytest.approx(11_450.0)
    assert settled.corporate_action_receivables == ()
    assert settled.positions[BOND].shares == 1_000


@pytest.mark.skipif(not ETF_DAILY.is_file(), reason="real ETF data is not available")
def test_real_513100_split_through_reference_broker() -> None:
    adapter = _real_adapter()
    _install_corporate_actions(adapter, [])
    _install_real_trade_calendar(adapter)

    events, _anomalies = adapter.etf_dividend_events()
    split = next(
        item
        for item in events
        if item.security == NASDAQ and item.ex_date == date(2022, 1, 14)
    )
    assert split.kinds == frozenset({CorporateActionKind.CAPITALIZATION})
    assert split.transfer_ratio == pytest.approx(4.0)
    assert split.available_date == date(2022, 1, 14)
    assert split.listing_date == date(2022, 1, 14)

    broker = ReferenceBroker(10_000)
    # Seed 1,000 shares at the reviewer's last_price.
    broker._positions[NASDAQ] = Position(NASDAQ, 1_000, 1_000, 5.192, 5.192)
    before = broker.portfolio(datetime(2022, 1, 13, 15, 0))
    broker.begin_day(date(2022, 1, 14))
    application = broker.apply_corporate_action(split)
    after = broker.portfolio(datetime(2022, 1, 14, 10, 0))

    assert application.free_shares == 4_000
    assert after.positions[NASDAQ].shares == 5_000
    assert after.positions[NASDAQ].closeable_shares == 5_000
    # The account marks the position at the ex-reference price on the ex-date
    # (with or without an instrument registry), so market value is conserved.
    assert after.positions[NASDAQ].last_price == pytest.approx(1.0384)
    assert before.positions[NASDAQ].market_value == pytest.approx(5_192.0)
    assert after.positions[NASDAQ].market_value == pytest.approx(5_192.0)


def test_etf_daily_file_with_missing_column_degrades_without_touching_stocks(
    tmp_path: Path,
) -> None:
    etf_path = tmp_path / "etf_daily.parquet"
    _write_etf_daily_missing_pre_close(etf_path)
    minute_dir = tmp_path / "minute"
    minute_dir.mkdir()
    _write_stock_minute(
        minute_dir / "600000.SH.parquet",
        [(datetime(2024, 1, 2, 9, 45), 10.0, 10.1, 9.9, 10.05, 1_000.0, 10_000.0)],
    )
    adapter = DuckDBMarketData(
        duckdb.connect(),
        DuckDBMarketDataSources(
            data_root=tmp_path,
            minute_directory=minute_dir,
            etf_daily_path=etf_path,
        ),
        build_views=False,
        instruments=InstrumentRegistry({"511010.SH": "BOND_ETF"}),
    )
    stock = SecurityId("600000.SH")

    with pytest.warns(RuntimeWarning, match="ETF daily data"):
        assert not adapter.bars(
            [BOND], datetime(2024, 1, 2, 9, 30), datetime(2024, 1, 2, 10, 0), "15m"
        )
    # The earlier failure is cached as "no ETF data"; state does not re-warn.
    assert adapter.daily_market_state([BOND], date(2024, 1, 2))[BOND].paused

    # The bad ETF file does not affect the stock path.
    stock_bar = adapter.bars(
        [stock], datetime(2024, 1, 2, 9, 30), datetime(2024, 1, 2, 10, 0), "15m"
    )[0]
    assert stock_bar.security == stock
    assert stock_bar.close == pytest.approx(10.05)


def _etf_rows_with_trailing_gaps() -> list[tuple[object, ...]]:
    """30 complete rows, then 30 rows with NULL pre_close/vol/amount.

    Row values are deliberately row-specific so a forward-filled capacity can
    be traced to one exact source session.  Row 30 (2024-01-30) is the last
    complete row; row 35 (2024-02-04) is the first gap row used in assertions.
    """
    rows: list[tuple[object, ...]] = []
    for index in range(1, 31):
        day = date(2024, 1, 1) + timedelta(days=index - 1)
        rows.append(
            (
                "511010.SH",
                day,
                10.0,
                10.2,
                9.9,
                10.0 + index / 100.0,
                9.95,
                1000.0 + index,
                200.0 + index,
                1.0,
            )
        )
    for index in range(31, 61):
        day = date(2024, 1, 1) + timedelta(days=index - 1)
        rows.append(("511010.SH", day, 10.5, 10.6, 10.4, 10.5, None, None, None, 1.0))
    return rows


def test_etf_gap_rows_forward_fill_intraday_capacity_state_and_fill(
    tmp_path: Path,
) -> None:
    adapter = _adapter(tmp_path, _etf_rows_with_trailing_gaps())
    gap_day = date(2024, 2, 4)  # row 35; rows 31..34 are also gap rows
    etf = adapter._etf_data()

    bar = etf.bar_at(BOND, gap_day, time(10, 0))
    assert bar is not None
    assert bar.timestamp == datetime(2024, 2, 4, 10, 0)
    assert (bar.open, bar.high, bar.low, bar.close) == (10.5, 10.5, 10.5, 10.5)
    # Last valued volume is row 30 (2024-01-30): 1030 lots * 100 shares.
    assert bar.volume == 103_000.0
    # Last valued amount is the same row: 230 thousand CNY * 1000.
    assert bar.amount == 230_000.0
    assert bar.adj_factor == 1.0
    assert adapter.execution_bars_at([BOND], gap_day, time(10, 0))[0] == bar
    source = etf.row_on(BOND, date(2024, 1, 30))
    assert source is not None
    assert (source.vol, source.amount) == (1030.0, 230.0)
    first_gap_row = etf.row_on(BOND, date(2024, 1, 31))
    assert first_gap_row is not None and first_gap_row.vol is None

    state = adapter.daily_market_state([BOND], gap_day)[BOND]
    assert not state.paused
    # Effective pre_close is row 34 (2024-02-03) close 10.5:
    # 10.5 * 1.1 = 11.55 and 10.5 * 0.9 = 9.45 (0.001 tick).
    assert state.up_limit == pytest.approx(11.55)
    assert state.down_limit == pytest.approx(9.45)
    # Last 20 valued amount rows are 2024-01-11..2024-01-30 (211..230):
    # mean 220.5 thousand CNY = 220_500 CNY.
    assert state.adv20 == pytest.approx(220_500.0)

    # The real broker accepts a 100-share buy on the gap day: the forward
    # filled bar volume and the skipped-gap adv20 both stay valid.
    registry = InstrumentRegistry({"511010.SH": "BOND_ETF"})
    broker = ReferenceBroker(10_000, instruments=registry)
    broker.begin_day(gap_day)
    timestamp = datetime(2024, 2, 4, 10, 0)
    broker.submit(OrderIntent("gap-buy", timestamp, BOND, Side.BUY, 100, ExecutionPhase.BUY))
    fills = broker.process(timestamp, {bar.security: bar}, {BOND: state})
    assert len(fills) == 1
    assert fills[0].shares == 100
    assert broker.portfolio(timestamp).positions[BOND].shares == 100


def test_etf_data_gaps_lists_only_null_field_rows(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path, _etf_rows_with_trailing_gaps())

    gaps = adapter.etf_data_gaps()
    expected_days = [date(2024, 1, 31) + timedelta(days=offset) for offset in range(30)]
    assert [gap.trade_date for gap in gaps] == expected_days
    assert all(gap.security == BOND for gap in gaps)
    assert all(
        gap.missing_fields == ("pre_close", "vol", "amount") for gap in gaps
    )
    assert adapter.etf_data_gaps(["511010.SH"]) == gaps
    assert adapter.etf_data_gaps((BOND,)) == gaps
    assert adapter.etf_data_gaps(["511260.SH"]) == ()


def test_etf_single_gap_row_without_any_valued_volume_is_paused(
    tmp_path: Path,
) -> None:
    rows = [
        ("511010.SH", date(2024, 1, 2), 10.0, 10.0, 10.0, 10.0, None, None, None, 1.0)
    ]
    adapter = _adapter(tmp_path, rows)

    state = adapter.daily_market_state([BOND], date(2024, 1, 2))[BOND]
    assert state.paused
    # No previous close exists, so the limits cannot be inferred.
    assert state.up_limit is None
    assert state.down_limit is None
    assert state.adv20 is None

    bar = adapter.execution_bars_at([BOND], date(2024, 1, 2), time(10, 0))[0]
    assert bar.volume == 0.0
    assert bar.amount == 0.0
    assert bar.adj_factor == 1.0

    gaps = adapter.etf_data_gaps()
    assert len(gaps) == 1
    assert gaps[0].trade_date == date(2024, 1, 2)
    assert gaps[0].missing_fields == ("pre_close", "vol", "amount")


def test_etf_real_zero_volume_is_valued_and_stops_the_forward_fill(
    tmp_path: Path,
) -> None:
    rows = [
        ("511010.SH", date(2024, 1, 2), 10.0, 10.0, 10.0, 10.0, 10.0, 50.0, 100.0, 1.0),
        ("511010.SH", date(2024, 1, 3), 10.0, 10.0, 10.0, 10.0, 10.0, 0.0, 0.0, 1.0),
        ("511010.SH", date(2024, 1, 4), 10.0, 10.0, 10.0, 10.0, None, None, None, 1.0),
    ]
    adapter = _adapter(tmp_path, rows)

    bar = adapter.execution_bars_at([BOND], date(2024, 1, 4), time(10, 0))[0]
    # The real 0.0 on 2024-01-03 is the most recent valued row; it must stop
    # the fill rather than falling back to 2024-01-02's 50 lots.
    assert bar.volume == 0.0
    assert bar.amount == 0.0

    state = adapter.daily_market_state([BOND], date(2024, 1, 4))[BOND]
    assert not state.paused  # a real 0.0 is a valued volume row
    # avg(100, 0) thousand CNY = 50 thousand CNY.
    assert state.adv20 == pytest.approx(50_000.0)
    # Effective pre_close is still the previous row's close 10.0.
    assert state.up_limit == pytest.approx(11.0)
    assert state.down_limit == pytest.approx(9.0)
    # A real 0.0/0.0 row is not a data gap; only 2024-01-04 is reported.
    assert [gap.trade_date for gap in adapter.etf_data_gaps()] == [date(2024, 1, 4)]


def test_etf_null_pre_close_with_factor_change_does_not_infer_dividend(
    tmp_path: Path,
) -> None:
    rows = [
        ("511010.SH", date(2024, 1, 2), 10.0, 10.0, 10.0, 10.0, 10.0, 100.0, 1000.0, 1.0),
        # A factor jump with no exchange pre_close: skipping is required, since
        # there is no ex-reference price to distinguish dividend from split.
        ("511010.SH", date(2024, 1, 3), 9.0, 9.0, 9.0, 9.0, None, None, None, 2.0),
    ]
    adapter = _adapter(tmp_path, rows)

    events, anomalies = adapter.etf_dividend_events()
    assert events == ()
    assert anomalies == ()
    assert adapter.etf_ignored_factor_changes() == ()

    gaps = adapter.etf_data_gaps()
    assert [(gap.trade_date, gap.missing_fields) for gap in gaps] == [
        (date(2024, 1, 3), ("pre_close", "vol", "amount"))
    ]
