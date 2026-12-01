"""Native ETF execution rules in the reference account (stage 3, part 2)."""

from __future__ import annotations

import os
from datetime import date, datetime, time
from pathlib import Path

import duckdb
import pytest

from adapters.duckdb.runtime import DuckDBMarketData, DuckDBMarketDataSources
from adapters.hikyuu.runtime import HikyuuBroker
from adapters.hikyuu.spike.capabilities import probe_hikyuu
from adapters.reference.broker import ReferenceBroker
from contracts.instruments import InstrumentRegistry
from contracts.models import (
    Bar,
    CorporateActionEvent,
    DailyMarketState,
    EvidenceStatus,
    ExecutionPhase,
    OrderIntent,
    Position,
    ReconciliationStatus,
    RejectReason,
    SecurityId,
    Side,
    StrategyParams,
)

DATA_ROOT = Path(os.environ.get("ASHARE_DATA_ROOT", "data"))  # real-data smoke tests skip when absent
ETF_DAILY = DATA_ROOT / "ETF数据" / "etf_daily.parquet"
TRADE_CALENDAR = DATA_ROOT / "补充数据/trade_calendar.parquet"

BOND = SecurityId("511010.SH")
NASDAQ = SecurityId("513100.SH")
EQUITY = SecurityId("510300.SH")
STOCK = SecurityId("600000.SH")

INSTRUMENTS = InstrumentRegistry(
    {
        "511010.SH": "BOND_ETF",
        "513100.SH": "CROSS_BORDER_ETF",
        "510300.SH": "EQUITY_ETF",
    }
)


def _market(
    security: SecurityId,
    day: date,
    *,
    price: float = 10.0,
    up_limit: float | None = None,
    down_limit: float | None = None,
    volume: float = 1_000_000.0,
    adv20: float = 1_000_000_000.0,
) -> tuple[datetime, dict[SecurityId, Bar], dict[SecurityId, DailyMarketState]]:
    timestamp = datetime.combine(day, time(9, 30))
    bar = Bar(security, timestamp, price, price, price, price, volume, volume * price)
    state = DailyMarketState(security, day, False, False, up_limit, down_limit, adv20)
    return timestamp, {security: bar}, {security: state}


def _intent(
    order_id: str,
    timestamp: datetime,
    security: SecurityId,
    side: Side,
    shares: int,
) -> OrderIntent:
    phase = ExecutionPhase.BUY if side is Side.BUY else ExecutionPhase.SELL
    return OrderIntent(order_id, timestamp, security, side, shares, phase)


def _cash_dividend(
    security: SecurityId,
    ex_date: date,
    record_date: date,
    cash_per_share: float = 0.5,
) -> CorporateActionEvent:
    return CorporateActionEvent(
        security,
        ex_date,
        cash_per_share=cash_per_share,
        record_date=record_date,
        available_date=record_date,
        payment_date=ex_date,
        market_effective_date=ex_date,
        accounting_date=ex_date,
        evidence_status=EvidenceStatus.PRIMARY_VERIFIED,
        reconciliation_status=ReconciliationStatus.EXACT,
    )


def _buy(
    broker: ReferenceBroker,
    day: date,
    security: SecurityId,
    shares: int,
    *,
    price: float = 10.0,
) -> None:
    broker.begin_day(day)
    timestamp, bars, states = _market(security, day, price=price)
    broker.submit(_intent("buy", timestamp, security, Side.BUY, shares))
    broker.process(timestamp, bars, states)


def _sell(
    broker: ReferenceBroker,
    day: date,
    security: SecurityId,
    shares: int,
    *,
    price: float = 10.0,
) -> None:
    timestamp, bars, states = _market(security, day, price=price)
    broker.submit(_intent("sell", timestamp, security, Side.SELL, shares))
    broker.process(timestamp, bars, states)


def test_bond_etf_t_plus_zero_allows_same_day_round_trip() -> None:
    day = date(2024, 1, 2)
    broker = ReferenceBroker(100_000, StrategyParams(), instruments=INSTRUMENTS)
    broker.begin_day(day)
    timestamp, bars, states = _market(BOND, day)

    broker.submit(_intent("buy", timestamp, BOND, Side.BUY, 100))
    assert broker.process(timestamp, bars, states)[0].shares == 100
    broker.submit(_intent("sell", timestamp, BOND, Side.SELL, 100))
    assert broker.process(timestamp, bars, states)[0].shares == 100
    assert broker.rejections() == ()


@pytest.mark.parametrize("security", [STOCK, EQUITY])
def test_stock_and_equity_etf_keep_t_plus_one(security: SecurityId) -> None:
    day = date(2024, 1, 2)
    broker = ReferenceBroker(100_000, StrategyParams(), instruments=INSTRUMENTS)
    broker.begin_day(day)
    timestamp, bars, states = _market(security, day)

    broker.submit(_intent("buy", timestamp, security, Side.BUY, 100))
    broker.process(timestamp, bars, states)
    broker.submit(_intent("sell", timestamp, security, Side.SELL, 100))
    assert broker.process(timestamp, bars, states) == ()
    assert broker.rejections()[-1].reason is RejectReason.T_PLUS_ONE


def test_etf_lot_size_uses_instrument_rules_not_global_board_lot() -> None:
    day = date(2024, 1, 2)
    params = StrategyParams(board_lot=200)

    etf_broker = ReferenceBroker(100_000, params, instruments=INSTRUMENTS)
    etf_broker.begin_day(day)
    timestamp, bars, states = _market(BOND, day)
    etf_broker.submit(_intent("etf-buy", timestamp, BOND, Side.BUY, 100))
    assert etf_broker.process(timestamp, bars, states)[0].shares == 100

    stock_broker = ReferenceBroker(100_000, params)
    stock_broker.begin_day(day)
    stock_timestamp, stock_bars, stock_states = _market(STOCK, day)
    stock_broker.submit(_intent("stock-buy", stock_timestamp, STOCK, Side.BUY, 100))
    assert stock_broker.process(stock_timestamp, stock_bars, stock_states) == ()
    assert stock_broker.rejections()[-1].reason is RejectReason.INVALID_LOT


def test_etf_odd_lot_buy_is_rejected_but_full_exit_is_allowed() -> None:
    day = date(2024, 1, 2)
    broker = ReferenceBroker(100_000, StrategyParams(), instruments=INSTRUMENTS)
    broker.begin_day(day)
    timestamp, bars, states = _market(BOND, day)
    broker.submit(_intent("odd-buy", timestamp, BOND, Side.BUY, 150))
    assert broker.process(timestamp, bars, states) == ()
    assert broker.rejections()[-1].reason is RejectReason.INVALID_LOT

    exiting = ReferenceBroker(100_000, StrategyParams(), instruments=INSTRUMENTS)
    exiting._positions[BOND] = Position(BOND, 150, 150, 10.0, 10.0)
    exiting.begin_day(day)
    exiting.submit(_intent("odd-exit", timestamp, BOND, Side.SELL, 150))
    assert exiting.process(timestamp, bars, states)[0].shares == 150


def test_etf_uses_etf_slippage_and_minimum_commission() -> None:
    day = date(2024, 1, 2)
    params = StrategyParams(slippage_rate=0.001, etf_slippage_rate=0.002)

    etf_broker = ReferenceBroker(100_000, params, instruments=INSTRUMENTS)
    etf_broker.begin_day(day)
    timestamp, bars, states = _market(BOND, day, price=2.0)
    etf_broker.submit(_intent("etf-buy", timestamp, BOND, Side.BUY, 100))
    etf_fill = etf_broker.process(timestamp, bars, states)[0]
    assert etf_fill.price == pytest.approx(2.0 * 1.002)
    assert etf_fill.commission == pytest.approx(5.0)

    stock_broker = ReferenceBroker(100_000, params)
    stock_broker.begin_day(day)
    stock_timestamp, stock_bars, stock_states = _market(STOCK, day, price=2.0)
    stock_broker.submit(_intent("stock-buy", stock_timestamp, STOCK, Side.BUY, 100))
    stock_fill = stock_broker.process(stock_timestamp, stock_bars, stock_states)[0]
    assert stock_fill.price == pytest.approx(2.0 * 1.001)


def test_etf_sell_fees_are_zero_while_stock_sell_is_unchanged() -> None:
    params = StrategyParams(transfer_fee_rate=0.00002)
    buy_day, sell_day = date(2024, 1, 2), date(2024, 1, 3)

    for security in (BOND, STOCK):
        broker = ReferenceBroker(100_000, params, instruments=INSTRUMENTS)
        _buy(broker, buy_day, security, 100)
        broker.begin_day(sell_day)
        _sell(broker, sell_day, security, 100)
        fill = broker.fills()[-1]
        gross = fill.price * fill.shares
        if security is STOCK:
            assert fill.stamp_tax == pytest.approx(gross * 0.0005)
            assert fill.transfer_fee == pytest.approx(gross * 0.00002)
        else:
            assert fill.stamp_tax == 0.0
            assert fill.transfer_fee == 0.0


def test_etf_limit_up_buy_and_limit_down_sell_are_rejected() -> None:
    day = date(2024, 1, 2)

    buying = ReferenceBroker(100_000, StrategyParams(), instruments=INSTRUMENTS)
    buying.begin_day(day)
    timestamp, bars, states = _market(BOND, day, price=11.0, up_limit=11.0)
    buying.submit(_intent("limit-up", timestamp, BOND, Side.BUY, 100))
    assert buying.process(timestamp, bars, states) == ()
    assert buying.rejections()[-1].reason is RejectReason.LIMIT_UP

    selling = ReferenceBroker(100_000, StrategyParams(), instruments=INSTRUMENTS)
    selling._positions[BOND] = Position(BOND, 100, 100, 10.0, 10.0)
    selling.begin_day(day)
    timestamp, bars, states = _market(BOND, day, price=9.0, down_limit=9.0)
    selling.submit(_intent("limit-down", timestamp, BOND, Side.SELL, 100))
    assert selling.process(timestamp, bars, states) == ()
    assert selling.rejections()[-1].reason is RejectReason.LIMIT_DOWN


def test_etf_dividend_and_short_sale_have_no_personal_dividend_tax() -> None:
    params = StrategyParams(account_tax_model="cn_individual_fifo")
    buy_day, ex_date = date(2024, 1, 2), date(2024, 1, 3)
    broker = ReferenceBroker(100_000, params, instruments=INSTRUMENTS)

    _buy(broker, buy_day, BOND, 1_000)
    broker.close_day(buy_day)
    broker.begin_day(ex_date)
    broker.apply_corporate_action(_cash_dividend(BOND, ex_date, buy_day))

    on_ex_date = broker.portfolio(datetime.combine(ex_date, time(10)))
    assert on_ex_date.tax_liability == 0.0
    assert on_ex_date.tax_paid == 0.0

    _sell(broker, ex_date, BOND, 1_000)
    broker.close_day(ex_date)
    after_sale = broker.portfolio(datetime.combine(ex_date, time(15)))
    assert after_sale.tax_liability == 0.0
    assert after_sale.tax_paid == 0.0


def test_stock_dividend_tax_is_unchanged_under_fifo() -> None:
    params = StrategyParams(account_tax_model="cn_individual_fifo")
    buy_day, ex_date = date(2024, 1, 2), date(2024, 1, 3)
    broker = ReferenceBroker(100_000, params, instruments=INSTRUMENTS)

    _buy(broker, buy_day, STOCK, 1_000)
    broker.close_day(buy_day)
    broker.begin_day(ex_date)
    broker.apply_corporate_action(_cash_dividend(STOCK, ex_date, buy_day))
    _sell(broker, ex_date, STOCK, 1_000)
    broker.close_day(ex_date)

    after_sale = broker.portfolio(datetime.combine(ex_date, time(15)))
    # Same convention as the existing stock account: sale within one month
    # settles the 20% bracket on a 0.5 CNY/share cash dividend, i.e. 100 CNY.
    assert after_sale.tax_paid == pytest.approx(100.0)
    assert after_sale.tax_liability == 0.0


def _real_adapter() -> DuckDBMarketData:
    adapter = DuckDBMarketData(duckdb.connect(), DuckDBMarketDataSources(), build_views=False)
    relation = "read_parquet('" + str(TRADE_CALENDAR).replace("'", "''") + "')"
    adapter.connection.execute(
        f"""CREATE TABLE trade_calendar AS
            SELECT DISTINCT CAST(trade_date AS DATE) AS trade_date
            FROM {relation}
            WHERE is_open
              AND CAST(trade_date AS DATE) BETWEEN DATE '2019-01-01' AND DATE '2026-12-31'
            ORDER BY 1"""
    )
    return adapter


@pytest.mark.skipif(
    not (ETF_DAILY.is_file() and TRADE_CALENDAR.is_file()),
    reason="real ETF data is not available",
)
def test_real_511010_dividend_adjusts_mark_and_pays_cash() -> None:
    adapter = _real_adapter()
    events, _anomalies = adapter.etf_dividend_events()
    event = next(
        item
        for item in events
        if item.security == BOND and item.ex_date == date(2025, 9, 23)
    )
    assert event.cash_per_share == pytest.approx(1.45)
    previous_close = adapter.closing_bars([BOND], date(2025, 9, 22))[0].close

    broker = ReferenceBroker(10_000, instruments=InstrumentRegistry.load_default())
    broker._positions[BOND] = Position(
        BOND, 1_000, 1_000, previous_close, previous_close
    )
    broker.begin_day(date(2025, 9, 23))
    before = broker.portfolio(datetime(2025, 9, 23, 9, 0))
    application = broker.apply_corporate_action(event)
    after = broker.portfolio(datetime(2025, 9, 23, 10, 0))

    assert application.cash_dividend == 0.0
    assert after.positions[BOND].shares == 1_000
    assert after.positions[BOND].last_price == pytest.approx(previous_close - 1.45)
    assert after.positions[BOND].market_value + after.receivable_value == pytest.approx(
        before.positions[BOND].market_value, abs=0.01
    )
    assert after.receivable_value == pytest.approx(1_450.0)

    broker.begin_day(date(2025, 9, 26))
    settled = broker.portfolio(datetime(2025, 9, 26, 10, 0))
    assert settled.cash - after.cash == pytest.approx(1_450.0)


@pytest.mark.skipif(
    not (ETF_DAILY.is_file() and TRADE_CALENDAR.is_file()),
    reason="real ETF data is not available",
)
def test_real_513100_split_adjusts_mark_and_keeps_value() -> None:
    adapter = _real_adapter()
    events, _anomalies = adapter.etf_dividend_events()
    split = next(
        item
        for item in events
        if item.security == NASDAQ and item.ex_date == date(2022, 1, 14)
    )
    assert split.transfer_ratio == pytest.approx(4.0)

    broker = ReferenceBroker(10_000, instruments=InstrumentRegistry.load_default())
    broker._positions[NASDAQ] = Position(NASDAQ, 1_000, 1_000, 5.192, 5.192)
    before = broker.portfolio(datetime(2022, 1, 13, 15, 0))
    broker.begin_day(date(2022, 1, 14))
    application = broker.apply_corporate_action(split)
    after = broker.portfolio(datetime(2022, 1, 14, 10, 0))

    assert application.free_shares == 4_000
    assert after.positions[NASDAQ].shares == 5_000
    assert after.positions[NASDAQ].last_price == pytest.approx(1.0384)
    assert after.positions[NASDAQ].market_value == pytest.approx(
        before.positions[NASDAQ].market_value, abs=0.01
    )
    assert after.receivable_value == 0.0


def test_etf_combined_cash_and_share_event_uses_ex_reference_price() -> None:
    buy_day, ex_date = date(2024, 1, 2), date(2024, 1, 3)
    listing_date, payment_date = date(2024, 1, 4), date(2024, 1, 5)
    broker = ReferenceBroker(100_000, instruments=INSTRUMENTS)
    broker._positions[NASDAQ] = Position(NASDAQ, 1_000, 1_000, 10.0, 10.0)
    broker.begin_day(ex_date)
    before = broker.portfolio(datetime.combine(ex_date, time(9)))

    event = CorporateActionEvent(
        NASDAQ,
        ex_date,
        cash_per_share=0.5,
        transfer_ratio=1.0,
        record_date=buy_day,
        available_date=buy_day,
        payment_date=payment_date,
        listing_date=listing_date,
        market_effective_date=ex_date,
        accounting_date=ex_date,
        evidence_status=EvidenceStatus.PRIMARY_VERIFIED,
        reconciliation_status=ReconciliationStatus.EXACT,
    )
    broker.apply_corporate_action(event)
    after = broker.portfolio(datetime.combine(ex_date, time(10)))

    # (10.0 - 0.5) / (1 + 1) = 4.75; the mark and the receivable share mark
    # must both use the ex-reference price.
    assert after.positions[NASDAQ].shares == 1_000
    assert after.positions[NASDAQ].last_price == pytest.approx(4.75)
    assert broker._marks[NASDAQ] == pytest.approx(4.75)
    assert after.receivable_value == pytest.approx(500.0 + 1_000 * 4.75)
    assert after.total_value == pytest.approx(before.total_value, abs=0.01)


def test_reference_broker_without_registry_still_rejects_etf() -> None:
    day = date(2024, 1, 2)
    broker = ReferenceBroker(100_000)
    broker.begin_day(day)
    timestamp, bars, states = _market(BOND, day)
    broker.submit(_intent("etf-buy", timestamp, BOND, Side.BUY, 100))
    assert broker.process(timestamp, bars, states) == ()
    assert broker.rejections()[-1].reason is RejectReason.OTHER


def test_hikyuu_broker_still_rejects_etf_orders(tmp_path: Path) -> None:
    if not probe_hikyuu().capabilities["import"].supported:
        pytest.skip("Hikyuu is unavailable")
    day = date(2024, 1, 2)
    broker = HikyuuBroker(100_000, StrategyParams(), registry_dir=tmp_path)
    broker.begin_day(day)
    timestamp, bars, states = _market(BOND, day)
    broker.submit(_intent("etf-buy", timestamp, BOND, Side.BUY, 100))
    assert broker.process(timestamp, bars, states) == ()
    assert broker.rejections()[-1].reason is RejectReason.OTHER


def test_non_taxable_etf_dividend_ignores_the_withholding_rate() -> None:
    """B: an ETF cash dividend is not pre-withheld; the stock path is unchanged."""
    day = date(2024, 1, 2)
    params = StrategyParams(dividend_withholding_rate=0.2)

    etf_broker = ReferenceBroker(100_000, params, instruments=INSTRUMENTS)
    etf_broker._positions[BOND] = Position(BOND, 1_000, 1_000, 10.0, 10.0)
    etf_broker.begin_day(day)
    etf_broker.apply_corporate_action(_cash_dividend(BOND, day, date(2024, 1, 1)))
    assert etf_broker.portfolio(datetime.combine(day, time(10))).cash == pytest.approx(100_500.0)

    stock_broker = ReferenceBroker(100_000, params)
    stock_broker._positions[STOCK] = Position(STOCK, 1_000, 1_000, 10.0, 10.0)
    stock_broker.begin_day(day)
    stock_broker.apply_corporate_action(_cash_dividend(STOCK, day, date(2024, 1, 1)))
    assert stock_broker.portfolio(datetime.combine(day, time(10))).cash == pytest.approx(100_400.0)


@pytest.mark.parametrize("partial", [False, True])
def test_etf_bar_volume_accumulates_per_session(partial: bool) -> None:
    """C: the stale full-day volume is not reusable at every intraday cutoff."""
    day = date(2024, 1, 2)
    broker = ReferenceBroker(100_000, StrategyParams(partial_fill=partial), instruments=INSTRUMENTS)
    broker.begin_day(day)
    for moment, order_id in ((time(10), "first"), (time(11), "second")):
        timestamp = datetime.combine(day, moment)
        bar = Bar(BOND, timestamp, 10, 10, 10, 10, 1_000, 10_000)
        state = DailyMarketState(BOND, day, False, False, None, None, 1_000_000_000)
        broker.submit(_intent(order_id, timestamp, BOND, Side.BUY, 100))
        broker.process(timestamp, {BOND: bar}, {BOND: state})

    assert len(broker.fills()) == 1
    assert broker.rejections()[-1].reason is RejectReason.ADV_CAPACITY


def test_etf_consecutive_events_with_pending_share_receivable_conserve_nav() -> None:
    """D: a later dividend also applies to unlisted shares from an earlier split."""
    ex_date = date(2024, 1, 2)
    dividend_day = date(2024, 1, 3)
    listing_day = date(2024, 1, 4)
    broker = ReferenceBroker(0, instruments=INSTRUMENTS)
    broker._positions[BOND] = Position(BOND, 1_000, 1_000, 10.0, 10.0)
    broker.begin_day(ex_date)

    split = CorporateActionEvent(
        BOND,
        ex_date,
        transfer_ratio=1.0,
        available_date=ex_date,
        listing_date=listing_day,
        market_effective_date=ex_date,
        accounting_date=ex_date,
        evidence_status=EvidenceStatus.PRIMARY_VERIFIED,
        reconciliation_status=ReconciliationStatus.EXACT,
    )
    broker.apply_corporate_action(split)
    after_split = broker.portfolio(datetime.combine(ex_date, time(10)))
    assert after_split.total_value == pytest.approx(10_000.0)

    broker.begin_day(dividend_day)
    dividend = CorporateActionEvent(
        BOND,
        dividend_day,
        cash_per_share=0.5,
        available_date=dividend_day,
        payment_date=dividend_day,
        market_effective_date=dividend_day,
        accounting_date=dividend_day,
        evidence_status=EvidenceStatus.PRIMARY_VERIFIED,
        reconciliation_status=ReconciliationStatus.EXACT,
    )
    application = broker.apply_corporate_action(dividend)
    after_dividend = broker.portfolio(datetime.combine(dividend_day, time(10)))
    # 2,000 entitled shares (1,000 held + 1,000 unlisted from the split).
    assert application.cash_dividend == pytest.approx(1_000.0)
    assert after_dividend.cash + sum(p.market_value for p in after_dividend.positions.values()) + after_dividend.receivable_value == pytest.approx(10_000.0)

    broker.begin_day(listing_day)
    after_listing = broker.portfolio(datetime.combine(listing_day, time(10)))
    assert after_listing.positions[BOND].shares == 2_000
    assert after_listing.cash + sum(p.market_value for p in after_listing.positions.values()) + after_listing.receivable_value == pytest.approx(10_000.0)
