from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, time, timedelta
from types import SimpleNamespace

import pytest

from contracts.models import Bar, SecurityId
from orchestration.schedule import (
    BarOpenSchedule,
    NextCloseSchedule,
    RebalanceCalendar,
    make_schedule,
)


def _old_rebalance_period(params, day: date):
    # Verbatim copy of BacktestRunner._rebalance_period at commit 98389e0.
    freq = getattr(params, 'rebalance_frequency', 'monthly') or 'monthly'
    freq = str(freq).strip().lower()
    iso_year, iso_week, _ = day.isocalendar()
    if freq == 'weekly':
        return (iso_year, iso_week)
    if freq == 'biweekly':
        return (iso_year, iso_week // 2)
    if freq == 'bimonthly':
        return (day.year, (day.month - 1) // 2)
    if freq == 'quarterly':
        return (day.year, (day.month - 1) // 3)
    if freq == 'semiannual':
        return (day.year, (day.month - 1) // 6)
    if freq == 'annual':
        return (day.year, 0)
    return (day.year, day.month)


def _old_rebalance_bar_time(params):
    # Verbatim copy of BacktestRunner._rebalance_bar_time at commit 98389e0.
    raw = getattr(params, 'rebalance_time', '10:00') or '10:00'
    try:
        hh, mm = str(raw).split(':')
        return time(int(hh), int(mm))
    except Exception:
        return time(10, 0)


DAYS = [date(2022, 12, 1) + timedelta(days=i) for i in range(0, 900)]


@pytest.mark.parametrize("freq", ["weekly", "biweekly", "monthly", "bimonthly", "quarterly",
                                  "semiannual", "annual", " Weekly ", "unknown", "", None])
def test_calendar_matches_old_period(freq):
    params = SimpleNamespace(rebalance_frequency=freq)
    cal = RebalanceCalendar(params)
    for day in DAYS:
        assert cal.period(day) == _old_rebalance_period(params, day)


def test_calendar_missing_attribute_is_monthly():
    cal = RebalanceCalendar(SimpleNamespace())
    assert cal.period(date(2024, 3, 5)) == (2024, 3)


@pytest.mark.parametrize("model,cls", [
    ("MISSING", BarOpenSchedule), (None, BarOpenSchedule), ("next_close", NextCloseSchedule),
    ("NEXT_CLOSE", BarOpenSchedule), ("bogus", BarOpenSchedule), ("bar_open", BarOpenSchedule),
])
def test_factory_matches_old_predicate(model, cls):
    runtime = {} if model == "MISSING" else {"execution_price_model": model}
    assert type(make_schedule(runtime, SimpleNamespace(rebalance_time="10:00"))) is cls


@pytest.mark.parametrize("raw", ["10:00", "14:45", "09:30", "bad", "", None, "25:00"])
def test_factory_bar_time_matches_old(raw):
    params = SimpleNamespace(rebalance_time=raw)
    assert make_schedule({}, params).bar_time == _old_rebalance_bar_time(params)
    assert make_schedule({"execution_price_model": "next_close"}, params).bar_time == _old_rebalance_bar_time(params)


DAY = date(2024, 3, 5)


def test_bar_open_schedule_points():
    s = BarOpenSchedule(time(10, 0))
    assert s.sell_decision(DAY) == datetime(2024, 3, 5, 9, 35)
    assert s.sell_fill(DAY) == datetime(2024, 3, 5, 10, 0)
    assert s.buy_decision(DAY) == datetime(2024, 3, 5, 9, 45)
    assert s.buy_fill_time() == time(10, 0)
    assert not s.refetch_bars_for_buy and s.use_execution_loader
    assert s.retry_time == time(14, 45)
    assert s.retry_decision(DAY) == datetime(2024, 3, 5, 14, 45)


def test_next_close_schedule_points():
    s = NextCloseSchedule(time(10, 0))
    assert s.sell_decision(DAY) == datetime(2024, 3, 5, 9, 35)
    assert s.sell_fill(DAY) == datetime(2024, 3, 5, 10, 0)
    assert s.buy_decision(DAY) == datetime(2024, 3, 5, 10, 0)
    assert s.buy_fill_time() == time(10, 15)
    assert s.refetch_bars_for_buy and not s.use_execution_loader
    assert s.retry_time == time(14, 45)
    assert s.retry_decision(DAY) == datetime(2024, 3, 5, 14, 30)


SEC_A, SEC_B, SEC_C = SecurityId("000001.SZ"), SecurityId("000002.SZ"), SecurityId("000003.SZ")


def _bar(sec, ts, o, c):
    return Bar(sec, ts, o, max(o, c), min(o, c), c, 1000.0, 1e6)


def test_bar_open_reference_and_selection():
    s = BarOpenSchedule(time(10, 0))
    calls = []
    bar = _bar(SEC_A, datetime(2024, 3, 5, 10), 5.0, 6.0)

    def bars_at(secs, day, value):
        calls.append((tuple(secs), day, value))
        return {SEC_A: bar}

    prices = s.reference_prices([SEC_A], date(2024, 3, 4), DAY, object(), "15m", bars_at)
    assert prices == {SEC_A: 5.0}
    assert calls == [((SEC_A,), DAY, time(10, 0))]  # execution day, rebalance bar, open
    exact = {SEC_A: bar}
    latest = {SEC_A: bar, SEC_B: _bar(SEC_B, datetime(2024, 3, 5, 9, 45), 1.0, 2.0)}
    out = s.select_bars([SEC_A, SEC_B, SEC_C], exact, latest)
    assert out == {SEC_A: bar, SEC_B: latest[SEC_B]} and list(out) == [SEC_A, SEC_B]


def test_next_close_reference_and_selection():
    s = NextCloseSchedule(time(10, 0))
    signal = date(2024, 3, 4)
    seen = []
    bars = [
        _bar(SEC_A, datetime(2024, 3, 4, 14, 45), 1.0, 2.0),
        _bar(SEC_A, datetime(2024, 3, 4, 15, 0), 2.0, 3.0),
        _bar(SEC_B, datetime(2024, 3, 1, 15, 0), 2.0, 9.0),  # other day: dropped
    ]

    class MD:
        def bars(self, secs, start, end, freq):
            seen.append((tuple(secs), start, end, freq))
            return bars

    prices = s.reference_prices([SEC_A, SEC_B], signal, DAY, MD(), "15m", lambda *a: pytest.fail("no _bars_at"))
    assert prices == {SEC_A: 3.0}  # signal-day close, last bar wins
    assert seen == [((SEC_A, SEC_B), datetime(2024, 3, 4, 9, 30), datetime(2024, 3, 4, 15), "15m")]
    bar = _bar(SEC_A, datetime(2024, 3, 5, 10), 5.0, 6.0)
    out = s.select_bars([SEC_A, SEC_B], {SEC_A: bar}, {SEC_A: bar, SEC_B: _bar(SEC_B, datetime(2024, 3, 5, 9, 45), 1, 2)})
    assert out == {SEC_A: replace(bar, open=bar.close)} and out[SEC_A].open == 6.0
