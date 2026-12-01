"""Pluggable rebalance calendar and execution-timing models for the runner.

Pure refactor of branches that used to live inline in ``BacktestRunner``: the
runner now asks these objects instead of testing ``execution_price_model``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from typing import Any, Protocol

from contracts.models import Bar, SecurityId

SELL_TIME = time(9, 35)
BUY_TIME = time(9, 45)
OPEN_BAR_TIME = time(10, 0)  # default bar; overridden by params.rebalance_time
RETRY_TIME = time(14, 45)


class RebalanceCalendar:
    """Maps a trading day to its rebalance-period key (new key => rebalance day)."""

    def __init__(self, params: Any) -> None:
        freq = getattr(params, 'rebalance_frequency', 'monthly') or 'monthly'
        self.frequency = str(freq).strip().lower()

    def period(self, day: date) -> tuple[int, int]:
        freq = self.frequency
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
        return (day.year, day.month)  # monthly（默认）


def _rebalance_bar_time(params: Any) -> time:
    raw = getattr(params, 'rebalance_time', '10:00') or '10:00'
    try:
        hh, mm = str(raw).split(':')
        return time(int(hh), int(mm))
    except Exception:
        return OPEN_BAR_TIME


class ExecutionSchedule(Protocol):
    """Execution timing / pricing model. ``bar_time`` is the rebalance bar."""

    bar_time: time
    #: whether ``_bars_at`` may use the market-data adapter's ``execution_bars_at``
    use_execution_loader: bool
    #: whether buys re-fetch bars at ``buy_fill_time`` (vs reusing the sell bars)
    refetch_bars_for_buy: bool
    retry_time: time

    def sell_decision(self, day: date) -> datetime: ...
    def sell_fill(self, day: date) -> datetime: ...
    def buy_decision(self, day: date) -> datetime: ...
    def buy_fill_time(self) -> time: ...
    def retry_decision(self, day: date) -> datetime: ...
    def reference_prices(
        self,
        securities: Sequence[SecurityId],
        signal_day: date,
        execution_day: date,
        market_data: Any,
        frequency: Any,
        bars_at: Callable[[Sequence[SecurityId], date, time], Mapping[SecurityId, Bar]],
    ) -> Mapping[SecurityId | str, float]: ...
    def select_bars(
        self,
        securities: Sequence[SecurityId],
        exact: Mapping[SecurityId, Bar],
        latest: Mapping[SecurityId, Bar],
    ) -> Mapping[SecurityId, Bar]: ...


class BarOpenSchedule:
    """Default: fill at the configured bar's open price."""

    use_execution_loader = True
    refetch_bars_for_buy = False
    retry_time = RETRY_TIME

    def __init__(self, bar_time: time) -> None:
        self.bar_time = bar_time

    def sell_decision(self, day: date) -> datetime:
        return datetime.combine(day, SELL_TIME)

    def sell_fill(self, day: date) -> datetime:
        return datetime.combine(day, self.bar_time)

    def buy_decision(self, day: date) -> datetime:
        return datetime.combine(day, BUY_TIME)

    def buy_fill_time(self) -> time:
        return self.bar_time

    def retry_decision(self, day: date) -> datetime:
        return datetime.combine(day, RETRY_TIME)

    def reference_prices(self, securities, signal_day, execution_day, market_data, frequency, bars_at):
        bars = bars_at(securities, execution_day, self.bar_time)
        return {security: bar.open for security, bar in bars.items()}

    def select_bars(self, securities, exact, latest):
        return {
            security: exact.get(security, latest[security])
            for security in securities
            if security in exact or security in latest
        }


class NextCloseSchedule:
    """Decide on one bar, fill at the next bar's close (priced as ``open``)."""

    use_execution_loader = False
    refetch_bars_for_buy = True
    retry_time = RETRY_TIME

    def __init__(self, bar_time: time) -> None:
        self.bar_time = bar_time

    def sell_decision(self, day: date) -> datetime:
        return datetime.combine(day, SELL_TIME)

    def sell_fill(self, day: date) -> datetime:
        return datetime.combine(day, self.bar_time)

    def buy_decision(self, day: date) -> datetime:
        return datetime.combine(day, self.bar_time)

    def buy_fill_time(self) -> time:
        return (datetime.combine(date.min, self.bar_time) + timedelta(minutes=15)).time()

    def retry_decision(self, day: date) -> datetime:
        return datetime.combine(day, RETRY_TIME) - timedelta(minutes=15)

    def reference_prices(self, securities, signal_day, execution_day, market_data, frequency, bars_at):
        prior_bars = market_data.bars(securities, datetime.combine(signal_day, time(9, 30)),
                                      datetime.combine(signal_day, time(15)), frequency)
        return {
            bar.security: bar.close for bar in sorted(prior_bars, key=lambda b: b.timestamp)
            if bar.timestamp.date() == signal_day and bar.timestamp.time() <= time(15)
        }

    def select_bars(self, securities, exact, latest):
        return {security: replace(bar, open=bar.close) for security, bar in exact.items()}


def make_schedule(runtime: Mapping[str, Any], params: Any) -> ExecutionSchedule:
    """Only the exact value ``"next_close"`` selects NextClose; anything else is BarOpen."""
    bar_time = _rebalance_bar_time(params)
    if runtime.get("execution_price_model") == "next_close":
        return NextCloseSchedule(bar_time)
    return BarOpenSchedule(bar_time)


def bars_at(market_data: Any, schedule: Any, frequency: Any,
            securities: Sequence[SecurityId], day: date, value: time) -> Mapping[SecurityId, Bar]:
    """Bars at ``value`` on ``day`` (moved verbatim from ``BacktestRunner._bars_at``)."""
    if not securities:
        return {}
    timestamp = datetime.combine(day, value)
    execution_loader = getattr(market_data, "execution_bars_at", None)
    if not schedule.use_execution_loader:
        execution_loader = None
    bars = (
        execution_loader(securities, day, value)
        if callable(execution_loader)
        else market_data.bars(
            securities,
            datetime.combine(day, time(9, 30)),
            timestamp,
            frequency,
        )
    )
    # 精确匹配目标 bar；缺失时回退到当天 <= 目标时间的最近 bar（PIT，无未来数据）
    exact: dict[SecurityId, Bar] = {}
    latest: dict[SecurityId, Bar] = {}
    for bar in bars:
        # A fallback is valid only within this execution day and at/before
        # the requested time.  A previous-day or future bar is a true
        # no-bar condition, not a time-match candidate.
        if bar.timestamp.date() != day or bar.timestamp > timestamp:
            continue
        if bar.security not in latest or bar.timestamp > latest[bar.security].timestamp:
            latest[bar.security] = bar
        if bar.timestamp == timestamp:
            exact[bar.security] = bar
    # Select independently per security: one exact bar must not suppress a
    # valid <= target-time fallback for another security.  Securities with no
    # same-day bar remain absent so the broker records a real NO_BAR rejection
    # rather than receiving a fabricated future/previous-session price.
    return schedule.select_bars(securities, exact, latest)
