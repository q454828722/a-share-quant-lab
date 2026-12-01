"""Benchmark coverage check (moved verbatim from ``BacktestRunner._validate_benchmark``)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime
from typing import Any


def validate_benchmark(
    market_data: Any,
    benchmark: Sequence[Mapping[str, object]],
    trading_days: Sequence[date],
    *,
    formal: bool,
    end: date,
    record: Callable[..., None],
) -> None:
    dates: list[date] = []
    for row in benchmark:
        raw = row.get("trade_date", row.get("date"))
        if isinstance(raw, datetime):
            dates.append(raw.date())
        elif isinstance(raw, date):
            dates.append(raw)
        elif raw is not None:
            dates.append(date.fromisoformat(str(raw)[:10]))
    expected = set(trading_days)
    if formal and trading_days:
        expected.add(market_data.previous_trading_day(trading_days[0]))
    observed = set(dates)
    complete = expected.issubset(observed) and len(dates) == len(observed)
    if formal and not complete:
        raise RuntimeError(
            "formal benchmark is missing or does not cover the full trading interval"
        )
    if not complete:
        record("benchmark_incomplete", end)

