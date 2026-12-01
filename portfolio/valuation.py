"""Close-of-day valuation marks (moved verbatim from ``BacktestRunner._mark_close``)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import date, datetime, time
from typing import Any

from contracts.models import Bar, PortfolioState, SecurityId


class CloseMarker:
    """Marks positions at the close; tracks stale / zero-marked securities across days."""

    def __init__(self, market_data: Any, broker: Any, params: Any, frequency: Any,
                 record: Callable[..., None]) -> None:
        self._market_data = market_data
        self._broker = broker
        self._params = params
        self._frequency = frequency
        self._record = record
        self._missing_close_days: dict[SecurityId, int] = {}
        self._zero_marked: dict[SecurityId, str] = {}

    def mark(self, day: date) -> PortfolioState:
        raw = self._broker.portfolio(datetime.combine(day, time(15, 0)))
        securities = set(raw.positions)
        securities.update(
            item.security
            for item in raw.corporate_action_receivables
            if item.share_count > 0
        )
        if not securities:
            return raw
        ordered = sorted(securities, key=lambda item: item.code)
        closing_loader = getattr(self._market_data, "closing_bars", None)
        bars = (
            closing_loader(ordered, day)
            if callable(closing_loader)
            else self._market_data.bars(
                ordered,
                datetime.combine(day, time.min),
                datetime.combine(day, time.max),
                self._frequency,
            )
        )
        closes: dict[SecurityId, Bar] = {}
        for bar in bars:
            if bar.timestamp.date() == day and (bar.security not in closes or bar.timestamp > closes[bar.security].timestamp):
                closes[bar.security] = bar
        marks = {security: bar.close for security, bar in closes.items()}
        delisting_loader = getattr(self._market_data, "delisting_dates", None)
        delisting_dates = (
            delisting_loader(ordered) if callable(delisting_loader) else {}
        )
        stale_limit = self._params.stale_mark_after_days
        for security in ordered:
            if security in closes:
                self._missing_close_days.pop(security, None)
                prior = self._zero_marked.pop(security, None)
                if prior is not None:
                    self._record(
                        "valuation_recovered", day, security=security.code, prior_reason=prior
                    )
                continue
            age = self._missing_close_days.get(security, 0) + 1
            self._missing_close_days[security] = age
            if self._params.stale_valuation_policy == "reject_missing":
                raise ValueError(f"missing close requires independently evidenced valuation: {security.code} {day}")
            delist_date = delisting_dates.get(security)
            reason: str | None = None
            if delist_date is not None and delist_date <= day:
                reason = "delisted_zero_mark"
            elif age >= stale_limit:
                reason = "stale_no_bar_zero_mark"
            if reason is not None:
                marks[security] = 0.0
                if security not in self._zero_marked:
                    self._zero_marked[security] = reason
                    self._record(
                        reason,
                        day,
                        security=security.code,
                        missing_trading_days=age,
                        delist_date=delist_date.isoformat() if delist_date else None,
                    )
        marker = getattr(self._broker, "mark_to_market", None)
        if marker is not None:
            marker(marks)
            return self._broker.portfolio(datetime.combine(day, time(15, 0)))
        positions = {
            security: replace(position, last_price=marks[security]) if security in marks else position
            for security, position in raw.positions.items()
        }
        receivables = tuple(
            replace(item, mark_price=marks.get(item.security, item.mark_price))
            for item in raw.corporate_action_receivables
        )
        return PortfolioState(raw.timestamp, raw.cash, positions, receivables,
                              tax_liability=raw.tax_liability, tax_paid=raw.tax_paid)
