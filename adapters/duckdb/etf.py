"""Daily-only ETF market data: point-in-time bar views, state and dividends.

The ETF feed has no minute files, so a request is served from the consolidated
daily table.  That table contains the complete session (including the close),
but the adapter never exposes it unchanged to an intraday consumer: the
requested timestamp selects a view.

Bar views
---------
* Request time < 09:30: no bar for that session.
* ``09:30 <= request time < 15:00`` (intraday view): only the opening price is
  known.  ``open == high == low == close == day open``; ``volume`` and
  ``amount`` are the most recent earlier session's full-day values (a known
  capacity estimate, not the current day's unknown turnover).  Rows whose
  source field is NULL are skipped, and each field is filled independently;
  the value is 0 when no earlier session reported it.  ``adj_factor`` is the
  previous session's factor.
* Request time >= 15:00 (closing view): the complete daily bar, used by
  ``closing_bars`` and close-of-day valuation.

No consumer, including ``NextCloseSchedule.select_bars`` (which does
``replace(bar, open=bar.close)``), can therefore obtain the current session's
close before 15:00.  The execution price of an intraday ETF order is the day's
open, a lagged price (a yellow-line assumption); the close is visible only
after 15:00.  ETF 无分钟线：盘中成交价只能取当日开盘价（滞后价，黄线），
收盘价只在 15:00 之后可见。

Bar timestamps
--------------
``bars(start, end)`` returns at most one bar per trading session.  Sessions
strictly before ``end.date()`` use the closing view and are timestamped 15:00
(skipped when 15:00 is before ``start``); the session on ``end.date()`` uses
the view selected by ``end.time()`` and is timestamped exactly at ``end``.
``bar_at(day, cutoff)`` timestamps its view exactly at
``datetime(day, cutoff)`` so that ``orchestration.schedule.bars_at``'s
exact-time matching and ``check_fill``'s timestamp equality check work.
``closing_bars`` uses ``cutoff=23:59:59``.

Corporate-action inference
--------------------------
The exchange ``pre_close`` on an ex-right session is the official ex-dividend
reference price (rounded to 0.001 CNY), so the **price-based** cash amount

``D1 = previous raw close - current pre_close``

is the real cash per share.  The factor-based amount

``D2 = previous raw close * (1 - old_factor / new_factor)``

is only a cross-check: ``adj_factor`` has 3-4 decimals, which on a 100+ CNY ETF
implies a ~0.01-0.1 CNY error.  A cash dividend event is emitted only when
``D1 > 0`` and ``abs(D1 - D2) <= 0.002 * previous raw close``; the event amount
is ``D1`` exactly.  ``D1 <= 0`` with a factor change is factor noise (for
example 511010.SH on 2026-06-18): it is neither an event nor an anomaly and is
kept in the queryable "ignored factor change" list.  Everything else is an
anomaly and emits no event.

Rows with a NULL ``pre_close`` (the forward pipeline's stitched gap) are
skipped: the exchange reference price is exactly what is missing, so a
dividend and a split cannot be told apart.  No event or anomaly is fabricated;
the row is reported by :meth:`EtfDailyData.etf_data_gaps` instead.

A price ratio ``previous raw close / current pre_close >= 1.5`` is a share
split, not a dividend.  The split ratio is ``round(ratio)`` and must satisfy
``abs(ratio - rounded) <= 0.01 * rounded``; otherwise the change is an anomaly.
The event is expressed with the account-supported ``CAPITALIZATION`` kind:
``transfer_ratio = split_ratio - 1``, zero cash, and shares listed on the ex-date
so they are immediately tradable while average cost is diluted.

Settlement dates
----------------
``available_date`` is the ex-date: the ``pre_close`` and the new ``adj_factor``
only become visible at that session's open, so the event must not be backfilled.
``record_date`` stays the previous session.  The exchange cash payment date is
not in this feed, so ``payment_date`` is an explicit estimate: the third trading
day after the ex-date on the market ``trade_calendar``.  ``source`` and the
non-primary evidence status mark the whole action as inferred from daily data;
the date is not claimed to be verified.  If the calendar is unavailable or too
short, ``payment_date`` stays ``None`` and the cash remains a receivable instead
of being fabricated.
"""

from __future__ import annotations

import warnings
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

from contracts.instruments import InstrumentRegistry
from contracts.models import (
    Bar,
    CorporateActionEvent,
    CorporateActionKind,
    DailyMarketState,
    EvidenceStatus,
    ReconciliationStatus,
    SecurityId,
)

_VOLUME_MULTIPLIER = 100.0  # source vol is in lots (100 shares)
_AMOUNT_MULTIPLIER = 1000.0  # source amount is in thousand CNY
_OPEN_TIME = time(9, 30)
_CLOSE_TIME = time(15, 0)
_DIVIDEND_CROSS_CHECK_RELATIVE_TOLERANCE = 0.002  # of previous raw close
_SPLIT_PRICE_RATIO_THRESHOLD = 1.5
_SPLIT_RATIO_RELATIVE_TOLERANCE = 0.01
_ADV_WINDOW = 20
_ESTIMATED_PAYMENT_TRADING_DAYS = 3


@dataclass(frozen=True)
class EtfDailyRow:
    """One ETF daily row.

    ``None`` in ``pre_close``/``vol``/``amount`` means the source field is
    NULL (the forward pipeline after its stitched horizon has only
    open/high/low/close/adj_factor).  A vendor-supplied ``0.0`` stays ``0.0``:
    it is a real value, not a gap.  ``adj_factor`` defaults to 1.0 when absent.
    """

    security: SecurityId
    trade_date: date
    open: float
    high: float
    low: float
    close: float
    pre_close: float | None
    vol: float | None
    amount: float | None
    adj_factor: float


@dataclass(frozen=True)
class EtfDataGap:
    """A daily ETF row with at least one NULL source field.

    ``missing_fields`` is a subset of ``("pre_close", "vol", "amount")`` in
    that fixed order.  A gap is diagnostic only: readers degrade the affected
    value and never abort a backtest.
    """

    security: SecurityId
    trade_date: date
    missing_fields: tuple[str, ...]


@dataclass(frozen=True)
class EtfDividendAnomaly:
    """A factor change rejected by the dividend/split inference."""

    security: SecurityId
    ex_date: date
    price_gap_cash: float | None
    factor_implied_cash: float | None
    reason: str


@dataclass(frozen=True)
class EtfIgnoredFactorChange:
    """A factor change with no positive price gap; audit noise, not an event.

    ``D1 <= 0`` means the exchange ex-dividend reference price did not fall
    below the previous close.  Such a change is a stale/rounded ``adj_factor``
    artifact, so it is kept here for inspection but is not an anomaly and does
    not create a corporate action.
    """

    security: SecurityId
    ex_date: date
    price_gap_cash: float
    factor_implied_cash: float | None
    reason: str


class EtfDailyData:
    """Read-only in-memory view of the registered ETFs' daily rows.

    The four ETFs in the default table contain ~12k rows in total; loading them
    once is cheaper and more deterministic than issuing SQL per day.  A missing parquet
    file degrades to "no ETF data" (no bars, paused states, no events) because
    this layer is a data source, not a new pre-run gate.
    """

    def __init__(
        self,
        connection: Any,
        path: Path,
        instruments: InstrumentRegistry,
    ) -> None:
        self.connection = connection
        self.path = Path(path)
        self.instruments = instruments
        self._rows_by_code: dict[str, tuple[EtfDailyRow, ...]] | None = None
        self._dates_by_code: dict[str, tuple[date, ...]] = {}
        self._dividends: tuple[tuple[CorporateActionEvent, ...], tuple[EtfDividendAnomaly, ...]] | None = None
        self._ignored_factor_changes: tuple[EtfIgnoredFactorChange, ...] | None = None
        self._calendar_failure_reported = False

    def rows(self, security: SecurityId | str) -> tuple[EtfDailyRow, ...]:
        self._ensure_loaded()
        return self._rows_by_code.get(_code(security), ())

    def etf_data_gaps(
        self, codes: Sequence[str | SecurityId] | None = None
    ) -> tuple[EtfDataGap, ...]:
        """Return every loaded ETF row with a NULL nullable source field.

        ``codes`` narrows the result to the given ETF codes (``SecurityId`` is
        accepted too); ``None`` reports all registered ETFs.
        ``missing_fields`` uses the fixed order
        ``pre_close``/``vol``/``amount``.  This is a read-only diagnostic
        surface: it never inserts data, pauses a run or changes a bar.
        """
        self._ensure_loaded()
        assert self._rows_by_code is not None
        wanted = None if codes is None else {_code(code) for code in codes}
        gaps: list[EtfDataGap] = []
        for code in sorted(self._rows_by_code):
            if wanted is not None and code not in wanted:
                continue
            for row in self._rows_by_code[code]:
                missing = tuple(
                    name for name in ("pre_close", "vol", "amount")
                    if getattr(row, name) is None
                )
                if missing:
                    gaps.append(EtfDataGap(row.security, row.trade_date, missing))
        return tuple(gaps)

    def bar_at(self, security: SecurityId | str, day: date, cutoff: time) -> Bar | None:
        """Return the session view at exactly ``datetime(day, cutoff)``.

        ``cutoff < 09:30`` returns ``None``; an intraday cutoff returns the
        open-only view; a cutoff at/after 15:00 returns the complete daily bar.
        """
        row = self.row_on(security, day)
        if row is None:
            return None
        return self._view_at(row, cutoff, datetime.combine(day, cutoff))

    def bars(self, security: SecurityId | str, start: datetime, end: datetime) -> tuple[Bar, ...]:
        """Return at most one point-in-time bar per session inside the window.

        Earlier sessions are closing views timestamped 15:00.  The ``end``
        session uses the view selected by ``end.time()`` and is timestamped
        exactly at ``end`` (no bar at all when ``end.time() < 09:30``).
        """
        if start > end:
            return ()
        rows = self._rows_in_window(security, start.date(), end.date())
        end_date = end.date()
        output: list[Bar] = []
        for row in rows:
            if row.trade_date < end_date:
                timestamp = datetime.combine(row.trade_date, _CLOSE_TIME)
                if timestamp < start:
                    continue
                view = self._view_at(row, _CLOSE_TIME, timestamp)
            elif row.trade_date == end_date:
                view = self._view_at(row, end.time(), end)
            else:  # pragma: no cover - _rows_in_window already bounds the dates
                continue
            if view is not None:
                output.append(view)
        return tuple(output)

    def row_on(self, security: SecurityId | str, day: date) -> EtfDailyRow | None:
        self._ensure_loaded()
        code = _code(security)
        rows = self._rows_by_code.get(code, ())
        dates = self._dates_by_code.get(code, ())
        index = bisect_left(dates, day)
        if index < len(dates) and dates[index] == day:
            return rows[index]
        return None

    def market_state(self, security: SecurityId | str, value: date) -> DailyMarketState:
        """PIT daily state with an ADV window that excludes the current session.

        ``paused`` means "no daily row for this session", or "the row exists
        with a NULL ``vol`` and no earlier session has a valued ``vol``".  In
        the latter case the intraday view can only report volume 0, which
        ``check_fill`` rejects as an invalid bar, so the ETF is not tradable
        that day.  A real ``vol=0.0`` is a valued row and never triggers this.
        A first row with a real ``vol`` stays unpaused (its intraday capacity
        estimate is still 0, exactly as before, because current turnover is not
        a PIT input).

        ``adv20`` skips rows with a NULL ``amount`` and averages the last 20
        valued completed sessions; with none it is ``None`` (unknown capacity,
        not zero).

        Price limits use the effective ``pre_close``: when the source
        ``pre_close`` is NULL, the previous session's close is used.  This
        degradation cannot infer a dividend/split on this row -- the exchange
        ex-reference price is exactly the missing datum -- so
        ``dividend_events`` skips the row rather than fabricating a corporate
        action.  The limitation is visible through :meth:`etf_data_gaps`.

        The current session's volume is deliberately not consulted for ADV:
        it is unknown during the trading day and reading it would leak future
        turnover.
        """
        self._ensure_loaded()
        security_id = SecurityId(_code(security))
        rows = self._rows_by_code.get(security_id.code, ())
        dates = self._dates_by_code.get(security_id.code, ())
        current_index = bisect_right(dates, value) - 1
        current = rows[current_index] if current_index >= 0 and dates[current_index] == value else None
        prior_end = bisect_left(dates, value)
        # Keep the chronological summation order so a complete feed produces
        # bit-for-bit the same ADV20 as before.  NULL amount rows carry no
        # turnover information and are skipped.
        amounts = [
            row.amount for row in rows[:prior_end] if row.amount is not None
        ]
        recent_amounts = amounts[-_ADV_WINDOW:]
        adv20 = (
            sum(amount * _AMOUNT_MULTIPLIER for amount in recent_amounts)
            / len(recent_amounts)
            if recent_amounts
            else None
        )
        upper = lower = None
        effective_pre_close = (
            self._effective_pre_close(current) if current is not None else None
        )
        rules = self.instruments.rules_for(security_id)
        ratio = rules.price_limit_ratio
        if effective_pre_close is not None and effective_pre_close > 0 and ratio is not None:
            upper = _round_limit(effective_pre_close, ratio, rules.tick_size)
            lower = _round_limit(effective_pre_close, -ratio, rules.tick_size)
        paused = current is None or (
            current.vol is None
            and self._previous_valued_row(security_id, value, "vol") is None
        )
        return DailyMarketState(security_id, value, paused, False, upper, lower, adv20)

    def dividend_events(
        self,
    ) -> tuple[tuple[CorporateActionEvent, ...], tuple[EtfDividendAnomaly, ...]]:
        """Infer cash dividends/splits from factor changes; anomalies separated."""
        if self._dividends is not None:
            return self._dividends
        self._ensure_loaded()
        events: list[CorporateActionEvent] = []
        anomalies: list[EtfDividendAnomaly] = []
        ignored: list[EtfIgnoredFactorChange] = []
        for code in self.instruments.etf_codes:
            rows = self._rows_by_code.get(code, ())
            security = SecurityId(code)
            for previous, current in zip(rows, rows[1:], strict=False):
                if abs(current.adj_factor - previous.adj_factor) <= 1e-12:
                    continue
                event, anomaly, noise = self._infer_action(security, previous, current)
                if event is not None:
                    events.append(event)
                if anomaly is not None:
                    anomalies.append(anomaly)
                if noise is not None:
                    ignored.append(noise)
        events.sort(key=lambda item: (item.ex_date, item.security.code))
        anomalies.sort(key=lambda item: (item.ex_date, item.security.code))
        ignored.sort(key=lambda item: (item.ex_date, item.security.code))
        self._dividends = (tuple(events), tuple(anomalies))
        self._ignored_factor_changes = tuple(ignored)
        return self._dividends

    def ignored_factor_changes(self) -> tuple[EtfIgnoredFactorChange, ...]:
        """Return factor changes with ``D1 <= 0``, kept only for audit."""
        self.dividend_events()
        assert self._ignored_factor_changes is not None
        return self._ignored_factor_changes

    def _infer_action(
        self,
        security: SecurityId,
        previous: EtfDailyRow,
        current: EtfDailyRow,
    ) -> tuple[
        CorporateActionEvent | None,
        EtfDividendAnomaly | None,
        EtfIgnoredFactorChange | None,
    ]:
        """Classify one factor change into an event, an anomaly or ignored noise."""
        pre_close = current.pre_close
        if pre_close is None:
            # A stitched gap row has no exchange ex-reference price.  The
            # factor change cannot be classified without inventing a company
            # action, so it is skipped and reported through ``etf_data_gaps``.
            return None, None, None
        price_gap = previous.close - pre_close
        factor_cash: float | None = None
        if current.adj_factor > 0:
            factor_cash = previous.close * (1.0 - previous.adj_factor / current.adj_factor)

        if current.adj_factor <= 0 or previous.adj_factor <= 0:
            return None, self._anomaly(security, current, price_gap, factor_cash,
                                       "adj_factor 非正，无法交叉验证"), None
        if previous.close <= 0 or pre_close <= 0:
            return None, self._anomaly(security, current, price_gap, factor_cash,
                                       "前收盘价或除息参考价非正"), None

        ratio = previous.close / pre_close
        if ratio >= _SPLIT_PRICE_RATIO_THRESHOLD:
            split_ratio = float(round(ratio))
            if abs(ratio - split_ratio) > _SPLIT_RATIO_RELATIVE_TOLERANCE * split_ratio:
                return None, self._anomaly(
                    security, current, price_gap, factor_cash,
                    f"价格比例 {ratio:.6f} 与整数拆分比 {split_ratio:.0f} 相差超过 1%",
                ), None
            return self._split_event(security, previous, current, split_ratio), None, None

        if price_gap <= 0:
            return None, None, EtfIgnoredFactorChange(
                security=security,
                ex_date=current.trade_date,
                price_gap_cash=price_gap,
                factor_implied_cash=factor_cash,
                reason="D1 非正（除息参考价未下调），按因子噪声忽略",
            )
        if factor_cash is None or factor_cash <= 0:
            return None, self._anomaly(security, current, price_gap, factor_cash,
                                       "因子口径分红为零或为负"), None
        if abs(price_gap - factor_cash) > _DIVIDEND_CROSS_CHECK_RELATIVE_TOLERANCE * previous.close:
            return None, self._anomaly(
                security, current, price_gap, factor_cash,
                "两种算法相差超过前收盘的 0.2%",
            ), None
        return self._cash_dividend(security, previous, current, price_gap), None, None

    @staticmethod
    def _anomaly(
        security: SecurityId,
        current: EtfDailyRow,
        price_gap: float,
        factor_cash: float | None,
        reason: str,
    ) -> EtfDividendAnomaly:
        return EtfDividendAnomaly(
            security=security,
            ex_date=current.trade_date,
            price_gap_cash=price_gap,
            factor_implied_cash=factor_cash,
            reason=reason,
        )

    def _cash_dividend(
        self,
        security: SecurityId,
        previous: EtfDailyRow,
        current: EtfDailyRow,
        price_gap: float,
    ) -> CorporateActionEvent:
        payment_date = self._estimated_payment_date(current.trade_date)
        return CorporateActionEvent(
            security=security,
            ex_date=current.trade_date,
            # D1 is authoritative: the exchange pre_close is the official
            # ex-dividend reference rounded to 0.001 CNY, while adj_factor has
            # only 3-4 decimals and is used solely as a cross-check.
            cash_per_share=round(price_gap, 6),
            taxable_stock_per_share=0.0,
            resolved=True,
            source=(
                "etf_daily_adj_factor: inferred from daily pre_close/adj_factor; "
                "payment_date=ex_date+3 trading days (estimated, not verified)"
            ),
            action_id=f"etf-div:{security.code}:{current.trade_date.isoformat()}",
            kinds=frozenset({CorporateActionKind.CASH_DIVIDEND}),
            # pre_close and the new adj_factor are only visible at the ex-date
            # open, so the event cannot be backfilled to the previous session.
            available_date=current.trade_date,
            record_date=previous.trade_date,
            payment_date=payment_date,
            source_url="",
            source_sha256="",
            evidence_status=EvidenceStatus.SECONDARY_CORROBORATED,
            # The amount is exchange-tick exact; the settlement date is an
            # estimate, so do not label the action as fully verified.
            reconciliation_status=ReconciliationStatus.ROUNDING_BOUND,
            market_effective_date=current.trade_date,
            accounting_date=current.trade_date,
        )

    def _split_event(
        self,
        security: SecurityId,
        previous: EtfDailyRow,
        current: EtfDailyRow,
        split_ratio: float,
    ) -> CorporateActionEvent:
        return CorporateActionEvent(
            security=security,
            ex_date=current.trade_date,
            cash_per_share=0.0,
            # The account supports CAPITALIZATION, not STOCK_SPLIT: one old
            # share receives (split_ratio - 1) free shares, so N shares become
            # N * split_ratio with the same total cost and no cash or tax.
            transfer_ratio=split_ratio - 1.0,
            taxable_stock_per_share=0.0,
            resolved=True,
            source=(
                "etf_daily_adj_factor: inferred from daily pre_close/adj_factor; "
                "share ratio is an inferred value, not a verified notice"
            ),
            action_id=f"etf-split:{security.code}:{current.trade_date.isoformat()}",
            kinds=frozenset({CorporateActionKind.CAPITALIZATION}),
            # The new factor is only visible at the ex-date open.
            available_date=current.trade_date,
            record_date=previous.trade_date,
            # New shares list on the ex-date itself, so they are credited and
            # tradable on that session; there is no cash leg.
            payment_date=None,
            listing_date=current.trade_date,
            source_url="",
            source_sha256="",
            evidence_status=EvidenceStatus.SECONDARY_CORROBORATED,
            reconciliation_status=ReconciliationStatus.EXACT,
            market_effective_date=current.trade_date,
            accounting_date=current.trade_date,
        )

    def _bar(self, row: EtfDailyRow, timestamp: datetime) -> Bar:
        # A NULL vol/amount on the completed session means the source has no
        # turnover information for that day; expose 0 rather than fabricating
        # a value.  Capacity for intraday execution is forward-filled below.
        return Bar(
            row.security,
            timestamp,
            row.open,
            row.high,
            row.low,
            row.close,
            _present_or_zero(row.vol) * _VOLUME_MULTIPLIER,
            _present_or_zero(row.amount) * _AMOUNT_MULTIPLIER,
            row.adj_factor,
        )

    def _view_at(self, row: EtfDailyRow, cutoff: time, timestamp: datetime) -> Bar | None:
        """Return the point-in-time view for ``cutoff`` on ``row``'s session."""
        if cutoff < _OPEN_TIME:
            return None
        if cutoff < _CLOSE_TIME:
            previous = self._previous_row(row.security, row.trade_date)
            volume_row = self._previous_valued_row(row.security, row.trade_date, "vol")
            amount_row = self._previous_valued_row(row.security, row.trade_date, "amount")
            # The current session's turnover is unknown.  When the immediately
            # previous session is itself a stitched gap row, use the most
            # recent session that actually reported the field; volume and
            # amount are filled independently because one can be NULL while
            # the other is present.
            volume = (
                volume_row.vol * _VOLUME_MULTIPLIER
                if volume_row is not None and volume_row.vol is not None
                else 0.0
            )
            amount = (
                amount_row.amount * _AMOUNT_MULTIPLIER
                if amount_row is not None and amount_row.amount is not None
                else 0.0
            )
            adj_factor = previous.adj_factor if previous is not None else 1.0
            # Only the opening price is known.  All four prices are the open so
            # that a consumer replacing open with close still gets the open.
            return Bar(
                row.security,
                timestamp,
                row.open,
                row.open,
                row.open,
                row.open,
                volume,
                amount,
                adj_factor,
            )
        return self._bar(row, timestamp)

    def _previous_row(self, security: SecurityId, day: date) -> EtfDailyRow | None:
        self._ensure_loaded()
        code = security.code
        rows = self._rows_by_code.get(code, ())
        dates = self._dates_by_code.get(code, ())
        index = bisect_left(dates, day) - 1
        return rows[index] if index >= 0 else None

    def _previous_valued_row(
        self, security: SecurityId, day: date, field: str
    ) -> EtfDailyRow | None:
        """Most recent row strictly before ``day`` whose ``field`` is present.

        A real ``0.0`` is present; only ``None`` (a NULL source field) is
        skipped.  Returns ``None`` when the field has never been reported.
        """
        self._ensure_loaded()
        rows = self._rows_by_code.get(security.code, ())
        dates = self._dates_by_code.get(security.code, ())
        index = bisect_left(dates, day) - 1
        while index >= 0:
            if getattr(rows[index], field) is not None:
                return rows[index]
            index -= 1
        return None

    def _effective_pre_close(self, row: EtfDailyRow) -> float | None:
        """Reference price for price limits: ``pre_close`` or previous close.

        A NULL ``pre_close`` on a stitched gap row is replaced with the
        previous session's close.  That restores limit arithmetic, but it
        cannot reveal a dividend/split on this session: the exchange
        ex-reference price is exactly the missing datum.  This is a known
        limitation; the adapter does not fabricate a company action and
        ``dividend_events`` skips the row.  ``None`` means there is no previous
        session either, so the limits stay unknown.
        """
        if row.pre_close is not None:
            return row.pre_close
        previous = self._previous_row(row.security, row.trade_date)
        return previous.close if previous is not None else None

    def _estimated_payment_date(self, ex_date: date) -> date | None:
        """Third trading day after ``ex_date`` on the market calendar.

        This is an estimate, not an exchange-confirmed payment date.  When the
        ``trade_calendar`` relation is absent or has too few future sessions,
        return ``None`` so the ledger keeps the cash as a receivable instead of
        inventing a date.
        """
        try:
            rows = self.connection.execute(
                """SELECT DISTINCT CAST(trade_date AS DATE) FROM trade_calendar
                   WHERE CAST(trade_date AS DATE) > ?
                   ORDER BY 1 LIMIT ?""",
                [ex_date, _ESTIMATED_PAYMENT_TRADING_DAYS],
            ).fetchall()
        except Exception as exc:
            if not self._calendar_failure_reported:
                self._calendar_failure_reported = True
                warnings.warn(
                    "ETF dividend payment dates cannot be estimated because the "
                    f"trade_calendar relation is unavailable ({type(exc).__name__}: {exc}); "
                    "cash will remain a receivable",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return None
        if len(rows) < _ESTIMATED_PAYMENT_TRADING_DAYS:
            return None
        return rows[-1][0]

    def _rows_in_window(self, security: SecurityId | str, start: date, end: date) -> tuple[EtfDailyRow, ...]:
        self._ensure_loaded()
        code = _code(security)
        rows = self._rows_by_code.get(code, ())
        dates = self._dates_by_code.get(code, ())
        begin = bisect_left(dates, start)
        stop = bisect_right(dates, end)
        return rows[begin:stop]

    def _ensure_loaded(self) -> None:
        if self._rows_by_code is not None:
            return
        codes = self.instruments.etf_codes
        grouped: dict[str, list[EtfDailyRow]] = {code: [] for code in codes}
        if codes and self.path.is_file():
            relation = "read_parquet('" + self.path.as_posix().replace("'", "''") + "')"
            placeholders = ",".join("?" for _ in codes)
            try:
                rows = self.connection.execute(
                    f"""SELECT ts_code, CAST(trade_date AS DATE), open, high, low, close,
                        pre_close, vol, amount, adj_factor
                        FROM {relation} WHERE ts_code IN ({placeholders})
                        ORDER BY ts_code, trade_date""",
                    list(codes),
                ).fetchall()
            except Exception as exc:
                # A schema problem in the ETF file (for example a missing
                # pre_close column) disables only the ETF capability.  It must
                # never abort a stock backtest that never asked for ETF data.
                warnings.warn(
                    f"ETF daily data at {self.path} is unusable ({type(exc).__name__}: {exc}); "
                    "continuing with no ETF data",
                    RuntimeWarning,
                    stacklevel=2,
                )
                rows = []
            for code, day, open_, high, low, close, pre_close, vol, amount, adj_factor in rows:
                grouped.setdefault(str(code), []).append(
                    EtfDailyRow(
                        security=SecurityId(str(code)),
                        trade_date=day,
                        open=_float(open_),
                        high=_float(high),
                        low=_float(low),
                        close=_float(close),
                        pre_close=_float_or_none(pre_close),
                        vol=_float_or_none(vol),
                        amount=_float_or_none(amount),
                        adj_factor=_float(adj_factor, default=1.0),
                    )
                )
        self._rows_by_code = {code: tuple(items) for code, items in grouped.items()}
        self._dates_by_code = {
            code: tuple(row.trade_date for row in items)
            for code, items in self._rows_by_code.items()
        }


def _code(security: SecurityId | str) -> str:
    return security.code if isinstance(security, SecurityId) else SecurityId(str(security)).code


def _float(value: Any, default: float = 0.0) -> float:
    return default if value is None else float(value)


def _float_or_none(value: Any) -> float | None:
    """Preserve a NULL source field as ``None``; a real zero stays ``0.0``."""
    return None if value is None else float(value)


def _present_or_zero(value: float | None) -> float:
    return 0.0 if value is None else value


def _round_limit(pre_close: float, ratio: float, tick_size: float) -> float:
    """Apply ``pre_close * (1 + ratio)`` and round to the instrument tick."""
    value = Decimal(str(pre_close)) * (Decimal(1) + Decimal(str(ratio)))
    tick = Decimal(str(tick_size))
    return float(value.quantize(tick, rounding=ROUND_HALF_UP))
