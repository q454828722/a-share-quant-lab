"""Read-only DuckDB implementation of :class:`contracts.ports.MarketDataPort`."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from math import pi, sqrt
from pathlib import Path
from typing import Any, cast

from adapters.duckdb.etf import EtfDailyData, EtfDataGap, EtfDividendAnomaly, EtfIgnoredFactorChange
from adapters.duckdb.minute_cache import MinuteBarCache
from contracts.features import dispatch_feature
from contracts.instruments import InstrumentRegistry
from contracts.models import (
    Bar,
    CorporateActionEvent,
    CorporateActionKind,
    DailyMarketState,
    DataSnapshotManifest,
    EvidenceStatus,
    FactorSnapshot,
    ReconciliationStatus,
    SecurityId,
)
from warehouse.catalog import (
    DEFAULT_DATA_ROOT,
    build_snapshot,
    load_waived_securities,
    normalize_security_code,
)
from warehouse.curated import CuratedSources, build_curated_views
from warehouse.mart import MartSources, build_mart_views


@dataclass(frozen=True)
class DuckDBMarketDataSources:
    data_root: Path = DEFAULT_DATA_ROOT
    factor_run: Path | None = None
    minute_directory: Path | None = None
    benchmark_path: Path | None = None
    supplemental_actions: Path | None = None
    supplemental_manifest: Path | None = None
    benchmark_security: str = "000905.SH"
    etf_daily_path: Path | None = None

    @property
    def minute_root(self) -> Path:
        return self.minute_directory or self.data_root / "股票数据/行情数据/stock_15min"


def cross_sectional_volatility_window(asof: date, lookback_days: int) -> tuple[int, date]:
    """Lookback length and exclusive start date for cross-sectional volatility."""
    lookback = max(2, int(lookback_days))
    return lookback, asof - timedelta(days=lookback * 3 + 30)


# (trade_date, ts_code) 唯一是当前数据的假设，查询本身不强制。
# 无序 avg 合并部分和的顺序随执行变化，日均值的末位可能变化。
# 排序键用 ts_code, close, pre_close：即使同日同代码出现重复行，顺序仍然确定。
def cross_sectional_daily_mad_sql(parquet_path: str) -> str:
    """Daily mean absolute return shared by production and the determinism tests."""
    return (
        "SELECT trade_date, avg(abs(close / NULLIF(pre_close, 0) - 1.0) "
        "ORDER BY ts_code, close, pre_close) AS mad "
        "FROM read_parquet('" + parquet_path + "') "
        "WHERE trade_date > ? AND trade_date < ? AND pre_close > 0 "
        "GROUP BY trade_date ORDER BY trade_date"
    )


class DuckDBMarketData:
    """A small, cached adapter over temporary warehouse views.

    Minute data is intentionally never globbed into a view: each ``bars`` call
    opens only the explicitly requested security files, avoiding a 73GB scan in
    optimisation trials.
    """

    def __init__(
        self,
        connection: Any,
        sources: DuckDBMarketDataSources | None = None,
        *,
        curated_sources: CuratedSources | None = None,
        mart_sources: MartSources | None = None,
        manifest: Mapping[str, Any] | None = None,
        build_views: bool = True,
        vol_proxy: str = "cross_sectional",
        instruments: InstrumentRegistry | None = None,
    ) -> None:
        self.connection = connection
        self.sources = sources or DuckDBMarketDataSources()
        self.instruments = instruments or InstrumentRegistry.load_default()
        self._etf_daily: EtfDailyData | None = None
        self._etf_dividends: tuple[tuple[CorporateActionEvent, ...], tuple[EtfDividendAnomaly, ...]] | None = None
        self._state_cache: dict[tuple[date, tuple[str, ...]], Mapping[SecurityId, DailyMarketState]] = {}
        self._factor_cache: dict[date, tuple[FactorSnapshot, ...]] = {}
        self._industry_cache: dict[date, Mapping[str, str]] = {}
        self._delisting_cache: dict[str, date | None] = {}
        self._corporate_actions_by_day: dict[date, tuple[CorporateActionEvent, ...]] | None = None
        self._minute_files: dict[str, Path] | None = None
        self._minute_cache = MinuteBarCache(connection, _minute_select)
        self._state_rows: OrderedDict[tuple[str, ...], tuple[date, date, dict[date, list[tuple[Any, ...]]]]] = OrderedDict()
        self._state_range_usable: bool | None = None
        self._manifest = dict(manifest) if manifest is not None else None
        # Volatility proxy: "cross_sectional" = average |daily return| across all
        # stocks (project default); "index" = 000905.SH daily-return std * sqrt(252)
        # (PTrade benchmark-index 口径, for cross-platform comparison runs).
        self.vol_proxy = str(vol_proxy or "cross_sectional").strip().lower()
        if self.vol_proxy not in {"cross_sectional", "index"}:
            raise ValueError("vol_proxy must be 'cross_sectional' or 'index'")
        if build_views:
            build_curated_views(
                connection,
                curated_sources
                or CuratedSources(
                    self.sources.data_root / "股票数据/行情数据/stock_basic_data.parquet",
                    self.sources.data_root / "股票数据/行情数据/stock_daily.parquet",
                    self.sources.data_root / "股票数据/财务数据/分红数据/dividend_events_source.parquet",
                    supplemental_actions=self.sources.supplemental_actions,
                    supplemental_manifest=self.sources.supplemental_manifest,
                ),
            )
            build_mart_views(connection, mart_sources or (MartSources(self.sources.factor_run) if self.sources.factor_run else None))
        self._install_benchmark_view()
        self._daily_market_has_adv20 = self._view_has_column("daily_market", "adv20")
        self._has_execution_bar_cache = self._relation_exists("execution_bar_cache")

    def feature(self, name: str, asof: date, securities: Sequence[SecurityId] | None = None, **options: Any) -> Any:
        """Generic feature access: forwards to the existing method registered under ``name``."""
        return dispatch_feature(self, name, asof, securities, options)

    def trading_days(self, start: date, end: date) -> Sequence[date]:
        return [row[0] for row in self.connection.execute(
            "SELECT trade_date FROM trade_calendar WHERE trade_date BETWEEN ? AND ? ORDER BY trade_date", [start, end]
        ).fetchall()]

    def previous_trading_day(self, value: date) -> date:
        row = self.connection.execute("SELECT max(trade_date) FROM trade_calendar WHERE trade_date < ?", [value]).fetchone()
        if row is None or row[0] is None:
            raise ValueError(f"no previous trading day before {value}")
        return cast(date, row[0])

    def factor_snapshot(self, asof: date) -> Sequence[FactorSnapshot]:
        cached = self._factor_cache.get(asof)
        if cached is not None:
            return cached
        rows, names = self._query_named("SELECT * FROM factor_monthly_pit WHERE CAST(asof_date AS DATE) = ?", [asof])
        result: list[FactorSnapshot] = []
        for row in rows:
            value = dict(zip(names, row, strict=False))
            code = _first(value, "security_id", "ts_code", "code", "symbol")
            if code is None:
                raise ValueError("factor mart row has no security identifier")
            signal = _as_date(value.get("signal_date"))
            row_asof = _as_date(value.get("asof_date"))
            if signal <= row_asof:
                raise ValueError(f"factor mart violates signal_date > asof_date for {code}")
            for key, item in value.items():
                lowered = key.lower()
                if key != "asof_date" and ("ann_date" in lowered or "announce_date" in lowered or "announcement_date" in lowered):
                    if item is not None and _as_date(item) > row_asof:
                        raise ValueError(f"factor mart uses future announcement {key} for {code}")
            identity = {"security_id", "ts_code", "code", "symbol", "signal_date", "asof_date"}
            result.append(FactorSnapshot(SecurityId(normalize_security_code(str(code))), signal, row_asof,
                                         {key: item for key, item in value.items() if key.lower() not in identity}))
        frozen = tuple(result)
        self._factor_cache[asof] = frozen
        return frozen

    def bars(self, securities: Sequence[SecurityId], start: datetime, end: datetime, frequency: str) -> Sequence[Bar]:
        """Point-in-time bars; ETF daily rows are exposed through timestamped views.

        ETF view/timestamp rules live in ``adapters.duckdb.etf``: before 09:30
        there is no same-day bar, an intraday request exposes only the day's
        open, and a request at/after 15:00 exposes the complete daily bar.
        """
        etf_securities = [security for security in securities if self.instruments.is_etf(security)]
        stock_securities = [security for security in securities if not self.instruments.is_etf(security)]
        # Stocks still require the intraday feed.  An ETF-only request may use
        # any frequency label because the synthetic bar is daily by construction.
        if frequency not in {"15m", "15min", "15-minute"} and (not securities or stock_securities):
            raise ValueError(f"only 15-minute source data is available, got {frequency!r}")
        output: list[Bar] = []
        if etf_securities:
            etf_data = self._etf_data()
            for security in etf_securities:
                output.extend(etf_data.bars(security, start, end))
        for security in stock_securities:
            path = self._minute_path(security)
            if path is None:
                continue
            for stamp, values in self._minute_cache.window(path, start, end):
                output.append(Bar(security, stamp, *values))
        return sorted(output, key=lambda bar: (bar.timestamp, bar.security.code))

    def daily_market_state(self, securities: Sequence[SecurityId], value: date) -> Mapping[SecurityId, DailyMarketState]:
        key = (value, tuple(sorted(item.code for item in securities)))
        if key in self._state_cache:
            return self._state_cache[key]
        codes = [item.code for item in securities]
        if not codes:
            return {}
        etf_codes = [code for code in codes if self.instruments.is_etf(code)]
        stock_codes = [code for code in codes if code not in etf_codes]
        states: dict[SecurityId, DailyMarketState] = {}
        if stock_codes and (self._daily_market_has_adv20 or not self._state_range_applies(value)):
            placeholders = ",".join("?" for _ in stock_codes)
            if self._daily_market_has_adv20:
                sql = f"""SELECT security_id, paused, is_st, up_limit_cny, down_limit_cny, adv20
                     FROM daily_market WHERE security_id IN ({placeholders}) AND trade_date = ?"""
            else:
                sql = _rolling_state_sql(placeholders, "r.paused", "r.trade_date = ?")
            for code, paused, st, upper, lower, adv in self.connection.execute(sql, [*stock_codes, value]).fetchall():
                security = SecurityId(str(code))
                states[security] = DailyMarketState(security, value, bool(paused), bool(st), _float_or_none(upper), _float_or_none(lower), _float_or_none(adv))
        elif stock_codes:
            for code, paused, st, upper, lower, adv in self._cached_state_rows(stock_codes, value):
                security = SecurityId(str(code))
                states[security] = DailyMarketState(security, value, bool(paused), bool(st), _float_or_none(upper), _float_or_none(lower), _float_or_none(adv))
        if etf_codes:
            etf_data = self._etf_data()
            for code in etf_codes:
                security = SecurityId(code)
                states[security] = etf_data.market_state(security, value)
        self._state_cache[key] = states
        return states

    def _state_range_applies(self, value: date) -> bool:
        """Whether the date-range cache reproduces the one-day query for ``value``.

        It matches fetched ``trade_date`` values against ``value`` as dict keys,
        which is only the SQL ``trade_date = ?`` for a plain DATE column and a
        plain ``date`` argument; anything else keeps the per-day query.
        """
        if self._state_range_usable is None:
            try:
                described = self.connection.execute("DESCRIBE SELECT trade_date FROM daily_market").fetchall()
                self._state_range_usable = len(described) == 1 and str(described[0][1]).upper() == "DATE"
            except Exception:
                self._state_range_usable = False
        return self._state_range_usable and type(value) is date

    def _cached_state_rows(self, codes: Sequence[str], value: date) -> list[tuple[Any, ...]]:
        """Rows of the rolling-adv20 query for ``value``, fetched one date range at a time.

        The cache is keyed by the requested *set* of securities, not by
        security: DuckDB's windowed ``avg`` can differ in the last bit for the
        same (security, date) depending on which other securities share the
        query, so a row is only reused for the exact set it was computed with.
        For one set, the range query differs from the former one-day query
        only in the outer date filter (see ``_rolling_state_sql``).
        """
        cache = self._state_rows
        key = tuple(sorted(set(codes)))
        entry = cache.get(key)
        if entry is None or not entry[0] <= value <= entry[1]:
            upper = value + timedelta(days=min(STATE_CACHE_DAYS, (date.max - value).days))
            by_day: dict[date, list[tuple[Any, ...]]] = {}
            sql = _rolling_state_sql(",".join("?" for _ in codes), "r.trade_date, r.paused", "r.trade_date BETWEEN ? AND ?")
            for code, day, *row in self.connection.execute(sql, [*codes, value, upper]).fetchall():
                by_day.setdefault(day, []).append((code, *row))
            entry = cache[key] = (value, upper, by_day)
            while len(cache) > STATE_CACHE_SETS:
                cache.popitem(last=False)
        cache.move_to_end(key)
        return entry[2].get(value, [])

    def corporate_actions(self, value: date) -> Sequence[CorporateActionEvent]:
        """Stock corporate actions effective on ``value``.

        This is the original stock-only query, byte-for-byte unchanged from the
        pre-ETF implementation.  ETF events are exposed separately through
        :meth:`etf_corporate_actions`; they are never mixed into this default
        return value.
        """
        if self._corporate_actions_by_day is None:
            tax_base = "taxable_stock_per_share" if self._view_has_column("corporate_actions", "taxable_stock_per_share") else "NULL::DOUBLE"
            cursor = self.connection.execute(f"""SELECT security_id, ex_date, market_effective_date, cash_per_share, bonus_ratio, transfer_ratio,
          available_date, source, action_id, action_kind, announcement_date, record_date, payment_date,
          rights_ratio, rights_price, subscription_start, subscription_end, listing_date, split_ratio,
          successor_security, source_url, source_sha256, evidence_status, reconciliation_status,
          (SELECT min(c.trade_date) FROM trade_calendar c WHERE c.trade_date >= corporate_actions.ex_date) accounting_date,
          {tax_base} AS taxable_stock_per_share
          FROM corporate_actions
          WHERE available_date <= market_effective_date
          ORDER BY market_effective_date, security_id, action_id""")
            rows, names = cursor.fetchall(), [item[0] for item in cursor.description]
            grouped: dict[date, list[CorporateActionEvent]] = {}
            for row in rows:
                item = dict(zip(names, row, strict=False))
                event = _corporate_action_from_item(item)
                effective = event.entitlement_session
                if effective is not None:
                    grouped.setdefault(effective, []).append(event)
            self._corporate_actions_by_day = {
                day: tuple(events) for day, events in grouped.items()
            }
        return self._corporate_actions_by_day.get(value, ())

    def etf_corporate_actions(
        self, day: date, securities: Sequence[SecurityId]
    ) -> Sequence[CorporateActionEvent]:
        """ETF corporate actions on ``day`` for the requested ETF securities.

        Only codes registered as ETFs in ``securities`` are considered; stocks
        and unregistered codes are ignored.  This method has no caller in the
        current stage: ``corporate_actions`` stays stock-only so that existing
        stock runs and their artefacts are unchanged.
        """
        codes = {
            security.code
            for security in securities
            if self.instruments.is_etf(security)
        }
        if not codes:
            return ()
        events, _anomalies = self.etf_dividend_events()
        return tuple(
            event
            for event in events
            if event.entitlement_session == day and event.security.code in codes
        )

    def execution_bars_at(
        self, securities: Sequence[SecurityId], value: date, cutoff: time
    ) -> Sequence[Bar]:
        """Return the point-in-time execution bar(s) at ``cutoff``.

        Stocks keep the pre-aggregated cache path.  ETF bars are synthetic and
        timestamped exactly at ``datetime.combine(value, cutoff)`` so that
        ``bars_at``'s exact-time selection and ``check_fill``'s timestamp
        equality check both succeed.  For ETFs the view depends on ``cutoff``:
        before 09:30 there is no bar, an intraday cutoff exposes only the day's
        open, and a cutoff at/after 15:00 returns the full daily bar.
        """
        etf_securities = [security for security in securities if self.instruments.is_etf(security)]
        stock_securities = [security for security in securities if not self.instruments.is_etf(security)]
        if not etf_securities:
            return self._stock_execution_bars_at(securities, value, cutoff)
        etf_data = self._etf_data()
        output: list[Bar] = []
        for security in etf_securities:
            bar = etf_data.bar_at(security, value, cutoff)
            if bar is not None:
                output.append(bar)
        if stock_securities:
            output.extend(self._stock_execution_bars_at(stock_securities, value, cutoff))
        return tuple(sorted(output, key=lambda bar: (bar.timestamp, bar.security.code)))

    def _stock_execution_bars_at(
        self, securities: Sequence[SecurityId], value: date, cutoff: time
    ) -> Sequence[Bar]:
        """Stock-only path; kept byte-for-byte compatible with the former method."""
        if not self._has_execution_bar_cache or not securities:
            return self.bars(
                securities,
                datetime.combine(value, time(9, 30)),
                datetime.combine(value, cutoff),
                "15m",
            )
        codes = [security.code for security in securities]
        placeholders = ",".join("?" for _ in codes)
        rows = self.connection.execute(
            f"""SELECT security_id, timestamp, open, high, low, close, volume, amount, adj_factor
            FROM execution_bar_cache
            WHERE security_id IN ({placeholders}) AND trade_date = ? AND cutoff_time = ?
            ORDER BY security_id""",
            [*codes, value, cutoff],
        ).fetchall()
        return tuple(
            Bar(SecurityId(str(row[0])), _as_datetime(row[1]), *[float(item or 0.0) for item in row[2:]])
            for row in rows
        )

    def closing_bars(self, securities: Sequence[SecurityId], value: date) -> Sequence[Bar]:
        """Return one pre-aggregated closing bar per security."""
        return self.execution_bars_at(securities, value, time(23, 59, 59))

    def benchmark_prices(self, start: date, end: date) -> Sequence[Mapping[str, object]]:
        rows, names = self._query_named(
            "SELECT * FROM benchmark_prices WHERE trade_date BETWEEN ? AND ? ORDER BY trade_date",
            [start, end],
        )
        return [dict(zip(names, row, strict=False)) for row in rows]

    def market_volatility(self, asof: date, lookback_days: int = 20) -> float | None:
        """Point-in-time market volatility proxy.

        ``cross_sectional`` (default): average absolute daily return across all
        listed stocks for each of the last ``lookback_days`` trading sessions
        strictly before ``asof``, then annualises the mean of those daily
        averages (``mean_abs * sqrt(pi/2) * sqrt(252)``). This is a market
        stress proxy, not a portfolio volatility estimate.

        ``index`` (PTrade 口径): sample standard deviation of the configured
        benchmark's last ``lookback_days`` daily returns, the latest close
        being the one on ``asof`` itself (inclusive), annualised as
        ``std * sqrt(252)``.
        """
        if self.vol_proxy == "index":
            return self._index_market_volatility(asof, lookback_days)
        lookback, start = cross_sectional_volatility_window(asof, lookback_days)
        parquet_path = self.sources.data_root.as_posix() + "/股票数据/行情数据/stock_daily.parquet"
        rows, _names = self._query_named(
            cross_sectional_daily_mad_sql(parquet_path),
            [start, asof],
        )
        daily: list[float] = [float(row[1]) for row in rows if row[1] is not None]
        if len(daily) < lookback:
            return None
        daily = daily[-lookback:]
        mean_abs = sum(daily) / len(daily)
        return float(mean_abs * sqrt(pi / 2) * sqrt(252))

    def _index_market_volatility(self, asof: date, lookback_days: int = 20) -> float | None:
        """PTrade 口径：基准指数日收益的样本标准差 * sqrt(252)。

        序列取自 ``benchmark_prices`` 视图，即 ``runtime.benchmark_path`` 指向的那条
        基准（现有配置是 000905.SH，但这里不按代码过滤）。窗口是截至 ``asof`` 当日
        （含当日）的最近 ``lookback_days + 1`` 个收盘价，不足则返回 None。定仓时传入的
        ``asof`` 是信号日（执行日的前一交易日），含当日不构成未来数据。
        """
        lookback = max(2, int(lookback_days))
        start = asof - timedelta(days=lookback * 3 + 30)
        rows, _names = self._query_named(
            "SELECT close FROM benchmark_prices "
            "WHERE trade_date > ? AND trade_date <= ? AND close > 0 "
            "ORDER BY trade_date DESC LIMIT " + str(int(lookback) + 1),
            [start, asof],
        )
        closes = [float(row[0]) for row in rows if row[0] is not None]
        if len(closes) < lookback + 1:
            return None
        closes = closes[: int(lookback) + 1]
        returns = [closes[i - 1] / closes[i] - 1.0 for i in range(1, len(closes)) if closes[i] > 0]
        if len(returns) < 5:
            return None
        mean = sum(returns) / len(returns)
        variance = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
        return float((variance ** 0.5) * (252.0 ** 0.5))

    def market_trend_prices(self, asof: date, lookback_days: int = 60) -> Sequence[tuple[date, float]]:
        """Point-in-time benchmark series, never average nominal stock prices.

        Returns (trade_date, average close across listed stocks) for the most
        recent ``lookback_days`` sessions strictly before ``asof``.  This is a
        PIT-equivalent of the volatility proxy: only observable prices before
        the signal date are used (no future leak).
        """
        lookback = max(2, int(lookback_days))
        start = asof - timedelta(days=lookback * 3 + 30)
        rows, _names = self._query_named(
            "SELECT trade_date, close FROM benchmark_prices "
            "WHERE trade_date > ? AND trade_date <= ? AND close > 0 ORDER BY trade_date",
            [start, asof],
        )
        result = []
        for row in rows:
            if row[1] is None:
                continue
            try:
                result.append((datetime.combine(row[0], time()) if isinstance(row[0], datetime) else row[0], float(row[1])))
            except Exception:
                continue
        return result[-lookback:]

    def momentums(self, securities: Sequence[SecurityId], asof: date, lookback_days: int) -> Mapping[str, float]:
        """PIT momentum: adjusted close return over the trailing ``lookback_days``
        trading sessions ending at the latest session at or before ``asof``.

        Returns {ts_code: return} for each requested security with enough
        history.  Only prices observable at or before ``asof`` are used (no
        future leak).
        """
        if not securities or int(lookback_days) <= 0:
            return {}
        codes = list(dict.fromkeys(s.code for s in securities))
        lookback = int(lookback_days)
        start = asof - timedelta(days=lookback * 3 + 30)
        placeholders = ",".join("?" for _ in codes)
        rows, _names = self._query_named(
            "SELECT ts_code, trade_date, close * adj_factor AS adj_close "
            "FROM read_parquet('" + self.sources.data_root.as_posix() + "/股票数据/行情数据/stock_daily.parquet') "
            "WHERE ts_code IN (" + placeholders + ") AND trade_date > ? AND trade_date <= ? AND adj_factor > 0 "
            "ORDER BY ts_code, trade_date",
            codes + [start, asof],
        )
        series: dict[str, list[tuple[datetime, float]]] = {}
        for code, day, adj in rows:
            if adj is None or adj <= 0:
                continue
            day = day if isinstance(day, datetime) else datetime.combine(day, time())
            series.setdefault(code, []).append((day, float(adj)))
        result: dict[str, float] = {}
        for code, pts in series.items():
            if len(pts) < 2:
                continue
            pts = pts[- (lookback * 4 + 20):]  # bound memory
            end_price = pts[-1][1]
            # 找 lookback_days 个交易日前的价格（严格在 end_day 之前）
            target_idx = len(pts) - 1 - lookback
            if target_idx < 0:
                continue
            start_price = pts[target_idx][1]
            if start_price > 0:
                result[code] = end_price / start_price - 1.0
        return result

    def adjusted_closes(self, securities: Sequence[SecurityId], asof: date,
                        sessions: int) -> Mapping[str, Mapping[date, float]]:
        """复权收盘 close*adj_factor，asof 当日及以前（PIT），供组合事前波动率使用。"""
        codes = sorted({item.code for item in securities})
        if not codes:
            return {}
        start = asof - timedelta(days=int(sessions * 2) + 30)
        path = (self.sources.data_root / "股票数据/行情数据/stock_daily.parquet").as_posix().replace("'", "''")
        marks = ",".join("?" for _ in codes)
        rows = self.connection.execute(
            f"SELECT ts_code, CAST(trade_date AS DATE), close * adj_factor FROM read_parquet('{path}') "
            f"WHERE ts_code IN ({marks}) AND trade_date > ? AND trade_date <= ? AND close > 0 AND adj_factor > 0",
            [*codes, start, asof],
        ).fetchall()
        out: dict[str, dict[date, float]] = {}
        for code, day, value in rows:
            out.setdefault(str(code), {})[_as_date(day)] = float(value)
        return out

    def etf_adjusted_prices(self, code: str) -> Mapping[date, tuple[float, float]]:
        """ETF 复权开盘/收盘 (open*adj, close*adj)，按交易日。"""
        cache = getattr(self, "_etf_price_cache", None)
        if cache is None:
            cache = self._etf_price_cache = {}
        if code not in cache:
            source = self.sources.etf_daily_path or self.sources.data_root / "ETF数据/etf_daily.parquet"
            path = Path(source).as_posix().replace("'", "''")
            rows = self.connection.execute(
                f"SELECT CAST(trade_date AS DATE), open * adj_factor, close * adj_factor FROM read_parquet('{path}') "
                "WHERE ts_code = ? AND open > 0 AND close > 0 AND adj_factor > 0 ORDER BY 1", [code]).fetchall()
            cache[code] = {_as_date(d): (float(o), float(c)) for d, o, c in rows}
        return cache[code]

    def etf_dividend_events(
        self,
    ) -> tuple[tuple[CorporateActionEvent, ...], tuple[EtfDividendAnomaly, ...]]:
        """Inferred ETF cash dividends/splits and the rejected-factor-change anomaly list."""
        if self._etf_dividends is None:
            self._etf_dividends = self._etf_data().dividend_events()
        return self._etf_dividends

    def etf_dividend_anomalies(self) -> Sequence[EtfDividendAnomaly]:
        return self.etf_dividend_events()[1]

    def etf_ignored_factor_changes(self) -> Sequence[EtfIgnoredFactorChange]:
        """Factor changes with non-positive D1; audit only, never events."""
        self.etf_dividend_events()
        return self._etf_data().ignored_factor_changes()

    def etf_data_gaps(
        self, codes: Sequence[str | SecurityId] | None = None
    ) -> Sequence[EtfDataGap]:
        """Read-only forward of :meth:`EtfDailyData.etf_data_gaps`.

        Lists ETF daily rows whose nullable source fields are NULL so the runner
        can record diagnostics through ``getattr(market_data, "etf_data_gaps")``
        without this adapter becoming a pre-run gate.
        """
        return self._etf_data().etf_data_gaps(codes)

    def industry_map(self, asof: date) -> Mapping[str, str]:
        """SW L1 industry membership as of ``asof`` (point-in-time, no future leak).

        Uses the most recent SW L1 constituent snapshot at or before ``asof``.
        Returns a mapping from security code (``600000.SH``) to industry name.
        """
        cached = self._industry_cache.get(asof)
        if cached is not None:
            return cached
        path = self.sources.data_root.as_posix() + "/指数数据/sw_l1_daily.parquet"
        rows, _names = self._query_named(
            "SELECT ts_code, name, con_codes FROM read_parquet('" + path + "') "
            "WHERE trade_date = (SELECT max(trade_date) FROM read_parquet('" + path + "') "
            "WHERE trade_date <= ?)",
            [asof],
        )
        result: dict[str, str] = {}
        for row in rows:
            industry = str(row[1])
            codes = row[2]
            if codes is None:
                continue
            for code in codes:
                if code:
                    result[str(code)] = industry
        self._industry_cache[asof] = result
        return result

    def delisting_dates(
        self, securities: Sequence[SecurityId]
    ) -> Mapping[SecurityId, date]:
        """Return explicit historical delisting dates for requested securities."""
        missing = [item.code for item in securities if item.code not in self._delisting_cache]
        if missing:
            placeholders = ",".join("?" for _ in missing)
            path = self.sources.data_root / "股票数据/行情数据/stock_basic_data.parquet"
            relation = "read_parquet('" + str(path).replace("'", "''") + "')"
            rows = self.connection.execute(
                f"SELECT ts_code, TRY_CAST(delist_date AS DATE) FROM {relation} "
                f"WHERE ts_code IN ({placeholders})",
                missing,
            ).fetchall()
            found = {str(code): value for code, value in rows}
            for code in missing:
                self._delisting_cache[code] = found.get(code)
        return {
            security: value
            for security in securities
            if (value := self._delisting_cache.get(security.code)) is not None
        }

    def snapshot_manifest(self) -> DataSnapshotManifest:
        payload = self._manifest or build_snapshot(
            self.sources.data_root,
            self.sources.factor_run.parent if self.sources.factor_run else Path("data/factor_runs"),
            supplemental_manifest=self.sources.supplemental_manifest,
        )
        created = payload.get("created_at")
        return DataSnapshotManifest(str(payload["snapshot_id"]), datetime.fromisoformat(str(created).replace("Z", "+00:00")),
                                    tuple(payload.get("sources", ())), _as_date(payload.get("horizon_end", "2026-07-24")))

    def require_formal_quality(self, as_of: date, securities: Sequence[SecurityId], *, formal_research: bool = False) -> None:
        """Block a selected-name run, or globally block formal research."""
        from warehouse.curated import quality_gate, require_formal_backtest

        # Explicit policy waiver: securities outside the strategy universe
        # (delisted names, Beijing Stock Exchange) are still detected and
        # reported under ``waived_adjustments`` but excluded from blocking.
        # The waiver list is the audit-visible manifest under the supplemental
        # manifests directory; a missing file means no waiver (strict mode).
        waived: tuple[str, ...] = ()
        waiver_path = self.sources.supplemental_manifest.parent / "waived-securities-v1.json" if self.sources.supplemental_manifest else None
        if waiver_path is not None and waiver_path.is_file():
            waived = load_waived_securities(waiver_path)
        report = quality_gate(
            self.connection,
            as_of_date=as_of,
            held_or_selected=(security.code for security in securities),
            waived_securities=waived,
        )
        require_formal_backtest(report, formal_research=formal_research)

    def _install_benchmark_view(self) -> None:
        path = self.sources.benchmark_path
        if path is None:
            return
        if not path.is_file():
            raise FileNotFoundError(f"benchmark source does not exist: {path}")
        relation = "read_parquet('" + str(path).replace("'", "''") + "')"
        columns = self._columns(relation)
        day = _required(columns, "trade_date", "date", "trading_date")
        close = _required(columns, "close")
        code = _optional(columns, "ts_code", "security_id", "code", "symbol")
        code_sql = f"CAST({_ident(code)} AS VARCHAR)" if code is not None else "'000905.SH'"
        self.connection.execute(
            f"CREATE OR REPLACE TEMP VIEW benchmark_prices AS "
            f"SELECT TRY_CAST({_ident(day)} AS DATE) trade_date, {code_sql} ts_code, "
            f"TRY_CAST({_ident(close)} AS DOUBLE) AS \"close\" FROM {relation} "
            f"WHERE TRY_CAST({_ident(day)} AS DATE) IS NOT NULL "
            f"AND TRY_CAST({_ident(close)} AS DOUBLE) > 0 "
            f"AND ({code_sql} = '{self.sources.benchmark_security.replace(chr(39), chr(39) * 2)}')"
        )

    def _etf_data(self) -> EtfDailyData:
        if self._etf_daily is None:
            path = self.sources.etf_daily_path or self.sources.data_root / "ETF数据/etf_daily.parquet"
            self._etf_daily = EtfDailyData(self.connection, path, self.instruments)
        return self._etf_daily

    def _minute_path(self, security: SecurityId) -> Path | None:
        if self._minute_files is None:
            root = self.sources.minute_root
            self._minute_files = {normalize_security_code(path.stem): path for path in root.glob("*.parquet")} if root.is_dir() else {}
        return self._minute_files.get(security.code)

    def _columns(self, relation: str) -> Mapping[str, str]:
        return {str(row[0]).lower(): str(row[0]) for row in self.connection.execute(f"DESCRIBE SELECT * FROM {relation}").fetchall()}

    def _relation_exists(self, name: str) -> bool:
        row = self.connection.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name = ?",
            [name],
        ).fetchone()
        return bool(row and row[0])

    def _view_has_column(self, relation: str, column: str) -> bool:
        try:
            return column.lower() in self._columns(relation)
        except Exception:
            return False

    def _query_named(self, sql: str, parameters: Sequence[Any]) -> tuple[list[tuple[Any, ...]], list[str]]:
        cursor = self.connection.execute(sql, parameters)
        return cursor.fetchall(), [item[0] for item in cursor.description]


DuckDBMarketDataPort = DuckDBMarketData
DuckDBMarketDataAdapter = DuckDBMarketData


STATE_CACHE_DAYS = 400  # calendar days of daily state fetched per security set at a time
STATE_CACHE_SETS = 8  # most recently used security sets kept in memory


def _minute_select(columns: Mapping[str, str]) -> tuple[str, str]:
    """Timestamp column and select list of the per-security minute query."""
    timestamp = _required(columns, "datetime", "timestamp", "trade_time", "time")
    # Per-security intraday files are already normalized to shares and CNY.
    # Only the consolidated Tushare-style daily table uses lots/thousand-CNY.
    return timestamp, f"""{_ident(timestamp)}, {_number(columns, 'open')}, {_number(columns, 'high')},
                {_number(columns, 'low')}, {_number(columns, 'close')}, {_number(columns, 'volume', 'vol')},
                {_number(columns, 'amount', 'money', 'turnover')}, COALESCE({_optional_number(columns, 'adj_factor', 'adjust_factor')}, 1.0)"""


def _rolling_state_sql(placeholders: str, leading: str, date_filter: str) -> str:
    """Daily state with adv20 over each requested security's *full* history.

    ``requested`` deliberately has no date condition: the window partition and
    frame must not depend on which dates the caller finally keeps.
    """
    return f"""WITH requested AS (SELECT * FROM daily_market WHERE security_id IN ({placeholders})),
             rolling AS (
                 SELECT security_id, trade_date,
                        -- The execution-day amount is only complete after the
                        -- close.  Capacity must use completed sessions strictly
                        -- before the order date, never CURRENT ROW.
                        avg(amount_cny) OVER (
                            PARTITION BY security_id ORDER BY trade_date
                            ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING
                        ) adv20
                 FROM requested
             )
             SELECT r.security_id, {leading}, r.is_st, r.up_limit_cny, r.down_limit_cny, x.adv20
             FROM requested r LEFT JOIN rolling x USING (security_id, trade_date) WHERE {date_filter}"""


def _corporate_action_from_item(item: Mapping[str, Any]) -> CorporateActionEvent:
    kinds = _action_kinds(item.get("action_kind"))
    evidence = _enum_or(EvidenceStatus, item.get("evidence_status"), EvidenceStatus.MISSING)
    raw_reconciliation = str(item.get("reconciliation_status") or "").lower()
    reconciliation = (
        ReconciliationStatus.EXACT
        if raw_reconciliation == "legacy"
        else _enum_or(ReconciliationStatus, raw_reconciliation, ReconciliationStatus.FAILED)
    )
    return CorporateActionEvent(
        security=SecurityId(str(item["security_id"])),
        ex_date=_as_date(item["ex_date"]),
        market_effective_date=_as_optional_date(item.get("market_effective_date")),
        accounting_date=_as_optional_date(item.get("accounting_date")),
        cash_per_share=float(item.get("cash_per_share") or 0),
        taxable_stock_per_share=_float_or_none(item.get("taxable_stock_per_share")),
        bonus_ratio=float(item.get("bonus_ratio") or 0),
        transfer_ratio=float(item.get("transfer_ratio") or 0),
        resolved=reconciliation
        in {ReconciliationStatus.EXACT, ReconciliationStatus.ROUNDING_BOUND},
        source=str(item.get("source") or ""),
        action_id=str(item.get("action_id") or ""),
        kinds=kinds,
        available_date=_as_optional_date(item.get("available_date")),
        announcement_date=_as_optional_date(item.get("announcement_date")),
        record_date=_as_optional_date(item.get("record_date")),
        payment_date=_as_optional_date(item.get("payment_date")),
        rights_ratio=float(item.get("rights_ratio") or 0),
        rights_price=float(item.get("rights_price") or 0),
        subscription_start=_as_optional_date(item.get("subscription_start")),
        subscription_end=_as_optional_date(item.get("subscription_end")),
        listing_date=_as_optional_date(item.get("listing_date")),
        split_ratio=float(item.get("split_ratio") or 0),
        successor_security=(
            SecurityId(str(item["successor_security"]))
            if item.get("successor_security")
            else None
        ),
        source_url=str(item.get("source_url") or ""),
        source_sha256=str(item.get("source_sha256") or ""),
        evidence_status=evidence,
        reconciliation_status=reconciliation,
    )


def _ident(value: str) -> str: return '"' + value.replace('"', '""') + '"'
def _optional(columns: Mapping[str, str], *names: str) -> str | None:
    return next((columns[name] for name in names if name in columns), None)
def _required(columns: Mapping[str, str], *names: str) -> str:
    value = next((columns[name] for name in names if name in columns), None)
    if value is None: raise ValueError("schema missing one of: " + ", ".join(names))
    return value
def _number(columns: Mapping[str, str], *names: str) -> str: return f"TRY_CAST({_ident(_required(columns, *names))} AS DOUBLE)"
def _optional_number(columns: Mapping[str, str], *names: str) -> str:
    value = next((columns[name] for name in names if name in columns), None)
    return "NULL" if value is None else f"TRY_CAST({_ident(value)} AS DOUBLE)"
def _first(values: Mapping[str, Any], *names: str) -> Any: return next((values[name] for name in names if name in values), None)
def _as_date(value: Any) -> date:
    if isinstance(value, datetime): return value.date()
    if isinstance(value, date): return value
    return date.fromisoformat(str(value)[:10])
def _as_optional_date(value: Any) -> date | None:
    return None if value is None else _as_date(value)
def _as_datetime(value: Any) -> datetime:
    if isinstance(value, datetime): return value
    if isinstance(value, date): return datetime.combine(value, time())
    return datetime.fromisoformat(str(value))
def _float_or_none(value: Any) -> float | None: return None if value is None else float(value)
def _action_kinds(value: Any) -> frozenset[CorporateActionKind]:
    if value is None: return frozenset()
    parts = str(value).replace(",", "|").split("|")
    return frozenset(kind for part in parts if part.strip() and (kind := _enum_or(CorporateActionKind, part.strip(), None)) is not None)
def _enum_or(enum_type: Any, value: Any, default: Any) -> Any:
    try: return enum_type(str(value).lower())
    except (TypeError, ValueError): return default
