"""Explicit application assembly: config -> data source + account + runner."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from contracts.instruments import InstrumentRegistry
from contracts.models import BacktestResult
from contracts.ports import BrokerPort
from orchestration.config import BacktestConfig
from orchestration.runner import BacktestRunner

DEFAULT_DATA_ROOT = Path("data")


def _instrument_registry(runtime: Mapping[str, Any]) -> InstrumentRegistry:
    value = runtime.get("instruments_path")
    return InstrumentRegistry.load(Path(value)) if value else InstrumentRegistry.load_default()


def _instruments_sha256(runtime: Mapping[str, Any]) -> str | None:
    """Content hash of the instrument-rule table used by a run."""
    value = runtime.get("instruments_path")
    path = Path(value) if value else Path(__file__).resolve().parents[1] / "configs" / "instruments.yaml"
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_broker(config: BacktestConfig, instruments: InstrumentRegistry) -> tuple[BrokerPort, bool]:
    """Build the configured account; a defensive ETF requires the reference account.

    ``HikyuuBroker`` is a pure-stock account and rejects ETF orders.  Rather
    than failing a defensive configuration, switch it to the reference account
    and leave an audit diagnostic.  The switch never affects a stock-only run.
    """
    configured = str(config.runtime.get("broker", "hikyuu") or "hikyuu").lower()
    switched = bool(config.params.defensive_etf) and configured == "hikyuu"
    name = "reference" if switched else configured
    if name == "hikyuu":
        from adapters.hikyuu.runtime import HikyuuBroker

        return HikyuuBroker(config.initial_cash, config.params), switched
    if name == "reference":
        from adapters.reference.broker import ReferenceBroker

        return ReferenceBroker(config.initial_cash, config.params, instruments=instruments), switched
    raise ValueError("runtime.broker must be 'hikyuu' or 'reference'")


def run_backtest(values: Mapping[str, Any] | BacktestConfig) -> BacktestResult:
    """Run personal research without requiring optimization admission documents."""
    runner = build_research_runner(values)
    try:
        return runner.run()
    finally:
        runner.market_data.connection.close()  # type: ignore[attr-defined]


def build_research_runner(values: Mapping[str, Any] | BacktestConfig) -> BacktestRunner:
    """Assemble the same data/account engines for ordinary historical research.

    Input file metadata identifies the run without hashing the entire minute lake.
    No certificate, global quality census, active-pointer promotion or unused
    historical cache is needed. Explicit data paths remain the source of truth.
    """
    import duckdb

    from adapters.duckdb.runtime import DuckDBMarketData, DuckDBMarketDataSources

    config = values if isinstance(values, BacktestConfig) else BacktestConfig.from_mapping(values)
    runtime = dict(config.runtime)
    data_root = Path(runtime.get("data_root", DEFAULT_DATA_ROOT))
    factor_value = runtime.get("factor_run")
    if not factor_value:
        raise ValueError("set runtime.factor_run to the factor directory to use for this run")
    factor_run = Path(factor_value)
    sources = DuckDBMarketDataSources(
        data_root=data_root,
        factor_run=factor_run,
        minute_directory=Path(runtime["minute_directory"]) if runtime.get("minute_directory") else None,
        benchmark_path=Path(runtime["benchmark_path"]) if runtime.get("benchmark_path") else None,
        supplemental_actions=Path(runtime["supplemental_actions"]) if runtime.get("supplemental_actions") else None,
        supplemental_manifest=Path(runtime["supplemental_manifest"]) if runtime.get("supplemental_manifest") else None,
        benchmark_security=config.benchmark or "000905.SH",
        etf_daily_path=Path(runtime["etf_daily_path"]) if runtime.get("etf_daily_path") else None,
    )
    connection = duckdb.connect(":memory:")
    try:
        instruments = _instrument_registry(runtime)
        market = DuckDBMarketData(connection, sources, manifest={"snapshot_id": "research"},
                                  vol_proxy=str(runtime.get("vol_proxy", "cross_sectional")),
                                  instruments=instruments)
        paths = [data_root / "股票数据/行情数据/stock_basic_data.parquet",
                 data_root / "股票数据/行情数据/stock_daily.parquet",
                 data_root / "股票数据/财务数据/分红数据/dividend_events_source.parquet",
                 data_root / "指数数据/sw_l1_daily.parquet"]
        paths.extend(sorted((factor_run / "monthly_factors").rglob("*.parquet")))
        paths.extend(sorted(sources.minute_root.glob("*.parquet")))
        paths.extend(path for path in (sources.benchmark_path, sources.supplemental_actions,
                                       sources.supplemental_manifest) if path is not None)
        if config.params.defensive_etf:
            paths.append(sources.etf_daily_path or data_root / "ETF数据/etf_daily.parquet")
        records = []
        for path in paths:
            record: dict[str, Any] = {"path": str(path.resolve()), "exists": path.is_file()}
            if path.is_file():
                stat = path.stat()
                record.update(size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
            records.append(record)
        horizon_row = connection.execute("SELECT max(trade_date) FROM trade_calendar").fetchone()
        assert horizon_row is not None  # aggregate queries always return a row
        horizon = horizon_row[0] or config.end
        manifest = {
            "format_version": "personal-research-v1", "sources": records,
            "identity_scope": "input_paths_sizes_mtimes_not_full_content_certification",
            "horizon_end": str(horizon), "created_at": datetime.now(UTC).isoformat(),
            "snapshot_id": hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
        }
        market._manifest = manifest
        broker, switched = _build_broker(config, instruments)
        runner = BacktestRunner(market, broker, config)
        runner._snapshot_manifest = manifest  # type: ignore[attr-defined]
        runner._instruments_sha256 = _instruments_sha256(runtime)  # type: ignore[attr-defined]
        if switched:
            runner._record_diagnostic("broker_switched_to_reference", config.start)  # type: ignore[attr-defined]
        return runner
    except Exception:
        connection.close()
        raise
