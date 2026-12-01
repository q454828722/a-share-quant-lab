from datetime import date, datetime, time
from pathlib import Path

import duckdb
import pytest

from adapters.duckdb.runtime import DuckDBMarketData, DuckDBMarketDataSources
from contracts.models import SecurityId
from contracts.runtime import validate_runtime


def test_runtime_can_relax_exact_python_for_development(tmp_path: Path) -> None:
    data = tmp_path / "data"
    factors = tmp_path / "factors"
    data.mkdir()
    factors.mkdir()
    result = validate_runtime(data, factors, require_python312=False)
    assert result.details["data_root"] == str(data)


def test_daily_adv_excludes_execution_day_amount() -> None:
    connection = duckdb.connect()
    connection.execute("""
        CREATE TABLE daily_market (
            security_id VARCHAR, trade_date DATE, paused BOOLEAN, is_st BOOLEAN,
            up_limit_cny DOUBLE, down_limit_cny DOUBLE, amount_cny DOUBLE
        )
    """)
    connection.execute("""
        INSERT INTO daily_market VALUES
            ('600000.SH', DATE '2024-01-01', false, false, NULL, NULL, 100.0),
            ('600000.SH', DATE '2024-01-02', false, false, NULL, NULL, 100.0),
            ('600000.SH', DATE '2024-01-03', false, false, NULL, NULL, 100.0),
            ('600000.SH', DATE '2024-01-04', false, false, NULL, NULL, 1000000.0)
    """)
    adapter = DuckDBMarketData(connection, build_views=False)

    state = adapter.daily_market_state([SecurityId("600000.SH")], date(2024, 1, 4))[SecurityId("600000.SH")]

    assert state.adv20 == 100.0


def test_precomputed_daily_adv_is_used_without_recalculation() -> None:
    connection = duckdb.connect()
    connection.execute("""
        CREATE TABLE daily_market (
            security_id VARCHAR, trade_date DATE, paused BOOLEAN, is_st BOOLEAN,
            up_limit_cny DOUBLE, down_limit_cny DOUBLE, amount_cny DOUBLE, adv20 DOUBLE
        )
    """)
    connection.execute("""
        INSERT INTO daily_market VALUES
            ('600000.SH', DATE '2024-01-04', false, false, 12.0, 8.0, 999.0, 123.0)
    """)
    adapter = DuckDBMarketData(connection, build_views=False)
    state = adapter.daily_market_state(
        [SecurityId("600000.SH")], date(2024, 1, 4)
    )[SecurityId("600000.SH")]
    assert state.adv20 == 123.0


def test_execution_bar_cache_preserves_latest_at_or_before_cutoff() -> None:
    connection = duckdb.connect()
    connection.execute("""
        CREATE TABLE execution_bar_cache (
            security_id VARCHAR, trade_date DATE, cutoff_time TIME, slot VARCHAR,
            timestamp TIMESTAMP, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
            volume DOUBLE, amount DOUBLE, adj_factor DOUBLE
        )
    """)
    connection.execute("""
        INSERT INTO execution_bar_cache VALUES
          ('600000.SH', DATE '2024-01-04', TIME '10:00:00', 'execution',
           TIMESTAMP '2024-01-04 09:45:00', 10, 11, 9, 10.5, 100, 1000, 1),
          ('600000.SH', DATE '2024-01-04', TIME '23:59:59', 'close',
           TIMESTAMP '2024-01-04 15:00:00', 12, 13, 11, 12.5, 200, 2000, 1)
    """)
    adapter = DuckDBMarketData(connection, build_views=False)
    execution = adapter.execution_bars_at(
        [SecurityId("600000.SH")], date(2024, 1, 4), time(10, 0)
    )
    closing = adapter.closing_bars([SecurityId("600000.SH")], date(2024, 1, 4))
    assert execution[0].timestamp == datetime(2024, 1, 4, 9, 45)
    assert execution[0].open == 10.0
    assert closing[0].timestamp == datetime(2024, 1, 4, 15, 0)
    assert closing[0].close == 12.5


def test_present_but_malformed_waiver_manifest_fails_closed(tmp_path: Path) -> None:
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    active = manifest_dir / "active-corporate-actions.json"
    active.write_text("{}", encoding="utf-8")
    (manifest_dir / "waived-securities-v1.json").write_text("{broken", encoding="utf-8")
    adapter = DuckDBMarketData(
        duckdb.connect(),
        DuckDBMarketDataSources(supplemental_manifest=active),
        build_views=False,
    )
    with pytest.raises(ValueError, match="invalid waiver manifest"):
        adapter.require_formal_quality(date(2026, 7, 24), (), formal_research=True)


def test_index_volatility_uses_explicit_csi500_benchmark(tmp_path: Path) -> None:
    benchmark = tmp_path / "benchmark.parquet"
    writer = duckdb.connect()
    writer.execute(
        "COPY (SELECT '000905.SH' ts_code, DATE '2024-01-01' + CAST(i AS INTEGER) trade_date, "
        '100.0 + i * i AS "close" FROM range(15) t(i)) TO ? (FORMAT PARQUET)',
        [str(benchmark)],
    )
    adapter = DuckDBMarketData(
        duckdb.connect(),
        DuckDBMarketDataSources(benchmark_path=benchmark),
        build_views=False,
        vol_proxy="index",
    )

    assert adapter.market_volatility(date(2024, 1, 16), 10) is not None
    prices = adapter.benchmark_prices(date(2024, 1, 1), date(2024, 1, 15))
    assert len(prices) == 15
    assert {row["ts_code"] for row in prices} == {"000905.SH"}
