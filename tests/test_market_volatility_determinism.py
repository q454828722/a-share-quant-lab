
"""Cross-sectional market volatility must not depend on scan order or thread count."""

import os
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import adapters.duckdb.runtime as duckdb_runtime

DATA_ROOT = Path(os.environ.get("ASHARE_DATA_ROOT", "data"))  # real-data smoke tests skip when absent
SYNTHETIC_ASOF = date(2022, 4, 29)
SYNTHETIC_LOOKBACK = 20
REAL_LOOKBACK = 45
REAL_ASOFS = (date(2022, 4, 29), date(2022, 10, 31))
# One repeat proves a single call returns; two calls check the smoke path is stable.
SMOKE_REPEATS = 2

# pre_close=1, close=[1e16, 2, 2] on one session. float64 addition is not
# associative here: an unordered scan of the forward file and of the reversed
# file produces adjacent means. The second session is a single row so lookback=2
# is defined, and its mean does not depend on order.
_PERMUTATION_ROWS = (
    ("000001.SZ", datetime(2022, 4, 1), 1e16, 1.0),
    ("000002.SZ", datetime(2022, 4, 1), 2.0, 1.0),
    ("000003.SZ", datetime(2022, 4, 1), 2.0, 1.0),
    ("000001.SZ", datetime(2022, 4, 2), 2.0, 1.0),
)


def _parquet_path(data_root: Path) -> str:
    return data_root.as_posix() + "/股票数据/行情数据/stock_daily.parquet"


def _snapshot(
    data_root: Path, asof: date, lookback: int, threads: int
) -> tuple[tuple[str, ...], str]:
    """Daily-mean hexes over the production window, then annualized volatility."""
    connection = duckdb.connect()
    connection.execute(f"SET threads={int(threads)}")
    try:
        adapter = duckdb_runtime.DuckDBMarketData(
            connection,
            duckdb_runtime.DuckDBMarketDataSources(data_root=data_root),
            build_views=False,
        )
        value = adapter.market_volatility(asof, lookback)
        assert value is not None
        resolved, start = duckdb_runtime.cross_sectional_volatility_window(asof, lookback)
        rows = connection.execute(
            duckdb_runtime.cross_sectional_daily_mad_sql(_parquet_path(data_root)),
            [start, asof],
        ).fetchall()
        daily = tuple(float(row[1]).hex() for row in rows if row[1] is not None)
        assert len(daily) >= resolved
        return daily, float(value).hex()
    finally:
        connection.close()


def _write_rows(path: Path, rows: tuple[tuple[str, datetime, float, float], ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "ts_code": pa.array([row[0] for row in rows], type=pa.string()),
            "trade_date": pa.array([row[1] for row in rows], type=pa.timestamp("ns")),
            "close": pa.array([row[2] for row in rows], type=pa.float64()),
            "pre_close": pa.array([row[3] for row in rows], type=pa.float64()),
        }
    )
    pq.write_table(table, path, row_group_size=max(len(rows), 1))


def _write_shuffled_daily(path: Path) -> None:
    """Many row groups, shuffled, so one trade_date is scanned by several threads."""
    rng = np.random.default_rng(20220429)
    n_days = 30
    n_codes = 8000
    n = n_days * n_codes
    days = [datetime(2022, 3, 1) + timedelta(days=i) for i in range(n_days)]
    trade_date = np.repeat(np.array(days, dtype="datetime64[ns]"), n_codes)
    ts_code = np.tile(np.array([f"{i:06d}.SZ" for i in range(n_codes)]), n_days)
    pre_close = rng.uniform(2.0, 80.0, n)
    close = pre_close * (1.0 + np.exp(rng.normal(loc=-4.0, scale=1.2, size=n)))
    order = rng.permutation(n)
    table = pa.table(
        {
            "close": pa.array(close[order], type=pa.float64()),
            "pre_close": pa.array(pre_close[order], type=pa.float64()),
            "trade_date": pa.array(trade_date[order], type=pa.timestamp("ns")),
            "ts_code": pa.array(ts_code[order], type=pa.string()),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, row_group_size=4096)


def test_row_order_does_not_change_daily_means_or_volatility(tmp_path: Path) -> None:
    """同一批行正序、逆序各写一次，threads=1 下逐日均值与最终波动率逐位相同。"""
    root_forward = tmp_path / "forward"
    root_reverse = tmp_path / "reverse"
    relative = Path("股票数据/行情数据/stock_daily.parquet")
    _write_rows(root_forward / relative, _PERMUTATION_ROWS)
    _write_rows(root_reverse / relative, tuple(reversed(_PERMUTATION_ROWS)))
    forward_daily, forward_vol = _snapshot(root_forward, date(2022, 4, 29), 2, threads=1)
    reverse_daily, reverse_vol = _snapshot(root_reverse, date(2022, 4, 29), 2, threads=1)
    assert len(forward_daily) == 2
    assert forward_daily == reverse_daily
    assert forward_vol == reverse_vol


@pytest.fixture(scope="module")
def synthetic_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("market-vol")
    _write_shuffled_daily(root / "股票数据/行情数据/stock_daily.parquet")
    return root


@pytest.fixture(scope="module")
def synthetic_reference(synthetic_root: Path) -> tuple[tuple[str, ...], str]:
    return _snapshot(synthetic_root, SYNTHETIC_ASOF, SYNTHETIC_LOOKBACK, threads=1)


@pytest.mark.parametrize("threads", [1, 2, 8])
def test_synthetic_market_volatility_is_bitwise_stable(
    synthetic_root: Path,
    synthetic_reference: tuple[tuple[str, ...], str],
    threads: int,
) -> None:
    daily, vol = _snapshot(synthetic_root, SYNTHETIC_ASOF, SYNTHETIC_LOOKBACK, threads)
    assert daily == synthetic_reference[0]
    assert vol == synthetic_reference[1]


def test_real_market_volatility_is_bitwise_stable() -> None:
    """真实数据冒烟测试，lookback=45，与常用的 vol_lookback_days 一致。

    本用例只做冒烟，回归由合成数据用例负责。
    """
    if not DATA_ROOT.is_dir():
        pytest.skip(f"market data directory missing: {DATA_ROOT}")
    for asof in REAL_ASOFS:
        observed = [
            _snapshot(DATA_ROOT, asof, REAL_LOOKBACK, threads=8) for _ in range(SMOKE_REPEATS)
        ]
        assert len(set(observed)) == 1, (asof.isoformat(), observed)
