"""分钟线分块缓存与改动前逐次查询逐位相等。"""
from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from adapters.duckdb.runtime import DuckDBMarketData, DuckDBMarketDataSources
from contracts.models import SecurityId
from tests.speedup_reference import assert_bars_identical, reference_bars

SLOTS = [(9, 30), (9, 45), (10, 0), (10, 15), (10, 30), (10, 45), (11, 0), (11, 15), (11, 30),
         (13, 15), (13, 30), (13, 45), (14, 0), (14, 15), (14, 30), (14, 45), (15, 0)]
CODES = ["000001.SZ", "600000.SH", "300750.SZ", "688981.SH"]
MISSING = SecurityId("999999.SZ")


def _stamps(first: datetime, days: int) -> list[datetime]:
    output = []
    for offset in range(days):
        day = first + timedelta(days=offset)
        if day.weekday() < 5:
            output.extend(day.replace(hour=hour, minute=minute) for hour, minute in SLOTS)
    return output


def _write_minutes(path: Path, code: str, stamps: list[datetime], seed: int, *,
                   stamp_type: pa.DataType | None = None, with_factor: bool = True) -> None:
    rng = random.Random(seed)
    count = len(stamps)
    prices = [round(rng.uniform(1, 300), 2) for _ in range(count)]
    volume: list[float | None] = [float(rng.randrange(0, 10**7)) for _ in range(count)]
    amount: list[float | None] = [rng.uniform(0, 1e9) for _ in range(count)]
    # 空值、负零、NaN 都要走 float(x or 0.0) 这条转换。
    for index in range(0, count, 37):
        volume[index] = None
    for index in range(5, count, 53):
        amount[index] = -0.0
    high = [price * 1.01 for price in prices]
    for index in range(11, count, 71):
        high[index] = float("nan")
    columns: dict[str, pa.Array] = {
        "ts_code": pa.array([code] * count),
        "open": pa.array(prices, pa.float64()),
        "high": pa.array(high, pa.float64()),
        "low": pa.array([price * 0.99 for price in prices], pa.float64()),
        "close": pa.array([price + 0.01 for price in prices], pa.float64()),
        "vol": pa.array(volume, pa.float64()),
        "amount": pa.array(amount, pa.float64()),
    }
    if with_factor:
        columns["adj_factor"] = pa.array([None if index % 41 == 0 else 1.0 + index / 1000 for index in range(count)], pa.float64())
    columns["trade_date"] = pa.array([stamp.replace(hour=0, minute=0) for stamp in stamps], pa.timestamp("ns"))
    if stamp_type is not None and pa.types.is_string(stamp_type):
        columns["trade_time"] = pa.array([stamp.isoformat(sep=" ") for stamp in stamps], pa.string())
    else:
        columns["trade_time"] = pa.array(stamps, stamp_type or pa.timestamp("ns"))
    pq.write_table(pa.table(columns), path)


@pytest.fixture(scope="module")
def minute_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("minutes")
    first = datetime(2018, 11, 1)
    _write_minutes(root / "000001.SZ.parquet", "000001.SZ", _stamps(first, 800), 1)
    _write_minutes(root / "600000.SH.parquet", "600000.SH", _stamps(first + timedelta(days=200), 400), 2, with_factor=False)
    _write_minutes(root / "300750.SZ.parquet", "300750.SZ", _stamps(first, 500)[::3], 3)
    _write_minutes(root / "688981.SH.parquet", "688981.SH", _stamps(datetime(2019, 12, 20), 30), 4)
    return root


def _adapter(root: Path, **cache_options: int) -> tuple[DuckDBMarketData, dict[str, Path]]:
    adapter = DuckDBMarketData(duckdb.connect(), DuckDBMarketDataSources(minute_directory=root), build_views=False)
    if cache_options:
        adapter._minute_cache._max_chunks = cache_options["max_chunks"]
    return adapter, {path.stem: path for path in root.glob("*.parquet")}


def _random_window(rng: random.Random) -> tuple[datetime, datetime]:
    day = datetime(2018, 10, 20) + timedelta(days=rng.randrange(0, 860))
    kind = rng.randrange(6)
    if kind == 0:  # 实际调用形态：当天 09:30 到某根 bar
        hour, minute = rng.choice(SLOTS)
        return day.replace(hour=9, minute=30), day.replace(hour=hour, minute=minute)
    if kind == 1:  # 收盘估值形态
        return day.replace(hour=9, minute=30), day.replace(hour=23, minute=59, second=59)
    if kind == 2:  # 两端恰好落在 bar 上，可能跨年
        hour, minute = rng.choice(SLOTS)
        other_hour, other_minute = rng.choice(SLOTS)
        return (day.replace(hour=hour, minute=minute),
                (day + timedelta(days=rng.randrange(0, 420))).replace(hour=other_hour, minute=other_minute))
    if kind == 3:  # 任意时刻，含微秒
        start = day + timedelta(seconds=rng.randrange(0, 86400), microseconds=rng.randrange(0, 10**6))
        return start, start + timedelta(seconds=rng.randrange(0, 40 * 86400))
    if kind == 4:  # 空窗口：两根 bar 之间，或 start > end
        if rng.random() < 0.5:
            return day.replace(hour=9, minute=31), day.replace(hour=9, minute=44)
        return day.replace(hour=14), day.replace(hour=10)
    # 跨年边界附近
    edge = datetime(rng.choice([2019, 2020, 2021]), 1, 1)
    return edge - timedelta(days=rng.randrange(0, 12), hours=rng.randrange(0, 24)), edge + timedelta(days=rng.randrange(0, 12), hours=rng.randrange(0, 24))


def test_random_windows_match_per_call_queries(minute_root: Path) -> None:
    adapter, files = _adapter(minute_root)
    rng = random.Random(20261117)
    non_empty = 0
    for _ in range(250):
        securities = [SecurityId(code) for code in rng.sample(CODES, rng.randrange(1, len(CODES) + 1))]
        if rng.random() < 0.3:
            securities.append(MISSING)
        start, end = _random_window(rng)
        actual = adapter.bars(securities, start, end, "15m")
        non_empty += bool(actual)
        assert_bars_identical(actual, reference_bars(adapter.connection, files, securities, start, end))
    assert non_empty > 90
    assert adapter._minute_cache._chunks  # 确实走了缓存，而不是全部兜底


def test_cached_path_issues_no_query_after_first_load(minute_root: Path) -> None:
    adapter, files = _adapter(minute_root)
    security = [SecurityId("000001.SZ")]
    day = datetime(2019, 6, 3)
    adapter.bars(security, day.replace(hour=9, minute=30), day.replace(hour=10), "15m")

    class NoQueries:
        def execute(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("cached window must not query")

    reference_connection = adapter.connection
    adapter._minute_cache._connection = NoQueries()
    other = datetime(2019, 9, 10)
    actual = adapter.bars(security, other.replace(hour=9, minute=30), other.replace(hour=23, minute=59, second=59), "15m")
    assert len(actual) == len(SLOTS)
    assert_bars_identical(actual, reference_bars(reference_connection, files, security, other.replace(hour=9, minute=30), other.replace(hour=23, minute=59, second=59)))


def test_lru_eviction_keeps_results_identical(minute_root: Path) -> None:
    adapter, files = _adapter(minute_root, max_chunks=2)
    rng = random.Random(7)
    for _ in range(60):
        securities = [SecurityId(code) for code in rng.sample(CODES, 2)]
        start, end = _random_window(rng)
        assert_bars_identical(adapter.bars(securities, start, end, "15m"),
                              reference_bars(adapter.connection, files, securities, start, end))
        assert len(adapter._minute_cache._chunks) <= 2


def test_duplicate_timestamps_use_per_call_query(tmp_path: Path) -> None:
    stamps = _stamps(datetime(2020, 3, 2), 10)
    stamps = stamps[:40] + [stamps[39]] + stamps[40:] + [stamps[5]]  # 一处重复、一处乱序
    _write_minutes(tmp_path / "000001.SZ.parquet", "000001.SZ", stamps, 9)
    adapter, files = _adapter(tmp_path)
    security = [SecurityId("000001.SZ")]
    rng = random.Random(3)
    for _ in range(30):
        day = datetime(2020, 3, 2) + timedelta(days=rng.randrange(0, 10))
        hour, minute = rng.choice(SLOTS)
        start, end = day.replace(hour=9, minute=30), day.replace(hour=hour, minute=minute)
        actual = adapter.bars(security, start, end, "15m")
        expected = reference_bars(adapter.connection, files, security, start, end)
        # 重复时间戳之间的先后 SQL 本身不保证，按内容排序后逐位比较。
        order = lambda bar: (bar.timestamp, bar.open, bar.close, bar.amount)  # noqa: E731
        assert_bars_identical(sorted(actual, key=order), sorted(expected, key=order))
    assert not adapter._minute_cache._chunks
    assert not adapter._minute_cache._files[str(tmp_path / "000001.SZ.parquet")].cacheable


@pytest.mark.parametrize("stamp_type", [pa.string(), pa.timestamp("us", tz="UTC")])
def test_non_plain_timestamp_column_uses_per_call_query(tmp_path: Path, stamp_type: pa.DataType) -> None:
    _write_minutes(tmp_path / "000001.SZ.parquet", "000001.SZ", _stamps(datetime(2020, 3, 2), 10), 5, stamp_type=stamp_type)
    adapter, files = _adapter(tmp_path)
    security = [SecurityId("000001.SZ")]
    for day_offset in range(10):
        day = datetime(2020, 3, 2) + timedelta(days=day_offset)
        start, end = day.replace(hour=9, minute=30), day.replace(hour=15)
        assert_bars_identical(adapter.bars(security, start, end, "15m"),
                              reference_bars(adapter.connection, files, security, start, end))
    assert not adapter._minute_cache._chunks


def test_date_typed_timestamp_column_is_cached_and_identical(tmp_path: Path) -> None:
    days = [datetime(2020, 12, 20) + timedelta(days=offset) for offset in range(30)]
    _write_minutes(tmp_path / "000001.SZ.parquet", "000001.SZ", days, 6, stamp_type=pa.date32())
    adapter, files = _adapter(tmp_path)
    security = [SecurityId("000001.SZ")]
    for offset in range(-2, 32):
        start = datetime(2020, 12, 20) + timedelta(days=offset)
        end = start + timedelta(days=offset % 5, hours=offset % 3)
        assert_bars_identical(adapter.bars(security, start, end, "15m"),
                              reference_bars(adapter.connection, files, security, start, end))
    assert adapter._minute_cache._chunks
