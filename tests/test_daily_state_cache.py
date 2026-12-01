"""日状态按证券集合缓存与改动前逐日 SQL 逐字段相等（adv20 逐位比较）。"""
from __future__ import annotations

import random
from datetime import date, timedelta
from functools import lru_cache

import duckdb
import pyarrow as pa
import pytest

from adapters.duckdb.runtime import STATE_CACHE_DAYS, STATE_CACHE_SETS, DuckDBMarketData
from contracts.models import SecurityId
from tests.speedup_reference import assert_states_identical, reference_daily_state

CODES = ["000001.SZ", "000002.SZ", "600000.SH", "600519.SH", "300750.SZ", "688981.SH"]
FIRST = date(2018, 1, 1)
DAYS = 1500


@lru_cache(maxsize=1)
def _connection() -> duckdb.DuckDBPyConnection:
    """只读的小型 daily_market；各测试共用同一个连接、各自新建适配器。"""
    rng = random.Random(42)
    rows = []
    for index, code in enumerate(CODES):
        listed = FIRST + timedelta(days=index * 150)  # 上市日期各不相同
        for offset in range(DAYS):
            day = FIRST + timedelta(days=offset)
            if day < listed or day.weekday() >= 5 or rng.random() < 0.03:  # 周末、随机缺行
                continue
            limit = round(rng.uniform(5, 100), 2)
            rows.append((
                code, day, rng.random() < 0.05, rng.random() < 0.02,
                None if rng.random() < 0.02 else limit * 1.1,
                None if rng.random() < 0.02 else limit * 0.9,
                None if rng.random() < 0.01 else rng.uniform(1e5, 9e9) / 3.0,
            ))
    rng.shuffle(rows)  # 物理顺序与日期无关
    connection = duckdb.connect()
    connection.execute("""CREATE TABLE daily_market (
        security_id VARCHAR, trade_date DATE, paused BOOLEAN, is_st BOOLEAN,
        up_limit_cny DOUBLE, down_limit_cny DOUBLE, amount_cny DOUBLE)""")
    connection.executemany("INSERT INTO daily_market VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    return connection


def _check(adapter: DuckDBMarketData, codes: list[str], day: date) -> int:
    securities = [SecurityId(code) for code in codes]
    actual = adapter.daily_market_state(securities, day)
    assert_states_identical(actual, reference_daily_state(adapter.connection, securities, day))
    return len(actual)


def test_forward_daily_requests_match_and_reuse_one_fetch() -> None:
    adapter = DuckDBMarketData(_connection(), build_views=False)
    held = CODES[:4]
    found = 0
    for offset in range(0, 900, 6):
        found += _check(adapter, held, FIRST + timedelta(days=200 + offset))
    assert found > 250
    # 900 天、400 天一段：这个集合只应取过 3 段。
    assert list(adapter._state_rows) == [tuple(sorted(held))]
    lower, upper, _rows = adapter._state_rows[tuple(sorted(held))]
    assert lower == FIRST + timedelta(days=200 + 2 * (STATE_CACHE_DAYS + 2))
    assert upper == lower + timedelta(days=STATE_CACHE_DAYS)


def test_cached_day_issues_no_query() -> None:
    adapter = DuckDBMarketData(_connection(), build_views=False)
    day = date(2020, 3, 2)
    _check(adapter, CODES, day)
    real = adapter.connection

    class NoQueries:
        def execute(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("cached state must not query")

    adapter.connection = NoQueries()
    shuffled = [SecurityId(code) for code in reversed(CODES)]  # 同一集合、换个顺序：仍命中
    later = adapter.daily_market_state(shuffled, date(2020, 6, 1))
    adapter.connection = real
    assert_states_identical(later, reference_daily_state(real, shuffled, date(2020, 6, 1)))
    assert len(later) >= 4


def test_backward_beyond_upper_and_changing_sets_match() -> None:
    adapter = DuckDBMarketData(_connection(), build_views=False)
    _check(adapter, CODES[:3], date(2020, 6, 1))
    _check(adapter, CODES[:3], date(2020, 5, 29))  # 回退到缓存下界之前
    _check(adapter, CODES[:3], date(2020, 6, 2))
    _check(adapter, CODES[:3], date(2021, 9, 1))  # 超过上界
    _check(adapter, CODES[:3], date(2019, 1, 2))
    # 同一天两次不同证券集合：一部分已缓存、一部分没有。
    _check(adapter, CODES[1:5], date(2019, 1, 3))
    _check(adapter, [CODES[5], CODES[0]], date(2019, 1, 3))
    _check(adapter, [CODES[0], CODES[0], "999999.SZ"], date(2019, 1, 3))  # 重复代码、不存在的证券
    assert _check(adapter, CODES, date(2020, 6, 6)) == 0  # 周六：全部当天无行
    assert _check(adapter, [CODES[5]], date(2018, 3, 1)) == 0  # 尚未上市
    assert _check(adapter, ["999999.SZ"], date(2020, 6, 1)) == 0


def test_random_walk_over_dates_and_sets_matches() -> None:
    adapter = DuckDBMarketData(_connection(), build_views=False)
    rng = random.Random(20261117)
    day = date(2019, 6, 3)
    for _ in range(200):
        step = rng.choice([1, 1, 1, 1, 2, 3, -1, -5, 30, 400, 450, -300])
        day = min(max(day + timedelta(days=step), FIRST - timedelta(days=5)), FIRST + timedelta(days=DAYS + 5))
        _check(adapter, rng.sample(CODES, rng.randrange(1, len(CODES) + 1)), day)


@lru_cache(maxsize=1)
def _wide_connection() -> duckdb.DuckDBPyConnection:
    """40 只证券的表：DuckDB 窗口均值的末位会随同一查询里的其它证券变化。"""
    rng = random.Random(7)
    codes = [f"{600000 + index}.SH" for index in range(40)]
    rows = [
        (code, FIRST + timedelta(days=offset), False, False, 10.0, 9.0, rng.uniform(1e5, 9e9) / 3.0)
        for code in codes
        for offset in range(900)
        if (FIRST + timedelta(days=offset)).weekday() < 5 and rng.random() >= 0.03
    ]
    rng.shuffle(rows)
    names = ["security_id", "trade_date", "paused", "is_st", "up_limit_cny", "down_limit_cny", "amount_cny"]
    connection = duckdb.connect()
    connection.register("wide_rows", pa.table({name: [row[index] for row in rows] for index, name in enumerate(names)}))
    connection.execute("CREATE TABLE daily_market AS SELECT * FROM wide_rows")
    connection.unregister("wide_rows")
    return connection


def test_adv20_follows_the_security_set_of_each_call() -> None:
    """回归：同一 (证券, 日期) 的 adv20 末位取决于当次查询的证券集合。

    按证券缓存时，先单独查过的证券会把“单独查”的值带进之后的大集合查询，
    与改动前差 1 ulp（本表在 DuckDB 1.4.5 下 400 个状态里有 38 个不同）。
    """
    connection = _wide_connection()
    adapter = DuckDBMarketData(connection, build_views=False)
    codes = [f"{600000 + index}.SH" for index in range(40)]
    days = [date(2019, 3, 4) + timedelta(days=7 * week) for week in range(10)]
    for code in codes:  # 先逐只单独查（区间覆盖后面所有日期）
        adapter.daily_market_state([SecurityId(code)], days[0] - timedelta(days=3))
    states = 0
    for index, day in enumerate(days):
        states += _check(adapter, codes, day)  # 再查全集
        states += _check(adapter, codes[index::3], day)  # 同一天的子集
        states += _check(adapter, [codes[index]], day)  # 回到单只
    assert states > 500


def test_least_recently_used_sets_are_dropped_and_refetched() -> None:
    adapter = DuckDBMarketData(_connection(), build_views=False)
    subsets = [CODES[:size] for size in range(1, len(CODES) + 1)] + [CODES[start:] for start in range(1, len(CODES))]
    assert len(subsets) > STATE_CACHE_SETS
    for _ in range(2):
        for offset, subset in enumerate(subsets):
            _check(adapter, subset, date(2020, 3, 2) + timedelta(days=offset))
            assert len(adapter._state_rows) <= STATE_CACHE_SETS
    assert next(reversed(adapter._state_rows)) == tuple(sorted(subsets[-1]))


@pytest.mark.parametrize("column_type", ["TIMESTAMP", "VARCHAR", "TIMESTAMP_NS"])
def test_non_date_trade_date_column_keeps_the_per_day_query(column_type: str) -> None:
    """回归：区间缓存按 date 键查内存，trade_date 不是 DATE 列时必须退回原逐日 SQL。"""
    connection = duckdb.connect()
    connection.register("source_rows", _connection().execute("SELECT * FROM daily_market").fetch_arrow_table())
    connection.execute(f"""CREATE TABLE daily_market AS
        SELECT security_id, CAST(trade_date AS {column_type}) AS trade_date, paused, is_st,
               up_limit_cny, down_limit_cny, amount_cny FROM source_rows""")
    adapter = DuckDBMarketData(connection, build_views=False)
    found = 0
    for day in (date(2020, 6, 1), date(2020, 5, 29), date(2020, 6, 2), date(2021, 9, 1)):
        found += _check(adapter, CODES, day)
    assert found >= 12
    assert not adapter._state_rows


def test_datetime_argument_keeps_the_per_day_query() -> None:
    from datetime import datetime

    adapter = DuckDBMarketData(_connection(), build_views=False)
    assert _check(adapter, CODES, datetime(2020, 6, 1)) > 0
    assert not adapter._state_rows
