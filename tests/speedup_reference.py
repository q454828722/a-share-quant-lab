"""改动前的逐次查询实现，只供等价性测试当参照。

按 f92e839 版 ``adapters/duckdb/runtime.py`` 的 ``bars`` 股票分支和
``daily_market_state`` 窗口函数分支原样重写，不走任何缓存。
"""
from __future__ import annotations

import struct
from dataclasses import fields
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

from contracts.models import Bar, DailyMarketState, SecurityId


def _ident(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _pick(columns: dict[str, str], *names: str) -> str | None:
    return next((columns[name] for name in names if name in columns), None)


def _number(columns: dict[str, str], *names: str) -> str:
    value = _pick(columns, *names)
    if value is None:
        raise ValueError("schema missing one of: " + ", ".join(names))
    return f"TRY_CAST({_ident(value)} AS DOUBLE)"


def _as_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime.combine(value, time())
    return datetime.fromisoformat(str(value))


def reference_bars(connection: Any, files: dict[str, Path], securities: list[SecurityId],
                   start: datetime, end: datetime) -> list[Bar]:
    output: list[Bar] = []
    for security in securities:
        path = files.get(security.code)
        if path is None:
            continue
        relation = "read_parquet('" + str(path).replace("'", "''") + "')"
        columns = {str(row[0]).lower(): str(row[0])
                   for row in connection.execute(f"DESCRIBE SELECT * FROM {relation}").fetchall()}
        timestamp = _pick(columns, "datetime", "timestamp", "trade_time", "time")
        assert timestamp is not None
        adjust = _pick(columns, "adj_factor", "adjust_factor")
        adjust_sql = "NULL" if adjust is None else f"TRY_CAST({_ident(adjust)} AS DOUBLE)"
        sql = f"""SELECT {_ident(timestamp)}, {_number(columns, 'open')}, {_number(columns, 'high')},
            {_number(columns, 'low')}, {_number(columns, 'close')}, {_number(columns, 'volume', 'vol')},
            {_number(columns, 'amount', 'money', 'turnover')}, COALESCE({adjust_sql}, 1.0)
            FROM {relation} WHERE TRY_CAST({_ident(timestamp)} AS TIMESTAMP) BETWEEN ? AND ? ORDER BY 1"""
        for row in connection.execute(sql, [start, end]).fetchall():
            output.append(Bar(security, _as_datetime(row[0]), *[float(x or 0.0) for x in row[1:]]))
    return sorted(output, key=lambda bar: (bar.timestamp, bar.security.code))


def reference_daily_state(connection: Any, securities: list[SecurityId], value: date) -> dict[SecurityId, DailyMarketState]:
    codes = [item.code for item in securities]
    states: dict[SecurityId, DailyMarketState] = {}
    if not codes:
        return states
    placeholders = ",".join("?" for _ in codes)
    sql = f"""WITH requested AS (SELECT * FROM daily_market WHERE security_id IN ({placeholders})),
     rolling AS (
         SELECT security_id, trade_date,
                avg(amount_cny) OVER (
                    PARTITION BY security_id ORDER BY trade_date
                    ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING
                ) adv20
         FROM requested
     )
     SELECT r.security_id, r.paused, r.is_st, r.up_limit_cny, r.down_limit_cny, x.adv20
     FROM requested r LEFT JOIN rolling x USING (security_id, trade_date) WHERE r.trade_date = ?"""
    for code, paused, st, upper, lower, adv in connection.execute(sql, [*codes, value]).fetchall():
        security = SecurityId(str(code))
        states[security] = DailyMarketState(
            security, value, bool(paused), bool(st),
            None if upper is None else float(upper),
            None if lower is None else float(lower),
            None if adv is None else float(adv),
        )
    return states


def same_bits(left: Any, right: Any) -> bool:
    """逐位相等：区分 0.0 / -0.0，NaN 与同一位模式的 NaN 相等。"""
    if isinstance(left, float) and isinstance(right, float):
        return struct.pack("<d", left) == struct.pack("<d", right)
    return type(left) is type(right) and left == right


def _assert_same_record(new: Any, old: Any) -> None:
    assert type(new) is type(old)
    for field in fields(old):
        assert same_bits(getattr(new, field.name), getattr(old, field.name)), (new, old, field.name)


def assert_bars_identical(actual: Any, expected: Any) -> None:
    actual, expected = list(actual), list(expected)
    assert len(actual) == len(expected)
    for new, old in zip(actual, expected, strict=True):
        _assert_same_record(new, old)


def assert_states_identical(actual: Any, expected: Any) -> None:
    assert set(actual) == set(expected)
    for security, old in expected.items():
        _assert_same_record(actual[security], old)
