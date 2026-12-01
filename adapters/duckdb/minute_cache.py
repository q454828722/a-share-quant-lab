"""In-memory (file, year) chunk cache for per-security 15-minute parquet files.

Pure performance layer under ``DuckDBMarketData.bars``.  A window request
returns exactly the rows the former per-call query returned::

    SELECT <select> FROM read_parquet(file)
    WHERE TRY_CAST(<ts> AS TIMESTAMP) BETWEEN ? AND ? ORDER BY 1

A chunk is read with the *same* select list plus the filter key
``TRY_CAST(<ts> AS TIMESTAMP)``, ordered the same way, and sliced in memory on
that key with both ends inclusive.  Whenever in-memory slicing could differ
from the SQL (non-timestamp column type, duplicated or unordered keys inside a
chunk, timezone-aware or very wide windows) the file or the call falls back to
the original query, so behaviour is unchanged.
"""
from __future__ import annotations

from array import array
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

DEFAULT_MAX_CHUNKS = 512
VALUE_COLUMNS = 7  # open, high, low, close, volume, amount, adj_factor
_CACHEABLE_TYPES = frozenset({"TIMESTAMP", "TIMESTAMP_S", "TIMESTAMP_MS", "TIMESTAMP_NS", "DATE"})
_MAX_YEARS_PER_WINDOW = 3

MinuteRow = tuple[datetime, "array[float]"]
SelectBuilder = Callable[[Mapping[str, str]], tuple[str, str]]


@dataclass
class _FileInfo:
    relation: str
    timestamp: str  # quoted identifier of the timestamp column
    select: str  # the eight select expressions of the original query
    cacheable: bool


@dataclass(frozen=True)
class _Chunk:
    keys: list[datetime]  # TRY_CAST(ts AS TIMESTAMP): what BETWEEN compares
    stamps: list[datetime]  # _as_datetime(raw ts): what Bar.timestamp receives
    values: array[float]  # VALUE_COLUMNS doubles per row


class MinuteBarCache:
    """LRU cache of one-year chunks; ``window`` reproduces the per-call query."""

    def __init__(self, connection: Any, select_builder: SelectBuilder, *, max_chunks: int = DEFAULT_MAX_CHUNKS) -> None:
        self._connection = connection
        self._select_builder = select_builder
        self._max_chunks = max(1, int(max_chunks))
        self._files: dict[str, _FileInfo] = {}
        self._chunks: OrderedDict[tuple[str, int], _Chunk] = OrderedDict()

    def window(self, path: Path, start: datetime, end: datetime) -> Iterator[MinuteRow]:
        """Rows of ``path`` with timestamp in the closed interval ``[start, end]``."""
        info = self._file_info(path)
        if not info.cacheable or not _plain_datetime(start) or not _plain_datetime(end):
            return self._query(info, start, end)
        if start > end:
            return iter(())
        if not 1 <= start.year <= end.year <= 9998 or end.year - start.year >= _MAX_YEARS_PER_WINDOW:
            return self._query(info, start, end)
        chunks: list[_Chunk] = []
        for year in range(start.year, end.year + 1):
            chunk = self._chunk(info, year)
            if chunk is None:  # the file was just found to be unsafe to slice
                return self._query(info, start, end)
            chunks.append(chunk)
        return _slice(chunks, start, end)

    def _file_info(self, path: Path) -> _FileInfo:
        key = str(path)
        info = self._files.get(key)
        if info is None:
            relation = "read_parquet('" + key.replace("'", "''") + "')"
            described = self._connection.execute(f"DESCRIBE SELECT * FROM {relation}").fetchall()
            columns = {str(row[0]).lower(): str(row[0]) for row in described}
            types = {str(row[0]): str(row[1]).upper() for row in described}
            timestamp, select = self._select_builder(columns)
            info = _FileInfo(relation, _quote(timestamp), select, types.get(timestamp) in _CACHEABLE_TYPES)
            self._files[key] = info
        return info

    def _query(self, info: _FileInfo, start: Any, end: Any) -> Iterator[MinuteRow]:
        """The original per-call query, kept verbatim as the fallback path."""
        sql = (f"SELECT {info.select} FROM {info.relation} "
               f"WHERE TRY_CAST({info.timestamp} AS TIMESTAMP) BETWEEN ? AND ? ORDER BY 1")
        for row in self._connection.execute(sql, [start, end]).fetchall():
            yield _as_datetime(row[0]), array("d", [float(item or 0.0) for item in row[1:]])

    def _chunk(self, info: _FileInfo, year: int) -> _Chunk | None:
        key = (info.relation, year)
        chunk = self._chunks.get(key)
        if chunk is not None:
            self._chunks.move_to_end(key)
            return chunk
        cast = f"TRY_CAST({info.timestamp} AS TIMESTAMP)"
        rows = self._connection.execute(
            f"SELECT {info.select}, {cast} FROM {info.relation} WHERE {cast} >= ? AND {cast} < ? ORDER BY 1",
            [datetime(year, 1, 1), datetime(year + 1, 1, 1)],
        ).fetchall()
        keys = [row[-1] for row in rows]
        if any(later <= earlier for earlier, later in zip(keys, keys[1:], strict=False)):
            # Duplicate or unordered timestamps: SQL tie order is not ours to
            # reproduce, so this file permanently uses the per-call query.
            info.cacheable = False
            return None
        values = array("d")
        for row in rows:
            values.extend([float(item or 0.0) for item in row[1:-1]])
        chunk = _Chunk(keys, [_as_datetime(row[0]) for row in rows], values)
        self._chunks[key] = chunk
        while len(self._chunks) > self._max_chunks:
            self._chunks.popitem(last=False)
        return chunk


def _slice(chunks: list[_Chunk], start: datetime, end: datetime) -> Iterator[MinuteRow]:
    for chunk in chunks:
        for index in range(bisect_left(chunk.keys, start), bisect_right(chunk.keys, end)):
            offset = index * VALUE_COLUMNS
            yield chunk.stamps[index], chunk.values[offset:offset + VALUE_COLUMNS]


def _plain_datetime(value: Any) -> bool:
    return isinstance(value, datetime) and value.tzinfo is None


def _quote(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _as_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime.combine(value, time())
    return datetime.fromisoformat(str(value))
