from __future__ import annotations

import hashlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from warehouse.catalog import (
    UNIT_DICTIONARY,
    build_snapshot,
    is_mainboard,
    normalize_exchange,
    normalize_security_code,
    stock_15min_coverage,
)


def _write(path: Path, rows: dict[str, list[object]] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(rows or {"trade_date": ["2026-07-23", "2026-07-24"], "close": [1.0, 2.0]}), path)


def _fixture_roots(tmp_path: Path) -> tuple[Path, Path]:
    data = tmp_path / "A股数据"
    for name in ("stock_basic_data", "stock_daily"):
        _write(data / "股票数据/行情数据" / f"{name}.parquet")
    for name in ("fina_indicator", "income"):
        _write(data / "股票数据/财务数据" / f"{name}.parquet")
    _write(data / "股票数据/财务数据/分红数据/dividend_events.parquet")
    _write(data / "股票数据/财务数据/分红数据/dividend_events_source.parquet")
    _write(data / "股票数据/行情数据/stock_15min/600000.SH.parquet")
    _write(data / "股票数据/行情数据/stock_15min/300001.SZ.parquet")
    factors = tmp_path / "factors"
    _write(factors / "20260731T000000/monthly_factors/signal_year=2026/data.parquet")
    return data, factors


def test_normalization_and_mainboard_classification() -> None:
    assert normalize_exchange("xshg") == "SH"
    assert normalize_security_code("sh.600000") == "600000.SH"
    assert normalize_security_code("000001.XSHE") == "000001.SZ"
    assert is_mainboard("600000.SH")
    assert not is_mainboard("300001.SZ")
    with pytest.raises(ValueError):
        normalize_security_code("bad")


def test_snapshot_is_sorted_and_repeatable(tmp_path: Path) -> None:
    data, factors = _fixture_roots(tmp_path)
    first = build_snapshot(data, factors)
    second = build_snapshot(data, factors)
    assert first["snapshot_id"] == second["snapshot_id"]
    assert first["sources"] == sorted(first["sources"], key=lambda item: (item["source"], item["path"]))
    item = next(source for source in first["sources"] if source["path"].endswith("stock_daily.parquet"))
    assert item["row_count"] == 2
    assert item["date_range"] == {"column": "trade_date", "min": "2026-07-23", "max": "2026-07-24"}
    with Path(item["path"]).open("rb") as handle:
        assert item["first_mib_sha256"] == hashlib.sha256(handle.read(1024 * 1024)).hexdigest()


def test_coverage_excludes_non_mainboard_files(tmp_path: Path) -> None:
    data, _ = _fixture_roots(tmp_path)
    report = stock_15min_coverage(data)
    assert report["mainboard_file_count"] == 1
    assert report["codes"] == ["600000.SH"]
    assert report["by_exchange"] == {"SH": 1, "SZ": 0}
    assert report["date_range"]["max"] == "2026-07-24"


def test_unit_dictionary_is_explicit() -> None:
    assert UNIT_DICTIONARY["price"]["unit"] == "CNY/share"


def test_snapshot_refuses_ambiguous_factor_root(tmp_path: Path) -> None:
    data, factors = _fixture_roots(tmp_path)
    _write(factors / "20260801T000000/monthly_factors/signal_year=2026/data.parquet")
    with pytest.raises(ValueError, match="factor_run"):
        build_snapshot(data, factors)


def test_explicit_factor_run_fingerprints_every_input_file(tmp_path: Path) -> None:
    data, factors = _fixture_roots(tmp_path)
    run = factors / "20260731T000000"
    metadata = run / "run-config.json"
    metadata.write_text('{"factor_run":"explicit"}', encoding="utf-8")
    manifest = build_snapshot(data, factors, factor_run=run)
    records = [item for item in manifest["sources"] if item["source"] == "factor_output"]
    assert {Path(item["path"]).name for item in records} == {"data.parquet", "run-config.json"}
    config_record = next(item for item in records if item["path"].endswith("run-config.json"))
    assert len(config_record["sha256"]) == 64
    metadata.write_text('{"factor_run":"changed"}', encoding="utf-8")
    changed = build_snapshot(data, factors, factor_run=run)
    assert changed["snapshot_id"] != manifest["snapshot_id"]
