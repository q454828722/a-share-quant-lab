"""Deterministic, metadata-only cataloguing of the local research data lake.

This module deliberately uses Parquet footer metadata instead of reading tables.  It is
therefore safe to run against the large local minute-bar archive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:  # Keep imports useful for callers which only want code helpers.
    import pyarrow.parquet as pq
except ImportError:  # pragma: no cover - exercised only in incomplete installs
    pq = None


DEFAULT_DATA_ROOT = Path("data")
DEFAULT_FACTOR_ROOT = Path("data/factor_runs")
DEFAULT_SUPPLEMENTAL_ROOT = Path("data/supplemental")
HASH_BYTES = 1024 * 1024
DATE_COLUMN_CANDIDATES = (
    "trade_date",
    "trading_date",
    "date",
    "datetime",
    "timestamp",
    "ts",
    "signal_date",
    "asof_date",
)

# Values are canonical research units, not necessarily claims about every vendor column.
UNIT_DICTIONARY: Mapping[str, Mapping[str, str]] = {
    "price": {"unit": "CNY/share", "columns": "open,high,low,close,pre_close,up_limit,down_limit"},
    "volume": {"unit": "shares", "columns": "vol,volume"},
    "amount": {"unit": "CNY", "columns": "amount,money,turnover"},
    "returns": {"unit": "decimal fraction", "columns": "pct_chg,return"},
    "ratios": {"unit": "decimal fraction unless source documents percent", "columns": "roe,pe,pb"},
    "shares": {"unit": "shares", "columns": "total_share,float_share"},
}


def normalize_exchange(exchange: str) -> str:
    """Return canonical mainland exchange suffix (``SH``, ``SZ`` or ``BJ``)."""
    value = exchange.strip().upper().replace(" ", "")
    aliases = {
        "SH": "SH",
        "SSE": "SH",
        "XSHG": "SH",
        "SHSE": "SH",
        "上海": "SH",
        "SZ": "SZ",
        "SZSE": "SZ",
        "XSHE": "SZ",
        "深圳": "SZ",
        "BJ": "BJ",
        "BSE": "BJ",
        "北京": "BJ",
    }
    if value not in aliases:
        raise ValueError(f"unsupported exchange: {exchange!r}")
    return aliases[value]


def normalize_security_code(code: str, exchange: str | None = None) -> str:
    """Normalize common vendor forms (``sh.600000``, ``600000.XSHG``) to ``600000.SH``."""
    raw = code.strip().upper().replace(" ", "")
    if not raw:
        raise ValueError("security code cannot be empty")
    inferred: str | None = None
    if "." in raw:
        first, second = raw.split(".", 1)
        if first in {"SH", "SZ", "BJ", "SSE", "SZSE", "BSE"}:
            raw, inferred = second, first
        else:
            raw, inferred = first, second
    if not raw.isdigit() or len(raw) != 6:
        raise ValueError(f"security code must be six digits: {code!r}")
    venue = normalize_exchange(exchange or inferred or _infer_exchange(raw))
    return f"{raw}.{venue}"


def _infer_exchange(code: str) -> str:
    if code.startswith(("5", "6", "9")):
        return "SH"
    if code.startswith(("0", "2", "3")):
        return "SZ"
    if code.startswith(("4", "8")):
        return "BJ"
    raise ValueError(f"cannot infer exchange for {code!r}")


def is_mainboard(code: str) -> bool:
    """Whether *code* is an SH/SZ main-board equity (not ChiNext/STAR/BSE)."""
    canonical = normalize_security_code(code)
    digits, exchange = canonical.split(".")
    return (exchange == "SH" and digits.startswith(("600", "601", "603", "605"))) or (
        exchange == "SZ" and digits.startswith(("000", "001", "002", "003"))
    )


def latest_factor_run(factor_root: Path | str = DEFAULT_FACTOR_ROOT) -> Path | None:
    root = Path(factor_root)
    runs = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name) if root.exists() else []
    return runs[-1] if runs else None


def required_source_paths(
    data_root: Path | str = DEFAULT_DATA_ROOT,
    factor_root: Path | str = DEFAULT_FACTOR_ROOT,
    *,
    factor_run: Path | str | None = None,
    minute_directory: Path | str | None = None,
    benchmark_path: Path | str | None = None,
) -> Mapping[str, tuple[Path, ...]]:
    """Resolve required inputs without silently selecting a factor run.

    ``factor_run`` is the production API.  The legacy ``factor_root`` form is
    retained only when it contains exactly one run; an ambiguous root raises
    instead of choosing the lexicographically newest directory.  Every file in
    an explicit factor run is included (not only ``*.parquet``), because run
    configuration and metadata are part of research provenance.
    """
    root = Path(data_root)
    fixed = {
        "stock_basic": root / "股票数据/行情数据/stock_basic_data.parquet",
        "stock_daily": root / "股票数据/行情数据/stock_daily.parquet",
        "fina_indicator": root / "股票数据/财务数据/fina_indicator.parquet",
        "income": root / "股票数据/财务数据/income.parquet",
        "balancesheet": root / "股票数据/财务数据/balancesheet.parquet",
        "cashflow": root / "股票数据/财务数据/cashflow.parquet",
        "forecast": root / "股票数据/财务数据/forecast.parquet",
        "dividend_events": root / "股票数据/财务数据/分红数据/dividend_events.parquet",
        "dividend_events_source": root / "股票数据/财务数据/分红数据/dividend_events_source.parquet",
    }
    resolved: dict[str, tuple[Path, ...]] = {
        name: (path,) if path.is_file() else () for name, path in fixed.items()
    }
    bars = Path(minute_directory) if minute_directory is not None else root / "股票数据/行情数据/stock_15min"
    resolved["stock_15min"] = tuple(sorted(bars.glob("*.parquet"))) if bars.exists() else ()
    if benchmark_path is not None:
        benchmark = Path(benchmark_path)
        resolved["benchmark"] = (benchmark,) if benchmark.is_file() else ()
    run = _resolve_factor_run(factor_root, factor_run)
    resolved["factor_output"] = tuple(_all_files(run)) if run else ()
    return resolved


def _resolve_factor_run(
    factor_root: Path | str = DEFAULT_FACTOR_ROOT,
    factor_run: Path | str | None = None,
) -> Path | None:
    """Resolve an explicit factor run, refusing an implicit ``latest`` choice."""
    if factor_run is not None:
        selected = Path(factor_run)
        if not selected.is_dir():
            raise FileNotFoundError(f"explicit factor_run is not a directory: {selected}")
        return selected
    root = Path(factor_root)
    if not root.exists():
        return None
    # A path which already contains factor files at its own level is itself
    # an explicit run.  Nested files under multiple timestamp directories are
    # deliberately not enough to trigger an implicit latest selection.
    if any(path.is_file() for path in root.iterdir()):
        return root
    runs = sorted(path for path in root.iterdir() if path.is_dir())
    if len(runs) == 1:
        return runs[0]
    if len(runs) > 1:
        raise ValueError("factor_run must be explicit; refusing implicit latest factor run")
    return None


def _all_files(root: Path | None) -> tuple[Path, ...]:
    if root is None or not root.is_dir():
        return ()
    return tuple(sorted(path for path in root.rglob("*") if path.is_file()))


def parquet_record(path: Path | str, *, source: str = "") -> dict[str, Any]:
    """Return a stable per-file record using only its first MiB and Parquet footer."""
    file_path = Path(path)
    stat = file_path.stat()
    record: dict[str, Any] = {
        "source": source,
        "path": str(file_path),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "first_mib_sha256": _first_mib_sha256(file_path),
        "row_count": None,
        "schema": None,
        "date_range": None,
    }
    if file_path.suffix.lower() != ".parquet" or pq is None:
        return record
    metadata = pq.ParquetFile(file_path).metadata
    record["row_count"] = metadata.num_rows
    record["schema"] = str(metadata.schema.to_arrow_schema())
    record["date_range"] = _date_range_from_metadata(metadata)
    return record


def build_snapshot(
    data_root: Path | str = DEFAULT_DATA_ROOT,
    factor_root: Path | str = DEFAULT_FACTOR_ROOT,
    *,
    factor_run: Path | str | None = None,
    minute_directory: Path | str | None = None,
    benchmark_path: Path | str | None = None,
    horizon_end: str = "2026-07-24",
    supplemental_manifest: Path | str | None = None,
    waiver_manifest: Path | str | None = None,
    waiver_path: Path | str | None = None,
) -> dict[str, Any]:
    """Build a canonical, provenance-bearing snapshot manifest.

    The factor run must be explicit in production.  Every input file used by
    the formal runner receives a full-byte SHA-256; the footer/first-MiB fields
    remain useful metadata but are not the authorization identity.
    An active corporate-action pointer is treated as an envelope and all of
    its JSON/Parquet/evidence files are validated and fingerprinted together.
    """
    sources = required_source_paths(
        data_root,
        factor_root,
        factor_run=factor_run,
        minute_directory=minute_directory,
        benchmark_path=benchmark_path,
    )
    records = [
        _file_record(path, source=name, full_hash=True)
        for name, paths in sources.items()
        for path in paths
    ]

    active_manifest_path: Path | None = None
    if supplemental_manifest is not None:
        active_manifest_path = Path(supplemental_manifest)
        if not active_manifest_path.is_file():
            raise FileNotFoundError(active_manifest_path)
        records.extend(_supplemental_records(active_manifest_path))

    selected_waiver = waiver_manifest if waiver_manifest is not None else waiver_path
    if waiver_manifest is not None and waiver_path is not None and Path(waiver_manifest) != Path(waiver_path):
        raise ValueError("waiver_manifest and waiver_path refer to different files")
    if selected_waiver is None and active_manifest_path is not None and _is_active_envelope(active_manifest_path):
        candidate = active_manifest_path.parent / "waived-securities-v1.json"
        if candidate.is_file():
            selected_waiver = candidate
    if selected_waiver is not None:
        waiver = Path(selected_waiver)
        _validate_waiver_file(waiver)
        records.append(_file_record(waiver, source="waiver_manifest", full_hash=True))

    records.sort(key=lambda item: (item["source"], item["path"]))
    payload = {"format_version": 1, "horizon_end": horizon_end, "sources": records}
    snapshot_id = snapshot_id_for_manifest(payload)
    return {
        **payload,
        "snapshot_id": snapshot_id,
        "created_at": datetime.now(UTC).isoformat(),
        "missing_required_sources": sorted(name for name, paths in sources.items() if not paths),
    }


def snapshot_id_for_manifest(manifest: Mapping[str, Any]) -> str:
    """Return the stable identity of a snapshot, excluding generated metadata."""
    sources = manifest.get("sources")
    if not isinstance(sources, (list, tuple)):
        raise ValueError("snapshot manifest sources must be an array")
    normalized = []
    for item in sources:
        if not isinstance(item, Mapping):
            raise ValueError("snapshot source records must be objects")
        normalized.append({key: item.get(key) for key in (
            "source", "path", "size_bytes", "sha256", "hash_scope", "row_count", "schema", "date_range"
        )})
    normalized.sort(key=lambda item: (str(item.get("source")), str(item.get("path"))))
    payload = {
        "format_version": manifest.get("format_version"),
        "horizon_end": manifest.get("horizon_end"),
        "sources": normalized,
    }
    return _canonical_sha256(payload)


def _file_record(path: Path, *, source: str, full_hash: bool = False) -> dict[str, Any]:
    record = parquet_record(path, source=source)
    record["sha256"] = _sha256_file(path) if full_hash else record["first_mib_sha256"]
    record["hash_scope"] = "full" if full_hash else "first_mib"
    return record


def _is_active_envelope(path: Path) -> bool:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(value, Mapping) and {
        "evidence_manifest_path", "parquet_path", "json_path", "output_id"
    }.issubset(value)


def _supplemental_records(path: Path) -> list[dict[str, Any]]:
    if not _is_active_envelope(path):
        return [_file_record(path, source="supplemental_manifest", full_hash=True)]
    active = json.loads(path.read_text(encoding="utf-8"))
    root = path.parent.parent.resolve()
    evidence = _active_file(root, active, "evidence_manifest_path")
    parquet = _active_file(root, active, "parquet_path")
    materialized_json = _active_file(root, active, "json_path")
    for label, target, key in (
        ("evidence manifest", evidence, "evidence_manifest_sha256"),
        ("materialized parquet", parquet, "parquet_sha256"),
        ("materialized json", materialized_json, "json_sha256"),
    ):
        expected = active.get(key)
        if not isinstance(expected, str) or _sha256_file(target) != expected.lower():
            raise ValueError(f"active {label} hash mismatch: {target}")

    payload = json.loads(materialized_json.read_text(encoding="utf-8"))
    immutable = {
        "format_version": payload.get("format_version"),
        "evidence_manifest_id": payload.get("evidence_manifest_id"),
        "rows": payload.get("rows"),
    }
    output_id = _canonical_sha256(immutable)
    if payload.get("output_id") != output_id or active.get("output_id") != output_id:
        raise ValueError("active output_id does not bind materialized rows")
    rows = payload.get("rows")
    row_count = active.get("row_count")
    if not isinstance(rows, list) or not isinstance(row_count, int) or len(rows) != row_count:
        raise ValueError("active row_count does not match materialized json")
    if pq is None:
        raise ValueError("pyarrow is required to validate active supplemental parquet")
    parquet_rows = pq.read_table(parquet).to_pylist()
    if len(parquet_rows) != row_count or _rows_digest(parquet_rows) != _rows_digest(rows):
        raise ValueError("active materialized parquet rows do not match json rows")
    evidence_payload = json.loads(evidence.read_text(encoding="utf-8"))
    if evidence_payload.get("manifest_id") != active.get("evidence_manifest_id"):
        raise ValueError("active evidence_manifest_id mismatch")
    return [
        _file_record(path, source="supplemental_active_pointer", full_hash=True),
        _file_record(evidence, source="supplemental_evidence_manifest", full_hash=True),
        _file_record(parquet, source="supplemental_actions_parquet", full_hash=True),
        _file_record(materialized_json, source="supplemental_actions_json", full_hash=True),
    ]


def _active_file(root: Path, active: Mapping[str, Any], key: str) -> Path:
    value = active.get(key)
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError(f"active manifest has invalid {key}")
    target = (root / value).resolve()
    if root not in target.parents or not target.is_file():
        raise ValueError(f"active manifest target is missing or escapes root: {key}")
    return target


def load_waived_securities(path: Path | str) -> tuple[str, ...]:
    """Load the auditable waiver list; a present malformed file is fatal."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid waiver manifest: {source}") from exc
    securities = value.get("securities") if isinstance(value, Mapping) else None
    if not isinstance(securities, list) or not all(
        isinstance(item, str) and item for item in securities
    ):
        raise ValueError(f"waiver manifest must contain a securities array: {source}")
    if len(securities) != len(set(securities)):
        raise ValueError(f"waiver manifest contains duplicate securities: {source}")
    return tuple(securities)


def _validate_waiver_file(path: Path) -> None:
    load_waived_securities(path)


def _rows_digest(rows: Any) -> str:
    if not isinstance(rows, list):
        rows = list(rows)
    normalized = sorted(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str) for row in rows
    )
    return hashlib.sha256("\n".join(normalized).encode("utf-8")).hexdigest()


def stock_15min_coverage(data_root: Path | str = DEFAULT_DATA_ROOT) -> dict[str, Any]:
    """Metadata-only coverage inventory for main-board 15-minute files."""
    directory = Path(data_root) / "股票数据/行情数据/stock_15min"
    files = sorted(directory.glob("*.parquet")) if directory.exists() else []
    codes = sorted(normalize_security_code(path.stem) for path in files if _safe_mainboard(path.stem))
    by_exchange = {exchange: sum(code.endswith(f".{exchange}") for code in codes) for exchange in ("SH", "SZ")}
    date_ranges = [_parquet_date_range(path) for path in files if _safe_mainboard(path.stem)]
    usable_ranges = [item for item in date_ranges if item]
    return {
        "directory": str(directory),
        "mainboard_file_count": len(codes),
        "codes": codes,
        "by_exchange": by_exchange,
        "date_range": {
            "min": min((item["min"] for item in usable_ranges), default=None),
            "max": max((item["max"] for item in usable_ranges), default=None),
        },
    }


def _safe_mainboard(value: str) -> bool:
    try:
        return is_mainboard(value)
    except ValueError:
        return False


def _first_mib_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.sha256(handle.read(HASH_BYTES)).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _parquet_date_range(path: Path) -> dict[str, str] | None:
    if pq is None:
        return None
    return _date_range_from_metadata(pq.ParquetFile(path).metadata)


def _date_range_from_metadata(metadata: Any) -> dict[str, str] | None:
    names = [metadata.schema.column(i).name for i in range(metadata.num_columns)]
    candidates = [i for i, name in enumerate(names) if name.lower() in DATE_COLUMN_CANDIDATES]
    if not candidates:
        return None
    index = candidates[0]
    minimum: Any = None
    maximum: Any = None
    for group_index in range(metadata.num_row_groups):
        statistics = metadata.row_group(group_index).column(index).statistics
        if statistics is None or not statistics.has_min_max:
            continue
        minimum = statistics.min if minimum is None or statistics.min < minimum else minimum
        maximum = statistics.max if maximum is None or statistics.max > maximum else maximum
    if minimum is None:
        return None
    return {"column": names[index], "min": _json_scalar(minimum), "max": _json_scalar(maximum)}


def _json_scalar(value: Any) -> str:
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    body = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a deterministic local Parquet catalog manifest")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--factor-root", type=Path, default=DEFAULT_FACTOR_ROOT)
    parser.add_argument("--coverage", action="store_true", help="print 15-minute main-board coverage")
    args = parser.parse_args(argv)
    result = stock_15min_coverage(args.data_root) if args.coverage else build_snapshot(args.data_root, args.factor_root)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
