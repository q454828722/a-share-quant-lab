"""Point-in-time marts built from the immutable local Parquet lake.

The factor pipeline already materializes the expensive, versioned PIT join.  This
module deliberately does *not* rebuild it from financial statement files: the
``monthly_factors`` parquet dataset is the research mart of record.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .catalog import DEFAULT_FACTOR_ROOT, latest_factor_run

FROZEN_RUN_ID = "20260731T201245"
FROZEN_FACTOR_ROWS = 668_815
FROZEN_FACTOR_MONTHS = 175


@dataclass(frozen=True)
class MartSources:
    """Location of the authoritative materialized factor output."""

    factor_run: Path

    @classmethod
    def latest(cls, factor_root: Path | str = DEFAULT_FACTOR_ROOT) -> MartSources:
        run = latest_factor_run(factor_root)
        if run is None:
            raise FileNotFoundError(f"no factor run under {factor_root}")
        return cls(run)

    @property
    def monthly_factors(self) -> Path:
        return self.factor_run / "monthly_factors"


@dataclass(frozen=True)
class FactorMartReport:
    run_id: str
    row_count: int
    month_count: int
    signal_after_asof_violations: int
    announcement_after_asof_violations: int

    @property
    def passed(self) -> bool:
        return not (self.signal_after_asof_violations or self.announcement_after_asof_violations)


def build_mart_views(connection: Any, sources: MartSources | None = None, *, validate: bool = True) -> FactorMartReport:
    """Create a temporary ``factor_monthly_pit`` view and validate its PIT keys.

    ``connection`` is caller-owned and may be a read-only DuckDB connection.  No
    persistent tables are created.  A generic alias, ``monthly_factor_mart``, is
    retained for SQL consumers.
    """
    source = sources or MartSources.latest()
    if not source.monthly_factors.is_dir():
        raise FileNotFoundError(source.monthly_factors)
    glob = str(source.monthly_factors / "**" / "*.parquet").replace("'", "''")
    relation = f"read_parquet('{glob}', hive_partitioning=true)"
    columns = _columns(connection, relation)
    signal = _required(columns, "signal_date")
    asof = _required(columns, "asof_date")
    connection.execute(f"CREATE OR REPLACE TEMP VIEW factor_monthly_pit AS SELECT * FROM {relation}")
    connection.execute("CREATE OR REPLACE TEMP VIEW monthly_factor_mart AS SELECT * FROM factor_monthly_pit")
    report = validate_factor_mart(connection, run_id=source.factor_run.name, signal_column=signal, asof_column=asof)
    if validate and not report.passed:
        raise ValueError(
            "factor PIT validation failed: "
            f"signal_date<=asof_date={report.signal_after_asof_violations}, "
            f"announcement_date>asof_date={report.announcement_after_asof_violations}"
        )
    return report


def validate_factor_mart(
    connection: Any,
    *,
    run_id: str = "",
    signal_column: str | None = None,
    asof_column: str | None = None,
) -> FactorMartReport:
    """Validate the point-in-time invariant of an already-built factor mart."""
    columns = _columns(connection, "factor_monthly_pit")
    signal = signal_column or _required(columns, "signal_date")
    asof = asof_column or _required(columns, "asof_date")
    row_count = int(connection.execute("SELECT count(*) FROM factor_monthly_pit").fetchone()[0])
    month_count = int(connection.execute(f"SELECT count(DISTINCT {_ident(signal)}) FROM factor_monthly_pit").fetchone()[0])
    signal_bad = int(connection.execute(
        f"SELECT count(*) FROM factor_monthly_pit WHERE TRY_CAST({_ident(signal)} AS DATE) <= TRY_CAST({_ident(asof)} AS DATE)"
    ).fetchone()[0])
    # The pipeline has several source-specific availability/announcement columns.
    # Check all of them rather than selecting an arbitrary vendor field.
    announcement_columns = [
        original for lowered, original in columns.items()
        if lowered != "asof_date" and ("ann_date" in lowered or "announce_date" in lowered or "announcement_date" in lowered)
    ]
    announcement_bad = 0
    for name in announcement_columns:
        announcement_bad += int(connection.execute(
            f"SELECT count(*) FROM factor_monthly_pit "
            f"WHERE TRY_CAST({_ident(name)} AS DATE) > TRY_CAST({_ident(asof)} AS DATE)"
        ).fetchone()[0])
    report = FactorMartReport(run_id, row_count, month_count, signal_bad, announcement_bad)
    if run_id == FROZEN_RUN_ID and (row_count != FROZEN_FACTOR_ROWS or month_count != FROZEN_FACTOR_MONTHS):
        raise ValueError(f"frozen factor run shape changed: rows={row_count}, months={month_count}")
    return report


def _columns(connection: Any, relation: str) -> Mapping[str, str]:
    return {str(row[0]).lower(): str(row[0]) for row in connection.execute(f"DESCRIBE SELECT * FROM {relation}").fetchall()}


def _required(columns: Mapping[str, str], *names: str) -> str:
    value = next((columns[name] for name in names if name in columns), None)
    if value is None:
        raise ValueError("factor mart source schema missing one of: " + ", ".join(names))
    return value


def _ident(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'
