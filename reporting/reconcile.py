"""Reconcile a local run against the exported JoinQuant reference.

This module intentionally compares *observable behaviour*, not implementation
internals.  A JoinQuant export is useful evidence, but is not treated as a
golden, point-for-point result: every remaining sentinel difference must be
explained by a documented category.
"""
from __future__ import annotations

import csv
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from contracts.models import FillEvent, TargetPlan
from warehouse.catalog import normalize_security_code

DIFFERENCE_CLASSES = (
    "factor_definition", "data_source", "corporate_action", "15m_time_mapping", "cost", "lot_size", "unclassified",
)


@dataclass(frozen=True)
class JoinQuantBaseline:
    returns: tuple[Mapping[str, object], ...]
    positions: tuple[Mapping[str, object], ...]
    transactions: tuple[Mapping[str, object], ...]

    @property
    def dates(self) -> tuple[date, ...]:
        values: set[date] = set()
        for row in (*self.returns, *self.positions, *self.transactions):
            value = _row_date(row)
            if value is not None:
                values.add(value)
        return tuple(sorted(values))

    @property
    def final_portfolio_value(self) -> float | None:
        dated_rows = [(row, _row_date(row)) for row in self.positions]
        rows = [(row, value) for row, value in dated_rows if value is not None]
        if not rows:
            return None
        final_day = max(value for _, value in rows)
        values = [
            _number(row, "value", "market_value", "市值", "市值/价值", "市值/净值")
            for row, value in rows
            if value == final_day
        ]
        known = [item for item in values if item is not None]
        return sum(known) if known else None


@dataclass(frozen=True)
class ReconciliationDifference:
    month: date
    subject: str
    detail: str
    classification: str = "unclassified"

    def __post_init__(self) -> None:
        if self.classification not in DIFFERENCE_CLASSES:
            raise ValueError(f"unknown reconciliation class: {self.classification}")


@dataclass(frozen=True)
class ReconciliationReport:
    baseline_final_portfolio_value: float | None
    sentinel_months: tuple[date, ...]
    differences: tuple[ReconciliationDifference, ...]

    @property
    def unclassified(self) -> tuple[ReconciliationDifference, ...]:
        return tuple(item for item in self.differences if item.classification == "unclassified")

    @property
    def passed(self) -> bool:
        return not self.unclassified

    def require_explained(self) -> None:
        if self.unclassified:
            sample = "; ".join(f"{x.month}: {x.subject} ({x.detail})" for x in self.unclassified[:5])
            raise AssertionError(f"unclassified sentinel differences: {sample}")

    def as_dict(self) -> dict[str, object]:
        return {"passed": self.passed, "baseline_final_portfolio_value": self.baseline_final_portfolio_value,
                "sentinel_months": [x.isoformat() for x in self.sentinel_months],
                "differences": [x.__dict__ for x in self.differences]}


def read_joinquant_csv(path: Path | str) -> tuple[Mapping[str, object], ...]:
    """Read an exported JoinQuant CSV (GB18030) and canonicalise its common fields."""
    with Path(path).open("r", encoding="gb18030", newline="") as stream:
        rows = csv.DictReader(stream)
        return tuple(_canonical_row(row) for row in rows)


def read_joinquant_baseline(directory: Path | str) -> JoinQuantBaseline:
    """Read ``result_1.csv``, ``position.csv`` and ``transaction.csv`` from *directory*."""
    root = Path(directory)
    return JoinQuantBaseline(
        read_joinquant_csv(_find_export(root, "result_1")),
        read_joinquant_csv(_find_export(root, "position")),
        read_joinquant_csv(_find_export(root, "transaction")),
    )


def select_sentinel_months(dates: Iterable[date], minimum: int = 12) -> tuple[date, ...]:
    """Choose evenly spaced, deterministic months; require enough reference history."""
    months = sorted({date(item.year, item.month, 1) for item in dates})
    if len(months) < minimum:
        raise ValueError(f"baseline has {len(months)} months; at least {minimum} are required")
    if len(months) == minimum:
        return tuple(months)
    indexes = {round(i * (len(months) - 1) / (minimum - 1)) for i in range(minimum)}
    return tuple(months[i] for i in sorted(indexes))


def reconcile(
    baseline: JoinQuantBaseline,
    *,
    plans: Sequence[TargetPlan] = (),
    fills: Sequence[FillEvent] = (),
    equity: Sequence[Mapping[str, object]] = (),
    classifications: Mapping[object, str] | None = None,
    minimum_months: int = 12,
) -> ReconciliationReport:
    """Compare local plans, fills and equity at sentinel months.

    ``classifications`` may key a category by ``(month, subject)``, subject, or
    month.  This deliberately makes review annotations easy to keep in a small
    hand-authored manifest.  Equality is not required; unexplained differences
    are the only failure condition.
    """
    sentinel = select_sentinel_months(baseline.dates, minimum_months)
    baseline_by_month = _group_month(baseline.transactions)
    position_by_month = _group_month(baseline.positions)
    local_fills = _group_month(_fill_row(item) for item in fills)
    local_plans = _plans_by_month(plans)
    local_equity = _group_month(equity)
    differences: list[ReconciliationDifference] = []
    for month in sentinel:
        for subject, expected, actual in (
            ("plans", position_by_month.get(month, ()), local_plans.get(month, ())),
            ("fills", baseline_by_month.get(month, ()), local_fills.get(month, ())),
            ("equity", _equity_at_month(baseline.returns, month), _equity_at_month(local_equity.get(month, ()), month)),
        ):
            if _signature(expected) != _signature(actual):
                detail = f"JoinQuant={_signature(expected)!r}; local={_signature(actual)!r}"
                differences.append(ReconciliationDifference(month, subject, detail, _classification(classifications, month, subject)))
    return ReconciliationReport(baseline.final_portfolio_value, sentinel, tuple(differences))


def _find_export(root: Path, stem: str) -> Path:
    exact = root / f"{stem}.csv"
    if exact.exists():
        return exact
    matches = sorted(root.glob(f"{stem}*.csv"))
    if not matches:
        raise FileNotFoundError(exact)
    return matches[0]


def _canonical_row(row: Mapping[str, str]) -> Mapping[str, object]:
    result: dict[str, object] = {str(key).strip().lower(): value.strip() for key, value in row.items() if key is not None}
    for key in ("code", "security", "stock", "证券代码", "股票代码", "标的"):
        value = _lookup(result, key)
        if value:
            raw = str(value)
            match = re.search(r"(\d{6}\.(?:XSHG|XSHE|SH|SZ|BJ))", raw, re.IGNORECASE)
            try: result["security_id"] = normalize_security_code(match.group(1) if match else raw)
            except ValueError: pass
            break
    value = _lookup(result, "date", "datetime", "time", "日期", "时间")
    if value:
        parsed = _parse_date(str(value))
        if parsed: result["date"] = parsed
    return result


def _lookup(row: Mapping[str, object], *names: str) -> object | None:
    wanted = {name.lower() for name in names}
    return next((value for key, value in row.items() if key.lower() in wanted and value not in (None, "")), None)


def _parse_date(value: str) -> date | None:
    value = value.strip().replace("/", "-")
    for parser in (date.fromisoformat, lambda x: datetime.strptime(x, "%Y-%m-%d %H:%M:%S").date(), lambda x: datetime.strptime(x, "%Y%m%d").date()):
        try: return parser(value)
        except ValueError: pass
    return None


def _row_date(row: Mapping[str, object]) -> date | None:
    value = row.get("date") or _lookup(row, "date", "datetime", "日期", "时间")
    return value if isinstance(value, date) else _parse_date(str(value)) if value else None


def _number(row: Mapping[str, object], *names: str) -> float | None:
    value = _lookup(row, *names)
    try: return float(str(value).replace(",", "")) if value is not None else None
    except ValueError: return None


def _group_month(rows: Iterable[Mapping[str, object]]) -> dict[date, tuple[Mapping[str, object], ...]]:
    output: dict[date, list[Mapping[str, object]]] = {}
    for row in rows:
        item = _row_date(row)
        if item: output.setdefault(date(item.year, item.month, 1), []).append(row)
    return {key: tuple(value) for key, value in output.items()}


def _fill_row(fill: FillEvent) -> Mapping[str, object]:
    return {"date": fill.timestamp.date(), "security_id": fill.security.code, "side": fill.side.value, "shares": fill.shares, "price": fill.price}


def _plans_by_month(plans: Sequence[TargetPlan]) -> dict[date, tuple[Mapping[str, object], ...]]:
    output: dict[date, list[Mapping[str, object]]] = {}
    for plan in plans:
        month = date(plan.signal_date.year, plan.signal_date.month, 1)
        # The reference export compares the monthly *stock* target list.  The
        # defensive ETF is an execution leg, not a selected stock candidate.
        defensive = plan.diagnostics.get("defensive_target_security")
        targets = (
            target for target in plan.targets
            if not (isinstance(defensive, str) and target.security.code == defensive)
        )
        output.setdefault(month, []).extend({"security_id": target.security.code, "shares": target.executable_shares} for target in targets)
    return {key: tuple(value) for key, value in output.items()}


def _equity_at_month(rows: Sequence[Mapping[str, object]], month: date) -> object:
    candidates = [row for row in rows if _row_date(row) and date(_row_date(row).year, _row_date(row).month, 1) == month]  # type: ignore[union-attr]
    return candidates[-1] if candidates else ()


def _signature(value: object) -> object:
    if isinstance(value, Mapping):
        return tuple(sorted((str(k), str(v)) for k, v in value.items() if str(k).lower() not in {"date", "datetime", "time", "index"}))
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return tuple(sorted((_signature(item) for item in value), key=repr))
    return value


def _classification(values: Mapping[object, str] | None, month: date, subject: str) -> str:
    if not values: return "unclassified"
    value = values.get((month, subject), values.get(subject, values.get(month, "unclassified")))
    return str(value)
