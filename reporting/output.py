"""Portable run artifacts and a small, dependency-light HTML report."""

from __future__ import annotations

import csv
import html
import json
import os
import platform
import shutil
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass, replace
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: _jsonable(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k.code if hasattr(k, "code") else k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, frozenset):
        # Same text as str(frozenset) but with members sorted, so the output is
        # stable across hash seeds (e.g. corporate_action_applications ``kinds``).
        members = sorted(value, key=repr)
        return "frozenset({" + ", ".join(repr(m) for m in members) + "})" if members else "frozenset()"
    return value


def _rows(value: Sequence[Any]) -> list[dict[str, Any]]:
    return [_jsonable(v) if isinstance(_jsonable(v), dict) else {"value": _jsonable(v)} for v in value]


def _public_plans(plans: Sequence[Any]) -> list[Any]:
    """Export the monthly stock target list; the defensive ETF stays in fills/orders.

    The CSV column set is unchanged.  The defensive plan target is removed from
    ``targets`` only because downstream front ends and the JoinQuant
    reconciliation compare stock lists; its diagnostics still record the
    defensive target size/reference price for audit.
    """
    output: list[Any] = []
    for plan in plans:
        defensive = getattr(plan, "diagnostics", {}).get("defensive_target_security")
        if isinstance(defensive, str) and getattr(plan, "targets", ()):
            plan = replace(
                plan,
                targets=tuple(t for t in plan.targets if t.security.code != defensive),
            )
        output.append(plan)
    return output


def environment() -> dict[str, str]:
    """Return stable, non-secret process provenance."""
    return {"python": sys.version, "platform": platform.platform(), "executable": sys.executable}


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(_jsonable(value), ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _write_table(directory: Path, name: str, values: Sequence[Any]) -> None:
    rows = _rows(values)
    _write_json(directory / f"{name}.json", rows)
    columns = sorted({key for row in rows for key in row})
    with (directory / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, default=str) if isinstance(value, (dict, list)) else value for key, value in row.items()})
    # Parquet is optional at runtime; JSON/CSV remain the portable contract.
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq.write_table(pa.Table.from_pylist(rows), directory / f"{name}.parquet")
    except Exception:  # An optional Parquet encoder must not make a run fail.
        pass


class ArtifactWriter:
    """Write a complete run directory atomically.

    An existing run is immutable. A fresh directory is published only after
    every artifact is present; failed writes never replace successful evidence.
    """

    def __init__(self, artifacts_root: Path | str = "artifacts") -> None:
        self.root = Path(artifacts_root)

    def write(
        self,
        result: Any,
        *,
        config: Mapping[str, Any] | None = None,
        snapshot: Mapping[str, Any] | Any | None = None,
        logs: Sequence[Mapping[str, Any]] = (),
    ) -> Path:
        run_id = str(getattr(result, "run_id", "run"))
        destination = self.root / run_id
        self.root.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(f"immutable run artifact already exists: {destination}")
        staging = Path(tempfile.mkdtemp(prefix=f".{run_id}.", dir=self.root))
        try:
            _write_json(staging / "config.json", config or {})
            _write_json(staging / "environment.json", environment())
            _write_json(staging / "snapshot.json", snapshot or {"snapshot_id": getattr(result, "snapshot_id", "")})
            _write_table(staging, "plans", _public_plans(list(getattr(result, "plans", ()))))
            # ``order_intents`` is the explicit contract field; retain the
            # historical ``orders`` alias for older result objects.
            raw_order_intents = getattr(result, "order_intents", None)
            if raw_order_intents is None:
                raw_order_intents = getattr(result, "orders", ())
            order_intents: Sequence[Any] = (
                raw_order_intents
                if isinstance(raw_order_intents, (list, tuple))
                else ()
            )
            _write_table(staging, "orders", list(order_intents))
            _write_table(staging, "fills", list(getattr(result, "fills", ())))
            _write_table(staging, "rejections", list(getattr(result, "rejections", ())))
            _write_table(
                staging,
                "corporate_action_applications",
                list(getattr(result, "corporate_action_applications", ())),
            )
            _write_table(staging, "equity", list(getattr(result, "equity", ())))
            _write_json(staging / "metrics.json", getattr(result, "metrics", {}))
            _write_json(staging / "metadata.json", getattr(result, "metadata", {}))
            with (staging / "events.jsonl").open("w", encoding="utf-8") as handle:
                for event in logs:
                    handle.write(json.dumps(_jsonable(event), ensure_ascii=False, sort_keys=True, default=str) + "\n")
            _write_json(staging / "status.json", {"status": "success", "run_id": run_id, "completed_at": datetime.now().astimezone().isoformat()})
            generate_html_report(staging)
            # Atomic rename refuses an existing nonempty directory, including
            # a competing completed writer. Never delete historical evidence.
            os.rename(staging, destination)
            return destination
        except Exception as exc:
            shutil.rmtree(staging, ignore_errors=True)
            failed = self.root / f"{run_id}.failed"
            failed.mkdir(parents=True, exist_ok=True)
            _write_json(failed / "status.json", {"status": "failed", "run_id": run_id, "error": str(exc)})
            raise


def write_run_artifacts(result: Any, artifacts_root: Path | str = "artifacts", **kwargs: Any) -> Path:
    return ArtifactWriter(artifacts_root).write(result, **kwargs)


def generate_html_report(run_directory: Path | str, output: Path | str | None = None) -> Path:
    """Create a standalone report from metrics and the equity JSON artifact."""
    directory = Path(run_directory)
    target = Path(output) if output else directory / "report.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = directory / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    equity_path = directory / "equity.json"
    equity = json.loads(equity_path.read_text(encoding="utf-8")) if equity_path.exists() else []
    metadata_path = directory / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    assumptions = metadata.get("research_assumptions", {})
    notes = ""
    if metadata.get("run_mode") == "personal_research":
        tax_model = assumptions.get("account_tax_model", "unknown")
        tax_label = {"flat_withholding": "固定预提税率模拟", "cn_individual_fifo": "个人持有期税务模拟"}.get(tax_model, tax_model)
        notes = ("<h2>运行说明</h2><p>个人历史研究；允许复算已使用的历史区间，不标作新的样本外结果。</p>"
                 "<p>税费口径：" + html.escape(str(tax_label)) +
                 "；预提税率 " + html.escape(str(assumptions.get("dividend_withholding_rate"))) +
                 "；过户费率 " + html.escape(str(assumptions.get("transfer_fee_rate"))) + "。</p>")
        if assumptions.get("benchmark_complete") is False:
            metrics = {key: value for key, value in metrics.items() if key not in {"benchmark_return", "excess_return"}}
            notes += "<p>基准数据不完整，本报告不展示基准及超额收益。</p>"
        diagnostics = metadata.get("runtime_diagnostics", [])
        if diagnostics:
            notes += ("<details><summary>运行记录（" + str(len(diagnostics)) + "条）</summary><pre>" +
                      html.escape(json.dumps(diagnostics, ensure_ascii=False, indent=2)) + "</pre></details>")
    metric_rows = "".join(f"<tr><th>{html.escape(str(key))}</th><td>{html.escape(str(value))}</td></tr>" for key, value in metrics.items())
    points = "\n".join(html.escape(json.dumps(row, ensure_ascii=False, default=str)) for row in equity[-20:])
    target.write_text(
        "<!doctype html><meta charset=utf-8><title>Backtest report</title>"
        "<style>body{font:15px system-ui;margin:2rem;max-width:900px}th{text-align:left;padding-right:2rem}pre{background:#f6f8fa;padding:1rem;overflow:auto}</style>"
        "<h1>Backtest report</h1>" + notes + "<h2>Metrics</h2><table>" + metric_rows + "</table>"
        "<h2>Recent equity observations</h2><pre>" + points + "</pre>", encoding="utf-8"
    )
    return target
