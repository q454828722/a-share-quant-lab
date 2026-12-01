from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from contracts.models import ExecutionPhase, OrderIntent, SecurityId, Side
from reporting.output import ArtifactWriter


def test_artifact_writer_persists_corporate_action_applications(tmp_path: Path) -> None:
    result = SimpleNamespace(
        run_id="audit-run",
        snapshot_id="snapshot",
        plans=(),
        fills=(),
        rejections=(),
        equity=(),
        metrics={},
        corporate_action_applications=(
            {"action_id": "rights-1", "disposition": "declined_by_policy"},
        ),
        order_intents=(
            OrderIntent("plan-1-order-1", datetime(2024, 1, 1, 9, 35), SecurityId("600000.SH"),
                        Side.BUY, 100, ExecutionPhase.BUY, plan_id="plan-1"),
        ),
    )
    location = ArtifactWriter(tmp_path).write(result)
    rows = json.loads(
        (location / "corporate_action_applications.json").read_text(encoding="utf-8")
    )
    assert rows == [{"action_id": "rights-1", "disposition": "declined_by_policy"}]
    orders = json.loads((location / "orders.json").read_text(encoding="utf-8"))
    assert orders[0]["order_id"] == "plan-1-order-1"
    assert orders[0]["plan_id"] == "plan-1"


def test_frozenset_is_rendered_in_sorted_stable_order() -> None:
    from contracts.models import CorporateActionKind
    from reporting.output import _jsonable

    text = _jsonable(frozenset({CorporateActionKind.CASH_DIVIDEND, CorporateActionKind.BONUS_ISSUE}))
    assert text.index("BONUS_ISSUE") < text.index("CASH_DIVIDEND")
    assert text.startswith("frozenset({") and _jsonable(frozenset()) == "frozenset()"


def test_single_member_frozenset_text_equals_str() -> None:
    from contracts.models import CorporateActionKind
    from reporting.output import _jsonable

    fs = frozenset({CorporateActionKind.CASH_DIVIDEND})
    assert _jsonable(fs) == str(fs)


def test_plans_export_keeps_the_monthly_stock_list_without_the_defensive_etf(
    tmp_path: Path,
) -> None:
    from datetime import date

    from contracts.models import TargetPlan, TargetPosition

    etf = SecurityId("511010.SH")
    stock = SecurityId("600000.SH")
    plan = TargetPlan(
        date(2024, 1, 2), date(2023, 12, 29),
        (TargetPosition(stock, 1, 100, 100, 10.0, 0.5),
         TargetPosition(etf, 2, 100, 100, 100.0, 0.0)),
        1, False,
        {"defensive_target_security": etf.code, "defensive_target_shares": 100,
         "defensive_reference_price": 100.0},
    )
    result = SimpleNamespace(
        run_id="plans-run", snapshot_id="snapshot", plans=(plan,), fills=(), rejections=(),
        equity=(), metrics={}, corporate_action_applications=(), order_intents=(),
    )
    location = ArtifactWriter(tmp_path).write(result)
    rows = json.loads((location / "plans.json").read_text(encoding="utf-8"))
    exported = rows[0]["targets"]
    assert [item["security"]["code"] for item in exported] == [stock.code]
    # The defensive size remains auditable in diagnostics; no new column is added.
    assert rows[0]["diagnostics"]["defensive_target_shares"] == 100
