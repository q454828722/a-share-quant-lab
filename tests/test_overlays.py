"""Overlay equivalence: new portfolio classes vs. outputs recorded from the pre-refactor runner."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from contracts.models import StrategyParams
from portfolio import (
    DrawdownOverlay,
    HybridOverlay,
    MarketVolOverlay,
    OverlayContext,
    PortfolioVolOverlay,
    TrendOverlay,
    exposure_for,
    overlay_for,
)
from tests.overlay_cases import INITIAL_CASH, build_market, security_list

_CASES: list[dict[str, Any]] = json.loads(
    (Path(__file__).parent / "fixtures" / "overlay_cases.json").read_text(encoding="utf-8")
)
_DIRECT = {
    "vol": MarketVolOverlay, "drawdown": DrawdownOverlay, "trend": TrendOverlay,
    "portfolio_vol": PortfolioVolOverlay,
}


def _evaluate(case: dict[str, Any]) -> dict[str, Any]:
    params = StrategyParams(**case["params"])
    market, calls = build_market(case["market"])
    diagnostics: list[dict[str, Any]] = []

    def record(kind: str, value: date, **details: Any) -> None:
        diagnostics.append({"kind": kind, "date": value.isoformat(), **details})

    ctx = OverlayContext(
        asof=date.fromisoformat(case["asof"]), params=params, market_data=market, record=record,
        formal=case["formal"], equity_history=case["equity"],
        initial_cash=case.get("initial_cash", INITIAL_CASH), securities=security_list(case["securities"]),
    )
    kind = case["overlay"]
    try:
        if kind in _DIRECT:
            value = _DIRECT[kind]().exposure(ctx)
        elif kind == "hybrid":
            value = exposure_for(ctx, selection_based=False)
        elif kind == "dispatch":
            value = exposure_for(ctx)
        else:
            value = exposure_for(ctx, selection_based=False)
        result: dict[str, Any] = {"value": value}
    except Exception as exc:
        result = {"error": [type(exc).__name__, str(exc)]}
    return {**result, "diagnostics": diagnostics, "calls": calls}


@pytest.mark.parametrize("case", _CASES, ids=[c["id"] for c in _CASES])
def test_overlay_matches_pre_refactor_runner(case: dict[str, Any]) -> None:
    got = _evaluate(case)
    want = case["expected"]
    assert got.keys() == want.keys()
    assert got["diagnostics"] == want["diagnostics"]
    assert got["calls"] == want["calls"]
    if "error" in want:
        assert got["error"] == want["error"]
    else:
        assert got["value"] == want["value"]
        assert type(got["value"]) is type(want["value"])


def test_every_overlay_has_enough_samples() -> None:
    counts: dict[str, int] = {}
    for case in _CASES:
        counts[case["overlay"]] = counts.get(case["overlay"], 0) + 1
    for name in ("vol", "drawdown", "trend", "hybrid", "portfolio_vol"):
        assert counts[name] >= 20, name


def test_overlay_for_mapping() -> None:
    def pick(mode: Any, enabled: bool = True) -> type | None:
        overlay = overlay_for(StrategyParams(risk_mode=mode, vol_target_enabled=enabled))
        return None if overlay is None else type(overlay)

    assert pick("none") is None and pick("") is None and pick(None) is None and pick("foo") is None
    assert pick("vol") is MarketVolOverlay and pick("VOL") is MarketVolOverlay
    assert pick("vol", enabled=False) is None
    assert pick("Hybrid", enabled=False) is HybridOverlay
    assert pick("drawdown") is DrawdownOverlay and pick("trend") is TrendOverlay
    assert pick("PORTFOLIO_VOL") is PortfolioVolOverlay
