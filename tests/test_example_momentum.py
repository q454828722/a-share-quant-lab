"""Example strategy: ranking, as-of red line, exclusions, and a full run through the engine."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

import strategies
from contracts.models import FactorSnapshot, SecurityId, StrategyParams
from contracts.strategy import FeatureAccessor, FutureDataError, StrategyContext
from strategies.example_momentum import MomentumOptions, MomentumStrategy
from strategies.example_momentum.strategy import momentum

ASOF = date(2024, 1, 31)
GOOD = {"has_asof_market_row": True, "is_st": False, "suspend_type": None, "listed_days": 500,
        "liquid_days_20d": 20, "avg_amount_20d_yuan": 50_000_000.0}
# code -> daily growth; higher growth = higher momentum
UNIVERSE = {"600001.SH": 0.010, "600002.SH": 0.004, "600003.SH": -0.002, "600004.SH": 0.007}


def _sessions(asof: date, count: int) -> list[date]:
    days: list[date] = []
    day = asof
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day)
        day -= timedelta(days=1)
    return sorted(days)


class _Port:
    """Fake feature port that records every (feature, asof) request it serves."""

    def __init__(self, extra: Mapping[str, Mapping[str, Any]] | None = None) -> None:
        self.requests: list[tuple[str, date]] = []
        self.extra = dict(extra or {})

    def feature(self, name: str, asof: date, securities: Sequence[SecurityId] | None = None, **options: Any) -> Any:
        self.requests.append((name, asof))
        if name == "factor_snapshot":
            rows = {code: dict(GOOD) for code in UNIVERSE} | {code: {**GOOD, **values} for code, values in self.extra.items()}
            return tuple(FactorSnapshot(SecurityId(code), asof + timedelta(days=1), asof, values)
                         for code, values in rows.items())
        if name == "daily_close":
            out = {}
            for security in securities or ():
                growth = UNIVERSE.get(security.code)
                if growth is None:
                    continue
                price, closes = 10.0, {}
                for day in _sessions(asof, options["sessions"]):
                    price *= 1.0 + growth
                    closes[day] = price
                out[security.code] = closes
            return out
        raise KeyError(name)


def _context(port: _Port) -> StrategyContext:
    return StrategyContext(ASOF, ASOF + timedelta(days=1), (), False, FeatureAccessor(port, ASOF))


def _strategy(**params: Any) -> MomentumStrategy:
    base = {"target_count": 2, "minimum_valid_targets": 2}
    return MomentumStrategy(StrategyParams(**(base | params)), MomentumOptions(lookback_sessions=10, skip_sessions=2))


def test_highest_momentum_is_selected_at_equal_weight() -> None:
    selection = _strategy().select(_context(_Port()))
    assert [item.security.code for item in selection.selected] == ["600001.SH", "600004.SH"]
    assert all(item.weight is None and item.shares is None for item in selection.selected)
    assert selection.valid_candidate_count == 4 and not selection.keep_existing


def test_every_request_is_dated_at_the_asof_date() -> None:
    port = _Port()
    _strategy().select(_context(port))
    assert {name for name, _ in port.requests} == {"factor_snapshot", "daily_close"}
    assert all(asof == ASOF for _, asof in port.requests)


def test_asking_for_a_later_date_fails() -> None:
    accessor = FeatureAccessor(_Port(), ASOF)
    with pytest.raises(FutureDataError):
        accessor.get("factor_snapshot", ASOF + timedelta(days=1))


def test_untradable_rows_and_short_history_are_excluded_with_reasons() -> None:
    port = _Port({"600009.SH": {"is_st": True}, "300001.SZ": {}, "600010.SH": {"avg_amount_20d_yuan": 1.0},
                  "600011.SH": {}})  # 600011 has no price history
    selection = _strategy().select(_context(port))
    reasons = {security.code: why for security, why in (selection.exclusions or {}).items()}
    assert reasons["600009.SH"] == ("st",)
    assert reasons["300001.SZ"] == ("not_mainboard",)
    assert reasons["600010.SH"] == ("adv",)
    assert reasons["600011.SH"] == ("price_history",)
    assert selection.valid_candidate_count == 4


def test_too_few_candidates_keeps_the_existing_portfolio() -> None:
    selection = _strategy(target_count=10, minimum_valid_targets=5).select(_context(_Port()))
    assert selection.selected == () and selection.keep_existing
    assert selection.reason == "insufficient_valid_candidates"


def test_momentum_skips_the_most_recent_sessions_and_needs_full_history() -> None:
    days = _sessions(ASOF, 11)
    closes = {day: float(index + 10) for index, day in enumerate(days)}   # 10, 11, ..., 20
    assert momentum(closes, ASOF, 10, 0) == pytest.approx(20 / 10 - 1)
    assert momentum(closes, ASOF, 10, 2) == pytest.approx(18 / 10 - 1)
    assert momentum({day: closes[day] for day in days[1:]}, ASOF, 10, 0) is None
    later = {**closes, ASOF + timedelta(days=1): 1_000.0}                  # a close after as-of is never used
    assert momentum(later, ASOF, 10, 0) == pytest.approx(20 / 10 - 1)


def test_options_are_validated_and_registered_by_name() -> None:
    assert "example_momentum" in strategies.available()
    assert strategies.resolve_options("example_momentum", {"lookback_sessions": 60}) == {
        "lookback_sessions": 60, "skip_sessions": 20}
    with pytest.raises(ValueError):
        MomentumOptions(lookback_sessions=10, skip_sessions=10)
    with pytest.raises((TypeError, ValueError)):
        strategies.resolve_options("example_momentum", {"no_such_option": 1})


def test_quickstart_runs_end_to_end(tmp_path: Path) -> None:
    path = Path(__file__).resolve().parents[1] / "examples" / "quickstart.py"
    spec = importlib.util.spec_from_file_location("quickstart", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["quickstart"] = module
    spec.loader.exec_module(module)
    result, location = module.run(date(2023, 1, 3), date(2023, 6, 30), tmp_path)
    assert len(result.plans) == 6 and result.fills
    assert all(len(plan.targets) <= 10 for plan in result.plans)
    assert all(fill.shares % 100 == 0 for fill in result.fills)            # board lots
    # The daily conservation check raises on any cash/holding mismatch, so finishing the run is the assertion.
    assert result.equity[-1]["equity"] > 0
    assert (Path(location) / "report.html").is_file() and (Path(location) / "equity.csv").is_file()
