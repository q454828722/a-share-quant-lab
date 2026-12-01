from dataclasses import dataclass
from datetime import date

from contracts.models import FactorSnapshot, SecurityId, StrategyParams
from strategy_core.portfolio import TargetPlanner


@dataclass(frozen=True)
class _Candidate:
    """Smallest object the planner accepts: a security plus the snapshot it was ranked from."""

    snapshot: FactorSnapshot

    @property
    def security(self) -> SecurityId:
        return self.snapshot.security


def _candidate(code: str) -> _Candidate:
    return _Candidate(FactorSnapshot(SecurityId(code), date(2024, 1, 2), date(2024, 1, 1), {}))


def test_planner_caps_budget_and_uses_lots() -> None:
    params = StrategyParams(target_count=2, minimum_valid_targets=1, cash_buffer_ratio=.1, max_single_weight=.7)
    plan = TargetPlanner(params).plan([_candidate("600000.SH"), _candidate("000001.SZ")],
                                      {"600000.SH": 11, "000001.SZ": 13}, 100_000)
    assert all(t.executable_shares % 100 == 0 for t in plan.targets)
    assert sum(t.executable_shares * t.reference_price for t in plan.targets) <= 90_000


def test_expensive_candidate_is_skipped_and_later_candidate_backfills() -> None:
    params = StrategyParams(target_count=2, minimum_valid_targets=1, max_single_weight=.2)
    plan = TargetPlanner(params).plan([_candidate("600000.SH"), _candidate("000001.SZ"), _candidate("002001.SZ")],
                                      {"600000.SH": 1_000, "000001.SZ": 10, "002001.SZ": 10}, 10_000)
    assert [item.security.code for item in plan.targets] == ["000001.SZ", "002001.SZ"]
    assert plan.targets[0].signal_shares >= plan.targets[0].executable_shares


def test_missing_reference_prices_keep_existing_portfolio() -> None:
    params = StrategyParams(target_count=2, minimum_valid_targets=2)
    plan = TargetPlanner(params).plan(
        [_candidate("600000.SH"), _candidate("000001.SZ")],
        {},
        10_000,
        signal_date=date(2024, 1, 2),
        asof_date=date(2024, 1, 1),
    )

    assert plan.keep_existing is True
    assert plan.targets == ()
    assert plan.diagnostics["reason"] == "insufficient_executable_candidates"
