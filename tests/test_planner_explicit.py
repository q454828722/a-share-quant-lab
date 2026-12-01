"""Explicit targets in ``TargetPlanner``: total-asset weights and frozen share counts."""

from __future__ import annotations

from datetime import date, datetime

import pytest

from contracts.models import PortfolioState, Position, SecurityId, StrategyParams
from contracts.strategy import SelectedSecurity, Selection
from strategy_core.domain import validate_target_plan
from strategy_core.portfolio import TargetPlanner

DATES = (date(2024, 4, 1), date(2024, 3, 29))
A, B, C = SecurityId("000001.SZ"), SecurityId("000002.SZ"), SecurityId("000003.SZ")
GOLD, NASDAQ = SecurityId("518880.SH"), SecurityId("513100.SH")
PRICES = {"000001.SZ": 10.0, "000002.SZ": 20.0, "000003.SZ": 5.0, "518880.SH": 4.0, "513100.SH": 1.3}
LEGACY_KEYS = ["budget", "invested_notional", "cash_buffer", "equal_weight_notional",
               "skipped_expensive_or_unfunded", "skipped_missing_reference_price"]


def _params(**values: object) -> StrategyParams:
    defaults: dict[str, object] = dict(target_count=2, minimum_valid_targets=1, cash_buffer_ratio=0.08,
                                       max_single_weight=0.07)
    defaults.update(values)
    return StrategyParams(**defaults)  # type: ignore[arg-type]


def _selection(*items: SelectedSecurity, **values: object) -> Selection:
    return Selection(tuple(items), sum(1 for i in items if i.weight is None and i.shares is None),
                     dates=DATES, **values)  # type: ignore[arg-type]


def _account(cash: float, **holdings: tuple[int, float]) -> PortfolioState:
    positions = {SecurityId(code.replace("_", ".")): Position(SecurityId(code.replace("_", ".")), shares, shares, price, price)
                 for code, (shares, price) in holdings.items()}
    return PortfolioState(datetime(2024, 4, 1, 9, 30), cash, positions)


def test_candidate_sequence_keeps_the_legacy_plan_exactly() -> None:
    # Values worked out by hand from the pre-change formula: budget 92,000, cap 7,000 per name.
    plan = TargetPlanner(_params()).plan(_selection(SelectedSecurity(A, 1.0), SelectedSecurity(B, 2.0)), PRICES, 100_000)
    assert [(t.security, t.rank, t.signal_shares, t.executable_shares, t.reference_price, t.score) for t in plan.targets] == [
        (A, 1, 700, 700, 10.0, 1.0), (B, 2, 300, 300, 20.0, 2.0)]
    assert list(plan.diagnostics) == LEGACY_KEYS
    assert plan.diagnostics["budget"] == 100_000 * (1.0 - (1.0 - (1.0 - 0.08) * 1.0))
    assert plan.diagnostics["cash_buffer"] == 100_000 - plan.diagnostics["budget"]
    assert plan.diagnostics["equal_weight_notional"] == 100_000 * 0.07
    assert plan.valid_candidate_count == 2 and plan.keep_existing is False
    kept = TargetPlanner(_params()).plan(Selection((), 0, keep_existing=True, dates=DATES), {}, 100_000)
    assert dict(kept.diagnostics) == {"reason": "insufficient_valid_candidates", "budget": 0.0}


def test_weight_is_total_asset_weight_rounded_to_the_nearest_lot() -> None:
    plan = TargetPlanner(_params()).plan(
        _selection(SelectedSecurity(A, 1.0), SelectedSecurity(GOLD, weight=0.15), SelectedSecurity(NASDAQ, weight=0.15)),
        PRICES, 100_000)
    by_code = {t.security.code: t for t in plan.targets}
    # 15,000 / 4.0 = 3,750 -> 3,700 or 3,800 are equally close: ties round down.
    assert by_code["518880.SH"].executable_shares == 3_700
    # 15,000 / 1.3 = 11,538.46 -> 11,500 (diff 50) beats 11,600 (diff 80).
    assert by_code["513100.SH"].executable_shares == 11_500
    assert [t.rank for t in plan.targets] == [1, 2, 3] and plan.targets[0].security == A
    assert plan.diagnostics["window_only_target_securities"] == ("518880.SH", "513100.SH")
    assert plan.diagnostics["frozen_target_securities"] == ()
    assert plan.valid_candidate_count == 3
    validate_target_plan(plan)


def test_weight_rounds_up_when_the_upper_lot_is_closer_and_skips_a_zero_lot() -> None:
    plan = TargetPlanner(_params()).plan(
        _selection(SelectedSecurity(A, 1.0), SelectedSecurity(GOLD, weight=0.0319), SelectedSecurity(NASDAQ, weight=0.0005)),
        PRICES, 100_000)
    by_code = {t.security.code: t for t in plan.targets}
    assert by_code["518880.SH"].executable_shares == 800  # 3,190 / 4 = 797.5
    assert "513100.SH" not in by_code  # 50 / 1.3 = 38 shares: below half a lot
    assert plan.diagnostics["explicit_zero_lot"] == ("513100.SH",)
    assert plan.valid_candidate_count == 2


def test_frozen_shares_are_copied_verbatim_and_marked_frozen() -> None:
    account = _account(50_000, **{"518880_SH": (12_345, 4.0)})
    plan = TargetPlanner(_params()).plan(
        _selection(SelectedSecurity(A, 1.0), SelectedSecurity(GOLD, shares=12_345), SelectedSecurity(NASDAQ, shares=0)),
        PRICES, account)
    by_code = {t.security.code: t for t in plan.targets}
    assert by_code["518880.SH"].executable_shares == by_code["518880.SH"].signal_shares == 12_345
    assert "513100.SH" not in by_code
    assert plan.diagnostics["frozen_target_securities"] == ("518880.SH",)
    assert plan.diagnostics["window_only_target_securities"] == ()


def test_explicit_items_do_not_use_target_count_cap_or_exposure() -> None:
    params = _params(target_count=1, max_single_weight=0.07)
    selection = _selection(SelectedSecurity(A, 1.0), SelectedSecurity(B, 2.0), SelectedSecurity(GOLD, weight=0.40))
    plan = TargetPlanner(params).plan(selection, PRICES, 100_000, risk_exposure=0.5)
    # target_count=1 truncates the equal-weight book only; 40% ignores the 7% cap and the 0.5 exposure.
    assert [t.security.code for t in plan.targets] == ["000001.SZ", "518880.SH"]
    assert plan.targets[1].executable_shares == 10_000
    assert plan.targets[0].executable_shares == 700
    # The equal-weight diagnostics only describe the equal-weight book.
    assert plan.diagnostics["invested_notional"] == pytest.approx(7_000.0)


def test_explicit_items_never_satisfy_or_trigger_the_minimum_target_rule() -> None:
    params = _params(target_count=2, minimum_valid_targets=2)
    only_one_equal = _selection(SelectedSecurity(A, 1.0), SelectedSecurity(GOLD, weight=0.15), SelectedSecurity(NASDAQ, shares=100))
    plan = TargetPlanner(params).plan(only_one_equal, PRICES, 100_000)
    assert plan.keep_existing is True and plan.targets == ()
    assert plan.diagnostics["reason"] == "insufficient_executable_candidates"
    assert "frozen_target_securities" not in plan.diagnostics
    assert plan.valid_candidate_count == 1


def test_selection_keep_existing_has_no_explicit_targets_and_carries_strategy_diagnostics() -> None:
    selection = Selection((SelectedSecurity(GOLD, weight=0.15),), 0, keep_existing=True, reason="insufficient_valid_candidates",
                          dates=DATES, diagnostics={"combo": {"rebalance_deferred": True}})
    plan = TargetPlanner(_params()).plan(selection, PRICES, 100_000)
    assert plan.keep_existing is True and plan.targets == ()
    assert plan.diagnostics["strategy"] == {"combo": {"rebalance_deferred": True}}
    validate_target_plan(plan)


def test_equal_weight_fraction_scales_budget_and_cap_together() -> None:
    selection = _selection(SelectedSecurity(A, 1.0), SelectedSecurity(B, 2.0), SelectedSecurity(GOLD, weight=0.15),
                           equal_weight_fraction=0.6)
    plan = TargetPlanner(_params()).plan(selection, PRICES, 100_000)
    assert plan.diagnostics["core_value"] == pytest.approx(60_000.0)
    assert plan.diagnostics["budget"] == pytest.approx(60_000 * 0.92)
    assert plan.diagnostics["cash_buffer"] == pytest.approx(60_000 * 0.08)
    assert plan.diagnostics["equal_weight_notional"] == pytest.approx(60_000 * 0.07)
    by_code = {t.security.code: t for t in plan.targets}
    assert by_code["000001.SZ"].executable_shares == 400  # 4,200 / 10
    assert by_code["000002.SZ"].executable_shares == 200  # 4,200 / 20
    assert by_code["518880.SH"].executable_shares == 3_700  # weight is of total assets, not of the core
    full = TargetPlanner(_params()).plan(_selection(SelectedSecurity(A, 1.0), equal_weight_fraction=1.0), PRICES, 100_000)
    assert full.targets[0].executable_shares == 700 and full.diagnostics["core_value"] == 100_000


@pytest.mark.parametrize("fraction", [-0.1, 1.5, float("nan")])
def test_equal_weight_fraction_must_be_a_fraction(fraction: float) -> None:
    with pytest.raises(ValueError, match="equal_weight_fraction"):
        TargetPlanner(_params()).plan(_selection(SelectedSecurity(A, 1.0), equal_weight_fraction=fraction), PRICES, 100_000)


def test_weight_and_shares_together_is_an_error() -> None:
    with pytest.raises(ValueError, match="weight or shares, not both"):
        TargetPlanner(_params()).plan(_selection(SelectedSecurity(GOLD, weight=0.1, shares=100)), PRICES, 100_000)


def test_missing_reference_price_freezes_a_holding_and_skips_a_new_name() -> None:
    account = _account(90_000, **{"518880_SH": (2_500, 4.0)})
    prices = {"000001.SZ": 10.0}
    plan = TargetPlanner(_params()).plan(
        _selection(SelectedSecurity(A, 1.0), SelectedSecurity(GOLD, weight=0.15), SelectedSecurity(NASDAQ, weight=0.15)),
        prices, account)
    by_code = {t.security.code: t for t in plan.targets}
    assert by_code["518880.SH"].executable_shares == 2_500 and by_code["518880.SH"].reference_price == 4.0
    assert "513100.SH" not in by_code
    assert plan.diagnostics["frozen_target_securities"] == ("518880.SH",)
    assert plan.diagnostics["window_only_target_securities"] == ()
    assert plan.diagnostics["explicit_missing_reference_price"] == ("518880.SH", "513100.SH")
    validate_target_plan(plan)
