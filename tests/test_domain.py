from datetime import date

import pytest

from contracts.models import Position, SecurityId, Side, TargetPlan, TargetPosition
from strategy_core.domain import (
    closeable_sell_shares,
    ensure_serializable,
    is_main_board,
    is_trade_unit,
    position_delta,
    round_order_price,
    round_price_to_tick,
    target_shares,
    trade_unit,
    validate_position,
    validate_target_plan,
)


def _target(code: str = "600000.SH", rank: int = 1) -> TargetPosition:
    return TargetPosition(SecurityId(code), rank, 1_000, 900, 10.0, 1.0)


def test_main_board_recognition_excludes_growth_and_star_markets() -> None:
    assert is_main_board("600000.XSHG")
    assert is_main_board(SecurityId("002001.SZ"))
    assert not is_main_board("300001.SZ")
    assert not is_main_board("688001.SH")
    assert not is_main_board("900901.SH")
    assert not is_main_board("not-a-security")


def test_trade_unit_helpers_round_down_and_reject_bad_lots() -> None:
    assert trade_unit(299) == 200
    assert is_trade_unit(200)
    assert not is_trade_unit(0)
    assert not is_trade_unit(201)
    with pytest.raises(ValueError):
        trade_unit(-1)
    with pytest.raises(ValueError):
        trade_unit(100, 0)


def test_tick_rounding_is_directional_and_decimal_safe() -> None:
    assert round_price_to_tick("10.005") == 10.01
    assert round_price_to_tick("10.001", direction="up") == 10.01
    assert round_price_to_tick("10.009", direction="down") == 10.0
    assert round_order_price("10.001", Side.BUY) == 10.01
    assert round_order_price("10.009", Side.SELL) == 10.0


def test_target_plan_validation_requires_immutable_unique_consistent_targets() -> None:
    plan = TargetPlan(date(2024, 1, 2), date(2024, 1, 1), (_target(),), 2, diagnostics={"x": [1]})
    validate_target_plan(plan)
    assert target_shares(plan, SecurityId("600000.SH")) == 900
    assert target_shares(plan, SecurityId("000001.SZ")) == 0
    with pytest.raises(ValueError, match="duplicate"):
        validate_target_plan(TargetPlan(date(2024, 1, 2), date(2024, 1, 1), (_target(), _target()), 2))
    with pytest.raises(TypeError, match="tuple"):
        validate_target_plan(TargetPlan(date(2024, 1, 2), date(2024, 1, 1), [_target()], 1))  # type: ignore[arg-type]


def test_position_helpers_respect_closeable_and_target_difference() -> None:
    position = Position(SecurityId("600000.SH"), 500, 300, 8.0, 10.0, 200)
    validate_position(position)
    assert closeable_sell_shares(position, 400) == 300
    assert position_delta(position, _target()) == 400
    assert position_delta(position, None) == -500
    with pytest.raises(ValueError, match="closeable"):
        validate_position(Position(SecurityId("600000.SH"), 100, 101, 8.0, 10.0))


def test_serialization_validation_rejects_mutable_or_nonfinite_unsupported_values() -> None:
    ensure_serializable({"asof": date(2024, 1, 1), "code": SecurityId("600000.SH")})
    with pytest.raises(ValueError):
        ensure_serializable(float("nan"))
    with pytest.raises(TypeError):
        ensure_serializable({1: "non-string key"})
