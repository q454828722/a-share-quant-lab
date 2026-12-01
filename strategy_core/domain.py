"""Small, deterministic domain rules shared by strategy and execution code.

The functions in this module deliberately operate only on the contract models and
standard-library values.  They neither retain state nor depend on a data or
execution framework, making them safe to use in both planning and backtests.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum
from math import isfinite
from typing import Any, Literal

from contracts.models import Position, SecurityId, Side, TargetPlan, TargetPosition

PriceDirection = Literal["nearest", "up", "down"]


def is_main_board(security: SecurityId | str) -> bool:
    """Return whether *security* is an A-share main-board listing.

    Shenzhen ChiNext (300/301) and Shanghai STAR Market (688/689) are purposely
    excluded.  B-shares and Beijing exchange instruments are excluded as well.
    """

    try:
        code = _security_code(security)
    except ValueError:
        return False
    symbol, exchange = code.rsplit(".", 1)
    if len(symbol) != 6 or not symbol.isdigit():
        return False
    return (exchange == "SH" and symbol.startswith(("600", "601", "603", "605"))) or (
        exchange == "SZ" and symbol.startswith(("000", "001", "002", "003"))
    )


def trade_unit(shares: int, board_lot: int = 100) -> int:
    """Round a non-negative share quantity down to a whole board lot."""

    _require_nonnegative_int(shares, "shares")
    _require_positive_int(board_lot, "board_lot")
    return shares - shares % board_lot


def is_trade_unit(shares: int, board_lot: int = 100) -> bool:
    """Return whether a positive share quantity is an exact board lot."""

    _require_nonnegative_int(shares, "shares")
    _require_positive_int(board_lot, "board_lot")
    return shares > 0 and shares % board_lot == 0


def round_price_to_tick(
    price: float | Decimal | str,
    tick: float | Decimal | str = "0.01",
    direction: PriceDirection = "nearest",
) -> float:
    """Round a finite positive price to a tick without binary-float artifacts."""

    value = _decimal(price, "price")
    step = _decimal(tick, "tick")
    if value <= 0:
        raise ValueError("price must be positive")
    if step <= 0:
        raise ValueError("tick must be positive")
    rounding = {"nearest": ROUND_HALF_UP, "up": ROUND_CEILING, "down": ROUND_FLOOR}.get(direction)
    if rounding is None:
        raise ValueError("direction must be one of: nearest, up, down")
    return float((value / step).to_integral_value(rounding=rounding) * step)


def round_order_price(price: float | Decimal | str, side: Side, tick: float | Decimal | str = "0.01") -> float:
    """Round a buy limit upward and a sell limit downward to the valid tick."""

    if not isinstance(side, Side):
        raise TypeError("side must be a Side")
    return round_price_to_tick(price, tick, "up" if side is Side.BUY else "down")


def validate_position(position: Position) -> None:
    """Raise ``ValueError`` when a contract ``Position`` violates invariants."""

    _require_security(position.security)
    _require_nonnegative_int(position.shares, "position.shares")
    _require_nonnegative_int(position.closeable_shares, "position.closeable_shares")
    _require_nonnegative_int(position.acquired_today, "position.acquired_today")
    if position.closeable_shares > position.shares:
        raise ValueError("position.closeable_shares cannot exceed position.shares")
    if position.acquired_today > position.shares:
        raise ValueError("position.acquired_today cannot exceed position.shares")
    _require_finite_nonnegative(position.average_cost, "position.average_cost")
    _require_finite_nonnegative(position.last_price, "position.last_price")


def validate_target_position(target: TargetPosition) -> None:
    """Raise ``ValueError`` when a target allocation is internally inconsistent."""

    _require_security(target.security)
    _require_positive_int(target.rank, "target.rank")
    _require_nonnegative_int(target.signal_shares, "target.signal_shares")
    _require_nonnegative_int(target.executable_shares, "target.executable_shares")
    if target.executable_shares > target.signal_shares:
        raise ValueError("target.executable_shares cannot exceed target.signal_shares")
    _require_finite_positive(target.reference_price, "target.reference_price")
    _require_finite(target.score, "target.score")


def validate_target_plan(plan: TargetPlan) -> None:
    """Validate a target plan without normalising or mutating any of its values."""

    if not isinstance(plan.signal_date, date) or isinstance(plan.signal_date, datetime):
        raise TypeError("plan.signal_date must be a date")
    if not isinstance(plan.asof_date, date) or isinstance(plan.asof_date, datetime):
        raise TypeError("plan.asof_date must be a date")
    if plan.asof_date > plan.signal_date:
        raise ValueError("plan.asof_date cannot be after plan.signal_date")
    if not isinstance(plan.targets, tuple):
        raise TypeError("plan.targets must be a tuple for an immutable plan")
    _require_nonnegative_int(plan.valid_candidate_count, "plan.valid_candidate_count")
    if not isinstance(plan.keep_existing, bool):
        raise TypeError("plan.keep_existing must be a bool")
    if not isinstance(plan.diagnostics, Mapping):
        raise TypeError("plan.diagnostics must be a mapping")

    seen: set[SecurityId] = set()
    ranks: set[int] = set()
    for target in plan.targets:
        validate_target_position(target)
        if target.security in seen:
            raise ValueError("plan targets must not contain duplicate securities")
        if target.rank in ranks:
            raise ValueError("plan target ranks must be unique")
        seen.add(target.security)
        ranks.add(target.rank)
    # The defensive ETF is an execution target appended after the stock
    # selection, not a candidate from the signal screen.  It must not consume
    # the plan's valid-candidate budget, while every other target still must.
    defensive_code = plan.diagnostics.get("defensive_target_security")
    defensive_count = (
        sum(1 for target in plan.targets if target.security.code == defensive_code)
        if isinstance(defensive_code, str)
        else 0
    )
    if plan.valid_candidate_count < len(plan.targets) - defensive_count:
        raise ValueError("valid_candidate_count cannot be less than target count")
    ensure_serializable(plan.diagnostics)


def target_shares(plan: TargetPlan, security: SecurityId, *, executable: bool = True) -> int:
    """Return planned shares for one security, or zero when it is not targeted."""

    for target in plan.targets:
        if target.security == security:
            return target.executable_shares if executable else target.signal_shares
    return 0


def position_delta(position: Position | None, target: TargetPosition | None, *, executable: bool = True) -> int:
    """Return the signed shares needed to move from a position to a target."""

    current = 0 if position is None else position.shares
    desired = 0 if target is None else (
        target.executable_shares if executable else target.signal_shares
    )
    return desired - current


def closeable_sell_shares(position: Position, requested_shares: int) -> int:
    """Return the maximum immediately sellable part of a requested quantity."""

    validate_position(position)
    _require_nonnegative_int(requested_shares, "requested_shares")
    return min(position.closeable_shares, requested_shares)


def ensure_serializable(value: Any) -> None:
    """Validate that a value is deterministic and friendly to JSON-like encoders."""

    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        _require_finite(value, "value")
        return
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("value must be finite")
        return
    if isinstance(value, (date, datetime, Enum, SecurityId)):
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("mapping keys must be strings")
            ensure_serializable(item)
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            ensure_serializable(item)
        return
    raise TypeError(f"unsupported serialized value: {type(value).__name__}")


def _security_code(security: SecurityId | str) -> str:
    if isinstance(security, SecurityId):
        return security.code
    if not isinstance(security, str):
        raise TypeError("security must be SecurityId or str")
    return SecurityId(security).code


def _require_security(value: object) -> None:
    if not isinstance(value, SecurityId):
        raise TypeError("security must be a SecurityId")


def _require_positive_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _require_nonnegative_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _require_finite(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
        raise ValueError(f"{name} must be finite")


def _require_finite_positive(value: object, name: str) -> None:
    _require_finite(value, name)
    assert isinstance(value, (int, float)) and not isinstance(value, bool)
    if float(value) <= 0:
        raise ValueError(f"{name} must be positive")


def _require_finite_nonnegative(value: object, name: str) -> None:
    _require_finite(value, name)
    assert isinstance(value, (int, float)) and not isinstance(value, bool)
    if float(value) < 0:
        raise ValueError(f"{name} must be non-negative")


def _decimal(value: float | Decimal | str, name: str) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{name} must be a decimal number") from exc
    if not result.is_finite():
        raise ValueError(f"{name} must be finite")
    return result
