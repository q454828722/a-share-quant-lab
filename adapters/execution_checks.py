"""Shared pre-fill checks for both account implementations."""
from __future__ import annotations

from datetime import datetime
from math import floor, isfinite

from contracts.models import Bar, DailyMarketState, OrderIntent, RejectReason, Side


def check_fill(order: OrderIntent, timestamp: datetime, bar: Bar,
               state: DailyMarketState, price: float, used_shares: int,
               participation: float, *, check_capacity: bool = True,
               supported: bool = False) -> tuple[RejectReason, str] | None:
    if order.timestamp > timestamp or bar.timestamp != timestamp or state.trading_date != timestamp.date():
        return RejectReason.NO_BAR, "stale/future bar, state or order timestamp"
    if bar.security != order.security or state.security != order.security:
        return RejectReason.NO_BAR, "security mismatch"
    values = (price, bar.open, bar.close, bar.high, bar.low, bar.volume)
    if any(not isfinite(v) for v in values) or min(values) <= 0 or bar.low > bar.high:
        return RejectReason.INVALID_PRICE, "invalid price or bar volume"
    if any(v is not None and (not isfinite(v) or v <= 0)
           for v in (state.adv20, state.up_limit, state.down_limit, order.max_notional)):
        return RejectReason.ADV_CAPACITY, "invalid market capacity or limit"
    code, exchange = order.security.code.split(".")
    stock = ((exchange == "SH" and code.startswith(("600", "601", "603", "605", "688", "689")))
             or (exchange == "SZ" and code.startswith(("000", "001", "002", "003", "300", "301")))
             or exchange == "BJ")
    if not stock and not supported:
        return RejectReason.OTHER, "unsupported instrument: requires its own settlement and fee contract"
    if check_capacity and used_shares + order.target_shares > bar.volume * participation + 1e-9:
        return RejectReason.ADV_CAPACITY, "bar participation cap"
    if order.side is Side.BUY and state.up_limit is not None and price > state.up_limit:
        return RejectReason.LIMIT_UP, "slippage-adjusted fill exceeds price limit"
    if order.side is Side.SELL and state.down_limit is not None and price < state.down_limit:
        return RejectReason.LIMIT_DOWN, "slippage-adjusted fill exceeds price limit"
    return None


def capacity_shares(order: OrderIntent, bar: Bar, state: DailyMarketState, *, used_bar_shares: int,
                    requested_notional: float, bar_participation: float, adv_participation: float,
                    board_lot: int) -> int:
    """Shares of ``order`` that fit the remaining bar and daily-ADV capacity (partial-fill mode).

    Returns the whole order when it fits; otherwise the capacity rounded down to a
    full board lot (a truncated full exit keeps its odd-lot remainder for a later
    session).  Capacity is measured exactly like the all-or-nothing checks:
    bar shares against ``bar.volume * bar_participation`` and notional at
    ``bar.open`` against ``adv20 * adv_participation``.
    """
    caps = [order.target_shares, floor(bar.volume * bar_participation + 1e-9) - used_bar_shares]
    if state.adv20 is not None:
        caps.append(floor((state.adv20 * adv_participation - requested_notional) / bar.open))
    if order.max_notional is not None:
        caps.append(floor(order.max_notional / bar.open))
    allowed = max(0, min(caps))
    if allowed >= order.target_shares:
        return order.target_shares
    return allowed // board_lot * board_lot
