"""Deterministic, dependency-free portfolio performance metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime
from math import isfinite, sqrt
from statistics import stdev

from contracts.models import FillEvent, OrderIntent, PerformanceMetrics, Side, TargetPlan


def _date(row: Mapping[str, object]) -> date | None:
    value = row.get(
        "date", row.get("trade_date", row.get("trading_date", row.get("timestamp")))
    )
    if isinstance(value, datetime): return value.date()
    if isinstance(value, date): return value
    if isinstance(value, str):
        try: return date.fromisoformat(value[:10])
        except ValueError: return None
    return None


def _value(row: Mapping[str, object]) -> float | None:
    for key in ("equity", "total_value", "value", "close"):
        if key in row:
            value = row[key]
            if isinstance(value, bool) or not isinstance(value, (int, float, str)):
                continue
            try: return float(value)
            except (TypeError, ValueError): return None
    return None


class MetricsEngine:
    """Reference implementation of ``MetricsPort``.

    Invalid observations fail closed. Zero equity is an absorbing bankruptcy
    state for this unlevered, no-external-cash-flow account.
    """

    def calculate(
        self,
        equity: Sequence[Mapping[str, object]],
        benchmark: Sequence[Mapping[str, object]],
        fills: Sequence[FillEvent],
        plans: Sequence[TargetPlan],
        orders: Sequence[OrderIntent] = (),
        *,
        initial_cash: float | None = None,
    ) -> PerformanceMetrics:
        def validated(rows: Sequence[Mapping[str, object]], label: str) -> list[tuple[date, float]]:
            result: list[tuple[date, float]] = []
            bankrupt = False
            for row in rows:
                day, value = _date(row), _value(row)
                if day is None or value is None or not isfinite(value) or value < 0:
                    raise ValueError(f"invalid {label} observation: {row!r}")
                if result and day <= result[-1][0]:
                    raise ValueError(f"{label} dates must be strictly increasing and unique")
                if label == "benchmark" and value == 0:
                    raise ValueError("benchmark must be positive")
                if bankrupt and value > 0:
                    raise ValueError("equity recovered after bankruptcy without a cash-flow contract")
                bankrupt = value == 0
                result.append((day, value))
            return result

        series = validated(equity, "equity")
        benchmark_series = validated(benchmark, "benchmark")
        if initial_cash is not None and (not isfinite(initial_cash) or initial_cash <= 0):
            raise ValueError("initial_cash must be finite and positive")
        benchmark_return = (
            benchmark_series[-1][1] / benchmark_series[0][1] - 1.0
            if len(benchmark_series) >= 2
            else 0.0
        )
        if not series:
            total_return = cagr = max_dd = calmar = sharpe = annual_turnover = monthly_win_rate = 0.0
        else:
            values = [v for _, v in series]
            base_value = initial_cash if initial_cash is not None else values[0]
            if base_value <= 0:
                raise ValueError("zero opening NAV requires positive initial_cash")
            total_return = values[-1] / base_value - 1.0 if base_value > 0 else 0.0
            days = max(1, (series[-1][0] - series[0][0]).days)
            cagr = (values[-1] / base_value) ** (365.25 / days) - 1.0 if days > 0 and base_value > 0 else 0.0
            peak, max_dd = base_value, 0.0
            for value in values:
                peak = max(peak, value)
                max_dd = max(max_dd, round(1.0 - value / peak, 15))
            calmar = cagr / max_dd if max_dd else 0.0
            anchors = ([base_value] if initial_cash is not None else []) + values
            returns = [right / left - 1.0 if left > 0 else 0.0
                       for left, right in zip(anchors, anchors[1:], strict=False)]
            volatility = stdev(returns) if len(returns) > 1 else 0.0
            sharpe = (sum(returns) / len(returns)) / volatility * sqrt(252) if volatility and returns else 0.0
            avg_equity = sum(values) / len(values)
            one_way_notional = sum(f.price * f.shares for f in fills) / 2.0
            annual_turnover = one_way_notional / avg_equity * (252.0 / len(returns)) if avg_equity and returns else 0.0
            month_ends: dict[tuple[int, int], float] = {}
            for day, value in series:
                month_ends[(day.year, day.month)] = value
            monthly = ([base_value] if initial_cash is not None else []) + list(month_ends.values())
            monthly_returns = [right / left - 1.0 if left > 0 else 0.0
                               for left, right in zip(monthly, monthly[1:], strict=False)]
            monthly_win_rate = sum(r > 0 for r in monthly_returns) / len(monthly_returns) if monthly_returns else 0.0

        # Fill completion is measured against submitted order quantities, not
        # target count.  A rejected order therefore lowers the rate rather than
        # disappearing from the denominator.
        order_by_id = {order.order_id: order for order in orders}
        intended_shares = sum(max(0, order.target_shares) for order in orders)
        filled_by_order: dict[str, int] = {}
        for fill in fills:
            order = order_by_id.get(fill.order_id)
            if order is None:
                continue
            filled_by_order[fill.order_id] = min(
                max(0, order.target_shares),
                filled_by_order.get(fill.order_id, 0) + max(0, fill.shares),
            )
        fill_rate = sum(filled_by_order.values()) / intended_shares if intended_shares else 0.0

        # A target plan's reference price is the decision price.  Resolve each
        # fill through its exact order -> plan link.  In particular, never choose
        # a later plan's price merely because it has the same security.
        plans_by_id = {plan.plan_id: plan for plan in plans}
        shortfall_numerator = shortfall_denominator = 0.0
        for fill in fills:
            order = order_by_id.get(fill.order_id)
            if order is None or not order.plan_id:
                continue
            plan = plans_by_id.get(order.plan_id)
            if plan is None:
                continue
            target = next((item for item in plan.targets if item.security == order.security), None)
            if target is None or target.reference_price <= 0:
                # Existing holdings can generate sell intents without a target;
                # there is no decision price in that plan to audit against.
                continue
            ref = target.reference_price
            notional = ref * fill.shares
            adverse = (fill.price - ref) * fill.shares if fill.side is Side.BUY else (ref - fill.price) * fill.shares
            shortfall_numerator += adverse
            shortfall_denominator += notional
        implementation_shortfall = shortfall_numerator / shortfall_denominator if shortfall_denominator else 0.0
        excess_return = total_return - benchmark_return
        return PerformanceMetrics(
            total_return, cagr, max_dd, calmar, sharpe, annual_turnover,
            monthly_win_rate, fill_rate, implementation_shortfall,
            benchmark_return, excess_return,
        )


Metrics = MetricsEngine
