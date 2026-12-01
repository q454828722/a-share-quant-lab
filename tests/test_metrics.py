from datetime import date, datetime

import pytest

from contracts.models import (
    ExecutionPhase,
    FillEvent,
    OrderIntent,
    SecurityId,
    Side,
    TargetPlan,
    TargetPosition,
)
from reporting.metrics import MetricsEngine


def test_empty_metrics_are_deterministic_zeroes() -> None:
    metrics = MetricsEngine().calculate([], [], [], [])
    assert all(value == 0.0 for value in vars(metrics).values())


def test_drawdown_is_positive_magnitude() -> None:
    metrics = MetricsEngine().calculate(
        [{"date": "2024-01-01", "equity": 100}, {"date": "2024-01-02", "equity": 80}, {"date": "2024-01-03", "equity": 90}], [], [], []
    )
    assert metrics.max_drawdown == 0.2


def test_metrics_use_initial_cash_and_benchmark_returns() -> None:
    metrics = MetricsEngine().calculate(
        [{"date": "2024-01-01", "equity": 100}, {"date": "2024-01-02", "equity": 110}],
        [{"date": "2024-01-01", "close": 100}, {"date": "2024-01-02", "close": 105}],
        [], [], initial_cash=100,
    )

    assert metrics.total_return == pytest.approx(0.1)
    assert metrics.benchmark_return == pytest.approx(0.05)
    assert metrics.excess_return == pytest.approx(0.05)


def test_benchmark_accepts_warehouse_trade_date_column() -> None:
    metrics = MetricsEngine().calculate(
        [],
        [
            {"trade_date": date(2024, 1, 1), "close": 100},
            {"trade_date": date(2024, 1, 2), "close": 110},
        ],
        [],
        [],
    )
    assert metrics.benchmark_return == pytest.approx(0.1)


def test_fill_rate_and_shortfall_follow_order_plan_association() -> None:
    security = SecurityId("600000.SH")
    first = TargetPlan(
        date(2024, 1, 1), date(2023, 12, 29),
        (TargetPosition(security, 1, 100, 100, 10.0, 1.0),), 1,
    )
    second = TargetPlan(
        date(2024, 1, 2), date(2024, 1, 1),
        (TargetPosition(security, 1, 100, 100, 20.0, 1.0),), 1,
    )
    filled_order = OrderIntent("first-order", datetime(2024, 1, 1, 9, 35), security,
                               Side.BUY, 100, ExecutionPhase.BUY, plan_id=first.plan_id)
    rejected_order = OrderIntent("second-order", datetime(2024, 1, 2, 9, 35), security,
                                 Side.BUY, 100, ExecutionPhase.BUY, plan_id=second.plan_id)
    fill = FillEvent("first-order", datetime(2024, 1, 3, 10), security, Side.BUY,
                     100, 11.0, 0.0, 0.0, 1.0)

    metrics = MetricsEngine().calculate(
        [], [], [fill], [first, second], orders=[filled_order, rejected_order]
    )

    assert metrics.fill_rate == pytest.approx(0.5)
    # The fill belongs to the first plan (reference 10), not the latest plan
    # for the same security (reference 20).
    assert metrics.implementation_shortfall == pytest.approx(0.1)
