"""Runtime as-of guard: a strategy must not read features dated after ``asof_date``."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import cast

import pytest

from adapters.reference.broker import ReferenceBroker
from contracts.features import feature_port_for
from contracts.models import StrategyParams
from contracts.ports import MarketDataPort
from contracts.strategy import FeatureAccessor, FutureDataError, Selection, StrategyContext
from orchestration.config import BacktestConfig
from orchestration.runner import BacktestRunner
from tests.test_runner import _Market

ASOF = date(2024, 3, 29)


def _accessor() -> FeatureAccessor:
    return FeatureAccessor(feature_port_for(_Market()), ASOF)


def test_future_request_raises_and_names_dates_and_feature() -> None:
    with pytest.raises(FutureDataError, match=r"factor_snapshot.*2024-03-30.*2024-03-29"):
        _accessor().get("factor_snapshot", ASOF + timedelta(days=1))


def test_equal_or_earlier_request_is_allowed() -> None:
    accessor = _accessor()
    assert accessor.get("factor_snapshot")  # default: the context asof_date
    assert accessor.get("factor_snapshot", ASOF)
    assert accessor.get("factor_snapshot", ASOF - timedelta(days=5)) is not None


def test_future_request_is_not_swallowed_by_a_fallback() -> None:
    from contracts.strategy import FeatureFallback

    with pytest.raises(FutureDataError):
        _accessor().get("industry", ASOF + timedelta(days=1), fallback=FeatureFallback("k", "m", {}))


class _Peeker:
    name = "peeker"

    def __init__(self, params: StrategyParams) -> None:
        self.params = params

    def select(self, ctx: StrategyContext) -> Selection:
        ctx.features.get("factor_snapshot", ctx.execution_day)  # execution day is after asof_date
        return Selection((), 0, keep_existing=True)


def test_runner_run_fails_for_a_strategy_that_peeks_ahead(tmp_path: Path) -> None:
    params = StrategyParams(target_count=1, minimum_valid_targets=1)
    config = BacktestConfig(start=date(2024, 4, 1), end=date(2024, 4, 2), initial_cash=2_000,
                            params=params, artifact_dir=tmp_path)
    runner = BacktestRunner(cast(MarketDataPort, _Market()), ReferenceBroker(2_000, params), config,
                            strategy=_Peeker(params))
    with pytest.raises(FutureDataError):
        runner.run()


class _Swallower(_Peeker):
    name = "swallower"

    def select(self, ctx: StrategyContext) -> Selection:
        try:
            ctx.features.get("factor_snapshot", ctx.execution_day)
        except Exception:
            pass
        return Selection((), 0, keep_existing=True)


def test_swallowed_future_request_still_fails_the_run(tmp_path: Path) -> None:
    params = StrategyParams(target_count=1, minimum_valid_targets=1)
    config = BacktestConfig(start=date(2024, 4, 1), end=date(2024, 4, 2), initial_cash=2_000,
                            params=params, artifact_dir=tmp_path)
    runner = BacktestRunner(cast(MarketDataPort, _Market()), ReferenceBroker(2_000, params), config,
                            strategy=_Swallower(params))
    with pytest.raises(FutureDataError, match="factor_snapshot"):
        runner.run()


def test_accessor_is_read_only_and_hides_the_port() -> None:
    accessor = _accessor()
    with pytest.raises(AttributeError):
        accessor.asof_date = ASOF + timedelta(days=5)  # type: ignore[misc]
    with pytest.raises(AttributeError):
        accessor.extra = 1  # type: ignore[attr-defined]
    assert accessor.asof_date == ASOF
    assert not [n for n in dir(accessor) if "port" in n.lower() and not n.startswith("_FeatureAccessor__")]
