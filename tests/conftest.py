"""Shared test setup.

The engine tests are about accounts, execution, schedules and data guards, not
about stock picking: their fake markets only serve a factor snapshot.  So unless
a test passes its own strategy, the default one is replaced by ``SnapshotStrategy``,
which simply holds the first ``target_count`` tradable rows of the snapshot.
"""

from __future__ import annotations

from typing import Any

import pytest

import strategies
from contracts.strategy import SelectedSecurity, Selection, StrategyContext


class SnapshotStrategy:
    name = strategies.DEFAULT_STRATEGY

    def __init__(self, params: Any) -> None:
        self.params = params

    def select(self, ctx: StrategyContext) -> Selection:
        rows = [row for row in ctx.features.get("factor_snapshot")
                if row.values.get("has_asof_market_row") and not row.values.get("is_st")]
        rows.sort(key=lambda row: row.security.code)
        if len(rows) < self.params.minimum_valid_targets:
            return Selection((), len(rows), keep_existing=True, reason="insufficient_valid_candidates")
        return Selection(tuple(SelectedSecurity(row.security) for row in rows[: self.params.target_count]), len(rows))


@pytest.fixture(autouse=True)
def _default_strategy_is_a_snapshot_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    real_create = strategies.create

    def create(name: str, params: Any, options: Any = None) -> Any:
        if name == strategies.DEFAULT_STRATEGY and not options:
            return SnapshotStrategy(params)
        return real_create(name, params, options)

    monkeypatch.setattr(strategies, "create", create)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Any:
    """Tests that need the Hikyuu account are skipped where Hikyuu cannot be loaded."""
    from adapters.hikyuu.runtime import HikyuuUnavailableError

    outcome = yield
    if outcome.excinfo is not None and issubclass(outcome.excinfo[0], HikyuuUnavailableError):
        outcome.force_exception(pytest.skip.Exception("Hikyuu is not available in this environment"))
