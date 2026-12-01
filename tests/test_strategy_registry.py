from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import cast

import pytest

import strategies
from adapters.reference.broker import ReferenceBroker
from contracts.models import SecurityId, StrategyParams
from contracts.ports import MarketDataPort
from contracts.strategy import SelectedSecurity, Selection, StrategyContext
from orchestration.config import BacktestConfig
from orchestration.runner import BacktestRunner
from tests.test_runner import _Market


class _FixedPair:
    name = "fixed_pair"

    def __init__(self, params: StrategyParams) -> None:
        self.params = params

    def select(self, ctx: StrategyContext) -> Selection:
        picked = (SelectedSecurity(SecurityId("000001.SZ"), 1.0), SelectedSecurity(SecurityId("000002.SZ"), 2.0))
        return Selection(picked, valid_candidate_count=len(picked), dates=(ctx.execution_day, ctx.asof_date))


def test_fake_strategy_runs_through_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(strategies, "_REGISTRY", dict(strategies._REGISTRY))
    strategies.register("fixed_pair", _FixedPair)
    params = StrategyParams(target_count=2, minimum_valid_targets=1, min_trade_value=1, max_single_weight=1)
    config = BacktestConfig(start=date(2024, 4, 1), end=date(2024, 4, 2), initial_cash=4_000,
                            params=params, artifact_dir=tmp_path)
    market = _Market()
    runner = BacktestRunner(cast(MarketDataPort, market), ReferenceBroker(config.initial_cash, params), config,
                            strategy=strategies.create("fixed_pair", params))
    result = runner.run()
    assert [t.security.code for t in result.plans[0].targets] == ["000001.SZ", "000002.SZ"]
    assert result.fills


def _config(tmp_path: Path, params: StrategyParams) -> BacktestConfig:
    return BacktestConfig(start=date(2024, 4, 1), end=date(2024, 4, 2), initial_cash=2_000,
                          params=params, artifact_dir=tmp_path)


_P = StrategyParams(target_count=1, minimum_valid_targets=1, min_listing_days=1,
                    min_avg_money_20d=1, min_trade_value=1, max_single_weight=1)


class _EmptyMarket(_Market):
    def factor_snapshot(self, asof):  # type: ignore[no-untyped-def]
        return ()


def test_weight_is_honoured_as_a_total_asset_weight() -> None:
    from strategy_core.portfolio import TargetPlanner

    picked = (SelectedSecurity(SecurityId("000002.SZ"), 2.0), SelectedSecurity(SecurityId("000001.SZ"), 1.0, weight=0.5))
    sel = Selection(picked, 1, dates=(date(2024, 4, 1), date(2024, 3, 29)))
    params = StrategyParams(target_count=1, minimum_valid_targets=1, max_single_weight=0.07)
    plan = TargetPlanner(params).plan(sel, {"000001.SZ": 10.0, "000002.SZ": 1.0}, 10_000)
    # 50% of 10,000 at 10.0 = 500 shares: an explicit weight, not the 7%-capped equal weight.
    assert [(t.security.code, t.executable_shares) for t in plan.targets] == [("000002.SZ", 700), ("000001.SZ", 500)]
    assert plan.diagnostics["window_only_target_securities"] == ("000001.SZ",)


def test_provenance_covers_strategies() -> None:
    from reporting.provenance import MODULES, engine_provenance

    assert "strategies" in MODULES
    assert any(k.startswith("strategies/") for k in engine_provenance()["files"])


# ---- loading strategy packages by name (strategies/<name>/ registers "<name>") ----


@pytest.fixture
def extra_packages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    """A temporary directory on ``strategies.__path__``; returns a writer for sub-packages."""
    import sys

    monkeypatch.setattr(strategies, "_REGISTRY", dict(strategies._REGISTRY))
    monkeypatch.setattr(strategies, "_OPTION_TYPES", dict(strategies._OPTION_TYPES))
    monkeypatch.setattr(strategies, "__path__", [*strategies.__path__, str(tmp_path)])
    written: list[str] = []

    def write(name: str, source: str) -> None:
        package = tmp_path / name
        package.mkdir()
        (package / "__init__.py").write_text(source, encoding="utf-8")
        written.append(name)

    yield write
    for name in written:
        sys.modules.pop(f"strategies.{name}", None)
        if name in vars(strategies):
            delattr(strategies, name)


_DEMO_SOURCE = '''
from strategies import register


class Demo:
    name = "{name}"

    def __init__(self, params):
        self.params = params

    def select(self, ctx):
        raise NotImplementedError


register("{registered}", Demo)
'''


def test_package_must_register_its_own_name(extra_packages) -> None:  # type: ignore[no-untyped-def]
    extra_packages("misnamed_pkg", _DEMO_SOURCE.format(name="other", registered="other_name"))
    with pytest.raises(ValueError, match=r"strategies/misnamed_pkg does not register a strategy named 'misnamed_pkg'"):
        strategies.create("misnamed_pkg", _P)


# ---- strategy-owned options (``strategy.options``) ----


def test_runner_passes_config_options_to_the_strategy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _Options:
        reverse: bool = False

    class _Ordered(_FixedPair):
        def __init__(self, params: StrategyParams, options: _Options) -> None:
            super().__init__(params)
            self.options = options

        def select(self, ctx: StrategyContext) -> Selection:
            selection = super().select(ctx)
            picked = tuple(reversed(selection.selected)) if self.options.reverse else selection.selected
            return Selection(picked, valid_candidate_count=len(picked), dates=selection.dates)

    monkeypatch.setattr(strategies, "_REGISTRY", dict(strategies._REGISTRY))
    monkeypatch.setattr(strategies, "_OPTION_TYPES", dict(strategies._OPTION_TYPES))
    strategies.register("ordered", _Ordered, options_type=_Options)
    config = BacktestConfig.from_mapping({
        "start": "2024-04-01", "end": "2024-04-02", "initial_cash": 4_000,
        "strategy": {"name": "ordered", "options": {"reverse": True}},
        "params": {"target_count": 2, "minimum_valid_targets": 1, "min_trade_value": 1, "max_single_weight": 1},
    })
    runner = BacktestRunner(cast(MarketDataPort, _Market()), ReferenceBroker(config.initial_cash, config.params), config)
    assert runner.strategy.options == _Options(reverse=True)  # type: ignore[attr-defined]
    assert [t.security.code for t in runner.run().plans[0].targets] == ["000002.SZ", "000001.SZ"]


def test_adding_another_package_only_adds_its_name_to_the_listing(extra_packages) -> None:  # type: ignore[no-untyped-def]
    before = strategies.available()
    extra_packages("zz_extra_pkg", _DEMO_SOURCE.format(name="zz_extra_pkg", registered="zz_extra_pkg"))
    assert strategies.available() == sorted([*before, "zz_extra_pkg"])

