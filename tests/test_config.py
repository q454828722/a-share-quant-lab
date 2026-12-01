from __future__ import annotations

from pathlib import Path

import pytest

from orchestration.config import BacktestConfig, load_config

PRODUCTION = Path(__file__).parents[1] / "configs" / "production.yaml"


@pytest.mark.parametrize(
    "payload",
    [
        {"params": {"rebalance_frequency": "fortnightly"}},
        {"params": {"rebalance_time": "9:30"}},
        {"params": {"rebalance_time": "25:00"}},
        {"params": {"risk_mode": "sometimes"}},
        {"params": {"risk_mode": ""}},
        {"params": {"risk_mode": None}},
    ],
)
def test_invalid_frequency_time_and_risk_values_fail_closed(payload: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        BacktestConfig.from_mapping(payload)


def test_runtime_provenance_id_changes_when_runtime_binding_changes() -> None:
    first = BacktestConfig.from_mapping({"runtime": {"factor_run": "/tmp/factors-a"}})
    second = BacktestConfig.from_mapping({"runtime": {"factor_run": "/tmp/factors-b"}})

    assert first.config_id == second.config_id
    assert first.runtime_config_id != second.runtime_config_id


def test_unknown_parameter_is_not_silently_dropped() -> None:
    with pytest.raises(ValueError, match="unknown params field"):
        BacktestConfig.from_mapping({"params": {"rebalance_frequncy": "monthly"}})


def test_unknown_top_level_and_runtime_fields_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown config field"):
        BacktestConfig.from_mapping({"paramz": {}})

    path = tmp_path / "unknown-runtime.yaml"
    path.write_text(
        "name: test\nruntime:\n  data_root: /tmp/data\n  typo: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown runtime field"):
        load_config(path)
