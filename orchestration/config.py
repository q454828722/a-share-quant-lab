"""Configuration for deterministic local backtest runs."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import date
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from typing import Any

import strategies
from contracts.models import EngineParams, PortfolioParams, StrategyParams

# ``liquidity_lookback_days`` is retained in the historical YAML files as a
# warehouse/signal input.  It is intentionally not part of StrategyParams, but
# is a known compatibility key rather than an unknown typo.  All other fields
# must bind to an explicit dataclass field.
_LEGACY_PARAM_KEYS = frozenset({"liquidity_lookback_days"})
_RUNTIME_KEYS = frozenset(
    {
        "broker",
        "data_root",
        "factor_run",
        "supplemental_actions",
        "supplemental_manifest",
        "manifest_path",
        "minute_directory",
        "benchmark_path",
        "etf_daily_path",
        "instruments_path",
        "quality_report",
        "snapshot_manifest",
        "admission",
        "admission_path",
        "waiver_manifest",
        "vol_proxy",
        "trial_cache_manifest",
        "reuse_market_data",
        "research_evidence",
        "benchmark_return_kind",
        "execution_price_model",
        "account_type",
    }
)
_CONFIG_KEYS = frozenset(
    {
        "name",
        "start",
        "end",
        "initial_cash",
        "frequency",
        "benchmark",
        "params",
        "strategy",
        "engine",
        "portfolio",
        "artifact_dir",
        "runtime",
    }
)
_REBALANCE_FREQUENCIES = frozenset(
    {"weekly", "biweekly", "monthly", "bimonthly", "quarterly", "semiannual", "annual"}
)
_RISK_MODES = frozenset({"none", "vol", "drawdown", "trend", "hybrid", "portfolio_vol"})
_TIME_RE = re.compile(r"^(?:[01][0-9]|2[0-3]):[0-5][0-9]$")


def _validate_runtime(values: object) -> None:
    if values is None:
        return
    if not isinstance(values, Mapping):
        raise ValueError("runtime configuration must be a mapping")
    unknown = sorted(set(values) - _RUNTIME_KEYS)
    if unknown:
        raise ValueError(f"unknown runtime field(s): {', '.join(unknown)}")
    if "account_type" in values and values["account_type"] not in {"domestic_individual", "domestic_institution"}:
        raise ValueError("account_type must be domestic_individual or domestic_institution")


_STRATEGY_KEYS = frozenset({"name", "params", "options"})
_ENGINE_FIELDS = frozenset(EngineParams.__dataclass_fields__)
_PORTFOLIO_FIELDS = frozenset(PortfolioParams.__dataclass_fields__)
# Strategy-owned fields are everything not claimed by the engine/portfolio groups.
_STRATEGY_FIELDS = frozenset(StrategyParams.__dataclass_fields__) - _ENGINE_FIELDS - _PORTFOLIO_FIELDS


def _group_mapping(values: object, label: str) -> Mapping[str, Any]:
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return values


def _merge_grouped_params(
    strategy_params: Mapping[str, Any], engine: Mapping[str, Any], portfolio: Mapping[str, Any]
) -> dict[str, Any]:
    """Merge the three groups into the flat StrategyParams mapping, checking ownership."""
    groups = (
        ("strategy.params", strategy_params, _STRATEGY_FIELDS | _LEGACY_PARAM_KEYS),
        ("engine", engine, _ENGINE_FIELDS),
        ("portfolio", portfolio, _PORTFOLIO_FIELDS),
    )
    owner = {name: label for label, _values, names in groups for name in names}
    merged: dict[str, Any] = {}
    for label, values, names in groups:
        for key in values:
            if key in names:
                continue
            if key in owner:
                raise ValueError(f"field {key!r} belongs in {owner[key]}, not {label}")
            raise ValueError(f"unknown {label} field(s): {key}")
        merged.update(values)
    return merged


def _resolve_strategy_and_params(raw: dict[str, Any]) -> tuple[str, Any, Mapping[str, Any]]:
    """Pop the strategy/params/engine/portfolio keys; return (strategy name, params source, options).

    ``strategy.options`` is the strategy's own section (validated by the type it
    registered); it is not part of the grouped layout and may accompany either style.
    """
    strategy = raw.pop("strategy", None)
    engine = raw.pop("engine", None)
    portfolio = raw.pop("portfolio", None)
    has_params = "params" in raw
    raw_params = raw.pop("params", {})

    name = strategies.DEFAULT_STRATEGY
    strategy_params: Mapping[str, Any] | None = None
    options: Mapping[str, Any] = {}
    if strategy is not None:
        strategy = _group_mapping(strategy, "strategy")
        unknown = sorted(set(strategy) - _STRATEGY_KEYS)
        if unknown:
            raise ValueError(f"unknown strategy field(s): {', '.join(unknown)}")
        if "name" in strategy:
            name = strategy["name"]
            if not isinstance(name, str) or not name.strip():
                raise ValueError("strategy.name must be a non-empty string")
            known = strategies.available()
            if name not in known:
                raise ValueError(f"unknown strategy {name!r}; available: {', '.join(known)}")
        if "params" in strategy:
            strategy_params = _group_mapping(strategy["params"], "strategy.params")
        options = _group_mapping(strategy.get("options"), "strategy.options")

    grouped = strategy_params is not None or engine is not None or portfolio is not None
    if not grouped:
        return name, raw_params, options
    if has_params:
        raise ValueError(
            "config mixes the flat 'params' section with grouped sections "
            "(strategy.params/engine/portfolio); use one style"
        )
    merged = _merge_grouped_params(
        strategy_params or {}, _group_mapping(engine, "engine"), _group_mapping(portfolio, "portfolio")
    )
    return name, merged, options


def _validate_params(values: Mapping[str, Any]) -> dict[str, Any]:
    allowed = set(StrategyParams.__dataclass_fields__) | _LEGACY_PARAM_KEYS
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"unknown params field(s): {', '.join(unknown)}")
    params = {key: value for key, value in values.items() if key not in _LEGACY_PARAM_KEYS}

    if "rebalance_frequency" in params:
        value = params["rebalance_frequency"]
        if not isinstance(value, str) or not value.strip():
            raise ValueError("rebalance_frequency must be a non-empty string")
        frequency = value.strip().lower()
        if frequency not in _REBALANCE_FREQUENCIES:
            raise ValueError(
                "rebalance_frequency must be one of "
                + ", ".join(sorted(_REBALANCE_FREQUENCIES))
            )
        params["rebalance_frequency"] = frequency
    if "rebalance_time" in params:
        value = params["rebalance_time"]
        if not isinstance(value, str) or _TIME_RE.fullmatch(value) is None:
            raise ValueError("rebalance_time must use HH:MM in 24-hour format")
        hour, minute = (int(part) for part in value.split(":"))
        if (hour, minute) < (9, 30) or (hour, minute) > (14, 45):
            raise ValueError("rebalance_time must fall within the 09:30-14:45 market session")
        if minute % 15:
            raise ValueError("rebalance_time must align to a 15-minute bar")
    if "risk_mode" in params:
        value = params["risk_mode"]
        if not isinstance(value, str) or not value.strip():
            raise ValueError("risk_mode must be a non-empty string")
        mode = value.strip().lower()
        if mode not in _RISK_MODES:
            raise ValueError("risk_mode must be one of none, vol, drawdown, trend, hybrid, portfolio_vol")
        params["risk_mode"] = mode
    return params


@dataclass(frozen=True)
class BacktestConfig:
    """All inputs which affect a run, excluding the immutable data snapshot."""

    name: str = "backtest"
    start: date = date(2012, 1, 1)
    end: date = date(2026, 7, 24)
    initial_cash: float = 200_000.0
    frequency: str = "15m"
    benchmark: str | None = None
    params: StrategyParams = field(default_factory=StrategyParams)
    artifact_dir: Path | None = None
    # Runtime paths are retained for provenance but deliberately excluded from
    # the strategy-only config_id used by historical artifact directories.
    runtime: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)
    strategy_name: str = strategies.DEFAULT_STRATEGY
    # The strategy's own options, fully resolved (defaults included) by the type it
    # registered; empty for a strategy that takes none.
    strategy_options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.start > self.end:
            raise ValueError("start must not be after end")
        from math import isfinite
        if not isfinite(self.initial_cash) or self.initial_cash <= 0:
            raise ValueError("initial_cash must be finite and positive")
        if self.frequency not in {"15m", "15min", "15-minute"}:
            raise ValueError("runner requires 15-minute bars")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> BacktestConfig:
        if not isinstance(values, Mapping):
            raise TypeError("backtest config must be a mapping")
        raw = dict(values)
        unknown = sorted(set(raw) - _CONFIG_KEYS)
        if unknown:
            raise ValueError(f"unknown config field(s): {', '.join(unknown)}")
        _validate_runtime(raw.get("runtime"))

        runtime = raw.pop("runtime", {})
        if not isinstance(runtime, Mapping):
            raise ValueError("runtime configuration must be a mapping")
        strategy_name, raw_params, raw_options = _resolve_strategy_and_params(raw)
        strategy_options = strategies.resolve_options(strategy_name, raw_options)
        if isinstance(raw_params, Mapping):
            params = StrategyParams(**_validate_params(raw_params))
        elif isinstance(raw_params, StrategyParams):
            params = raw_params
        else:
            raise TypeError("params must be a mapping or StrategyParams")
        for key in ("start", "end"):
            if isinstance(raw.get(key), str):
                raw[key] = date.fromisoformat(raw[key])
        if raw.get("artifact_dir") is not None:
            raw["artifact_dir"] = Path(raw["artifact_dir"])
        return cls(params=params, runtime=dict(runtime), strategy_name=strategy_name,
                   strategy_options=strategy_options, **raw)

    def canonical_payload(self) -> Mapping[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "initial_cash": self.initial_cash,
            "frequency": self.frequency,
            "benchmark": self.benchmark,
            "params": asdict(self.params),
        }
        # The default strategy stays out of the payload so historical config_ids
        # are unchanged; any other strategy is part of the run's identity.
        if self.strategy_name != strategies.DEFAULT_STRATEGY:
            payload["strategy"] = {"name": self.strategy_name}
        # Resolved options (defaults included) are part of the identity, so changing a
        # default changes config_id.  Strategies without an options type add nothing.
        if self.strategy_options:
            payload.setdefault("strategy", {})["options"] = dict(self.strategy_options)
        return payload

    @property
    def config_id(self) -> str:
        encoded = json.dumps(self.canonical_payload(), sort_keys=True, separators=(",", ":"), default=str)
        return sha256(encoded.encode("utf-8")).hexdigest()

    @property
    def runtime_config_id(self) -> str:
        """Fingerprint strategy plus explicit runtime paths and file contents."""
        runtime_payload: dict[str, Any] = {}
        # The manual instrument table is deliberately outside run identity: it
        # only maps a code to static exchange/account rules and must not change
        # historical config fingerprints.
        excluded = {"instruments_path"}
        for key, value in self.runtime.items():
            if key in excluded:
                continue
            if isinstance(value, (str, Path)):
                path = Path(value)
                item: dict[str, Any] = {"path": str(path)}
                if path.is_file():
                    item["sha256"] = sha256(path.read_bytes()).hexdigest()
                    item["size_bytes"] = path.stat().st_size
                runtime_payload[key] = item
            else:
                runtime_payload[key] = value
        payload = {**dict(self.canonical_payload()), "runtime": runtime_payload}
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        return sha256(encoded.encode("utf-8")).hexdigest()


def load_config(path: str | Path) -> BacktestConfig:
    """Load the project's YAML configuration without making YAML a runtime API."""
    try:
        yaml = import_module("yaml")
    except ImportError as exc:  # pragma: no cover - exercised only in minimal installs
        raise RuntimeError("loading YAML configs requires PyYAML; use BacktestConfig.from_mapping instead") from exc
    source = Path(path)
    with source.open(encoding="utf-8") as stream:
        values = yaml.safe_load(stream)
    if not isinstance(values, Mapping):
        raise ValueError("backtest config must be a mapping")
    return BacktestConfig.from_mapping(values)
