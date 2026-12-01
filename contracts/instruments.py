"""Manual instrument-rule table for exchange-traded funds (ETFs).

The table is intentionally tiny and human-confirmed: only securities that a run
actually needs are registered.  Everything else falls back to the stock rules,
which keeps the historical stock path byte-for-byte unchanged.

The table is *not* part of a run's identity: it is neither in ``config_id`` nor
in ``runtime_config_id`` (see :meth:`BacktestConfig.runtime_config_id`).
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from contracts.models import AssetClass, InstrumentRules, SecurityId

#: Repository default, overridable by ``runtime.instruments_path``.
DEFAULT_INSTRUMENTS_PATH = Path(__file__).resolve().parents[1] / "configs" / "instruments.yaml"

STOCK_RULES = InstrumentRules(
    asset_class=AssetClass.STOCK,
    lot_size=100,
    tick_size=0.01,
    t_plus_zero=False,
    stamp_tax=True,
    transfer_fee=True,
    price_limit_ratio=None,
    dividend_taxable=True,
)

EQUITY_ETF_RULES = InstrumentRules(
    asset_class=AssetClass.EQUITY_ETF,
    lot_size=100,
    tick_size=0.001,
    t_plus_zero=False,
    stamp_tax=False,
    transfer_fee=False,
    price_limit_ratio=0.10,
    dividend_taxable=False,
)

BOND_ETF_RULES = InstrumentRules(
    asset_class=AssetClass.BOND_ETF,
    lot_size=100,
    tick_size=0.001,
    t_plus_zero=True,
    stamp_tax=False,
    transfer_fee=False,
    price_limit_ratio=0.10,
    dividend_taxable=False,
)

COMMODITY_ETF_RULES = InstrumentRules(
    asset_class=AssetClass.COMMODITY_ETF,
    lot_size=100,
    tick_size=0.001,
    t_plus_zero=True,
    stamp_tax=False,
    transfer_fee=False,
    price_limit_ratio=0.10,
    dividend_taxable=False,
)

CROSS_BORDER_ETF_RULES = InstrumentRules(
    asset_class=AssetClass.CROSS_BORDER_ETF,
    lot_size=100,
    tick_size=0.001,
    t_plus_zero=True,
    stamp_tax=False,
    transfer_fee=False,
    price_limit_ratio=0.10,
    dividend_taxable=False,
)

DEFAULT_INSTRUMENT_RULES: Mapping[AssetClass, InstrumentRules] = {
    AssetClass.STOCK: STOCK_RULES,
    AssetClass.EQUITY_ETF: EQUITY_ETF_RULES,
    AssetClass.BOND_ETF: BOND_ETF_RULES,
    AssetClass.COMMODITY_ETF: COMMODITY_ETF_RULES,
    AssetClass.CROSS_BORDER_ETF: CROSS_BORDER_ETF_RULES,
}

_ETF_CLASSES = frozenset(
    {
        AssetClass.EQUITY_ETF,
        AssetClass.BOND_ETF,
        AssetClass.COMMODITY_ETF,
        AssetClass.CROSS_BORDER_ETF,
    }
)


def _security_code(security: SecurityId | str) -> str:
    return security.code if isinstance(security, SecurityId) else SecurityId(str(security)).code


def _asset_class(value: Any) -> AssetClass:
    if isinstance(value, AssetClass):
        return value
    try:
        return AssetClass(str(value).strip().lower())
    except ValueError as exc:
        available = ", ".join(sorted(item.value for item in AssetClass))
        raise ValueError(f"unknown asset class {value!r}; available: {available}") from exc


@dataclass(frozen=True)
class InstrumentRegistry:
    """Immutable mapping ``SecurityId -> AssetClass`` with stock fallback."""

    _assignments: Mapping[str, AssetClass]

    def __init__(self, assignments: Mapping[str, AssetClass | str] | None = None) -> None:
        normalized = {
            _security_code(code): _asset_class(asset_class)
            for code, asset_class in dict(assignments or {}).items()
        }
        object.__setattr__(self, "_assignments", normalized)

    @classmethod
    def load(cls, path: str | Path | None = None) -> InstrumentRegistry:
        """Load a YAML table; ``None`` uses the repository default.

        An explicit path must exist and parse, otherwise the error propagates.
        The repository default is best-effort: a missing file, a YAML parse
        failure or invalid contents degrade to an empty registry (all
        securities use stock rules) and emit exactly one ``RuntimeWarning``.
        This keeps a pure stock backtest working in installations that do not
        ship ``configs/instruments.yaml``.
        """
        explicit = path is not None
        source = Path(path) if explicit else DEFAULT_INSTRUMENTS_PATH
        try:
            return cls._load_file(source)
        except Exception as exc:
            if explicit:
                raise
            warnings.warn(
                "instrument table unavailable at "
                f"{source} ({type(exc).__name__}: {exc}); "
                "continuing with an empty registry (all securities use stock rules)",
                RuntimeWarning,
                stacklevel=2,
            )
            return cls()

    @classmethod
    def _load_file(cls, source: Path) -> InstrumentRegistry:
        if not source.is_file():
            raise FileNotFoundError(f"instruments table does not exist: {source}")
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - PyYAML is a project dependency
            raise RuntimeError("loading the instruments table requires PyYAML") from exc
        with source.open(encoding="utf-8") as stream:
            payload = yaml.safe_load(stream)
        if payload is None:
            return cls()
        if not isinstance(payload, Mapping):
            raise ValueError(f"instruments table must be a mapping: {source}")
        raw = payload.get("instruments", payload)
        if not isinstance(raw, Mapping):
            raise ValueError(f"instruments table 'instruments' section must be a mapping: {source}")
        return cls(raw)

    @classmethod
    def load_default(cls) -> InstrumentRegistry:
        return cls.load(None)

    @classmethod
    def empty(cls) -> InstrumentRegistry:
        return cls()

    @property
    def assignments(self) -> Mapping[str, AssetClass]:
        return dict(self._assignments)

    @property
    def etf_codes(self) -> tuple[str, ...]:
        return tuple(sorted(code for code, asset_class in self._assignments.items() if asset_class in _ETF_CLASSES))

    def asset_class_for(self, security: SecurityId | str) -> AssetClass:
        return self._assignments.get(_security_code(security), AssetClass.STOCK)

    def rules_for(self, security: SecurityId | str) -> InstrumentRules:
        return DEFAULT_INSTRUMENT_RULES[self.asset_class_for(security)]

    def is_etf(self, security: SecurityId | str) -> bool:
        return self.asset_class_for(security) in _ETF_CLASSES
