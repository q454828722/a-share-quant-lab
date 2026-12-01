"""Instrument rules and registry, including frozen config fingerprints."""

from __future__ import annotations

from pathlib import Path

import pytest

from contracts.instruments import (
    BOND_ETF_RULES,
    COMMODITY_ETF_RULES,
    CROSS_BORDER_ETF_RULES,
    DEFAULT_INSTRUMENT_RULES,
    DEFAULT_INSTRUMENTS_PATH,
    EQUITY_ETF_RULES,
    STOCK_RULES,
    InstrumentRegistry,
)
from contracts.models import AssetClass, InstrumentRules

CONFIGS = Path(__file__).parents[1] / "configs"

# Recorded before this phase (see artifacts/phase3-work/B/baseline_config_ids.tsv).


def test_default_rules_cover_every_asset_class() -> None:
    assert set(DEFAULT_INSTRUMENT_RULES) == set(AssetClass)
    assert STOCK_RULES == InstrumentRules(
        AssetClass.STOCK, 100, 0.01, False, True, True, None, True
    )
    assert EQUITY_ETF_RULES == InstrumentRules(
        AssetClass.EQUITY_ETF, 100, 0.001, False, False, False, 0.10, False
    )
    for rules in (BOND_ETF_RULES, COMMODITY_ETF_RULES, CROSS_BORDER_ETF_RULES):
        assert rules == InstrumentRules(
            rules.asset_class, 100, 0.001, True, False, False, 0.10, False
        )


def test_registry_loads_yaml_and_falls_back_to_stock(tmp_path: Path) -> None:
    path = tmp_path / "instruments.yaml"
    path.write_text(
        "instruments:\n"
        "  510300.SH: equity_etf\n"
        "  511010.SH: BOND_ETF\n",
        encoding="utf-8",
    )
    registry = InstrumentRegistry.load(path)

    assert registry.is_etf("510300.SH")
    assert registry.is_etf("511010.SH")
    assert registry.rules_for("511010.SH") == BOND_ETF_RULES
    assert registry.etf_codes == ("510300.SH", "511010.SH")
    # Unregistered securities, including ordinary stocks, keep stock rules.
    assert registry.rules_for("600000.SH") == STOCK_RULES
    assert not registry.is_etf("600000.SH")
    assert not registry.is_etf("510500.SH")


def test_repository_default_table_registers_only_the_four_etfs() -> None:
    registry = InstrumentRegistry.load_default()

    assert DEFAULT_INSTRUMENTS_PATH.is_file()
    assert registry.assignments == {
        "511010.SH": AssetClass.BOND_ETF,
        "511260.SH": AssetClass.BOND_ETF,
        "518880.SH": AssetClass.COMMODITY_ETF,
        "513100.SH": AssetClass.CROSS_BORDER_ETF,
    }


def test_missing_explicit_table_fails_but_missing_default_is_empty(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        InstrumentRegistry.load(tmp_path / "missing.yaml")

    assert InstrumentRegistry.empty().assignments == {}


def test_default_table_failures_degrade_to_empty_with_one_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "missing.yaml"
    monkeypatch.setattr("contracts.instruments.DEFAULT_INSTRUMENTS_PATH", missing)
    with pytest.warns(RuntimeWarning, match="instrument table unavailable"):
        assert InstrumentRegistry.load_default().assignments == {}

    broken = tmp_path / "broken.yaml"
    broken.write_text("instruments: [unterminated\n", encoding="utf-8")
    monkeypatch.setattr("contracts.instruments.DEFAULT_INSTRUMENTS_PATH", broken)
    with pytest.warns(RuntimeWarning, match="instrument table unavailable"):
        assert InstrumentRegistry.load_default().assignments == {}

    invalid = tmp_path / "invalid.yaml"
    invalid.write_text("instruments:\n  511010.SH: not_an_asset_class\n", encoding="utf-8")
    monkeypatch.setattr("contracts.instruments.DEFAULT_INSTRUMENTS_PATH", invalid)
    with pytest.warns(RuntimeWarning, match="instrument table unavailable"):
        assert InstrumentRegistry.load_default().assignments == {}


def test_explicit_table_failures_still_raise(tmp_path: Path) -> None:
    missing = tmp_path / "missing.yaml"
    with pytest.raises(FileNotFoundError):
        InstrumentRegistry.load(missing)

    invalid = tmp_path / "invalid.yaml"
    invalid.write_text("instruments:\n  511010.SH: not_an_asset_class\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown asset class"):
        InstrumentRegistry.load(invalid)

    from orchestration.factory import _instrument_registry

    with pytest.raises(FileNotFoundError):
        _instrument_registry({"instruments_path": str(missing)})


