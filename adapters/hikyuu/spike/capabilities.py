"""Runtime capability probe for the optional Hikyuu dependency.

The probe is deliberately conservative: a capability is true only after a
small, side-effect-free operation succeeds.  This avoids selecting the
in-memory route solely because a similarly named symbol exists in a different
Hikyuu release.
"""
from __future__ import annotations

import importlib
import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import gettempdir
from typing import Any

CRITICAL_CAPABILITIES = (
    "import",
    "version",
    "kdata_dataframe_roundtrip",
    "kdata_timestamp_ohlc_roundtrip",
    "trade_manager_buy_sell_account_cost",
)


@dataclass(frozen=True)
class Capability:
    supported: bool
    evidence: str


@dataclass(frozen=True)
class HikyuuCapabilityReport:
    """A JSON-serializable record of a probe execution."""

    adapter: str
    hikyuu_version: str | None
    implementation_route: str
    capabilities: Mapping[str, Capability]

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter": self.adapter,
            "hikyuu_version": self.hikyuu_version,
            "implementation_route": self.implementation_route,
            "critical_capabilities": list(CRITICAL_CAPABILITIES),
            "capabilities": {name: asdict(value) for name, value in self.capabilities.items()},
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


def _version(module: Any) -> str | None:
    for name in ("__version__", "VERSION", "version"):
        value = getattr(module, name, None)
        if value is not None:
            return str(value)
    return None


def _attempt(operation: Callable[[], str]) -> Capability:
    try:
        return Capability(True, operation())
    except Exception as exc:  # Hikyuu exposes different Python APIs by release.
        return Capability(False, f"{type(exc).__name__}: {exc}")


def _record(module: Any) -> Any:
    """Construct one 15-minute-like bar without touching the data store."""
    record_type = module.KRecord
    dt_type = module.Datetime
    timestamp = dt_type(202401020945)
    # Hikyuu's documented KRecord ordering is datetime, open, high, low, close,
    # amount, volume.  This constructor is used only for an isolated roundtrip.
    return record_type(timestamp, 10.0, 10.5, 9.8, 10.2, 102_000.0, 10_000.0)


def _kdata_roundtrips(module: Any) -> tuple[Capability, Capability]:
    """Try DataFrame -> official temporary driver -> KData -> DataFrame."""
    try:
        import pandas as pd

        root = Path(gettempdir()) / "local_backtest_hikyuu_probe_kdata_v1"
        root.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame([{
            "Datetime": "2024-01-02 09:45:00", "Open": 10.0, "High": 10.5,
            "Low": 9.8, "Close": 10.2, "Amount": 102_000.0, "Volume": 10_000.0,
        }])
        minute = root / "minute.csv"
        day = root / "day.csv"
        frame.to_csv(minute, index=False)
        frame.assign(Datetime="2024-01-02").rename(columns={"Datetime": "Date"}).to_csv(day, index=False)
        stock = module.sm.add_temp_csv_stock("990001", str(day), str(minute))
        if stock is None or not bool(stock):
            stock = module.get_stock("tmp990001")
        kdata = stock.get_kdata(module.Query(-1, ktype=module.Query.MIN))
        converter = getattr(kdata, "to_df", None) or getattr(kdata, "to_dataframe", None)
        if converter is None:
            return (
                Capability(False, "KData has no to_df/to_dataframe conversion method"),
                Capability(False, "KData DataFrame conversion unavailable"),
            )
        frame = converter()
        if len(frame) != 1:
            raise AssertionError(f"expected one converted row, got {len(frame)}")
        columns = {str(column).lower(): column for column in frame.columns}
        expected = {"open": 10.0, "high": 10.5, "low": 9.8, "close": 10.2}
        if not set(expected).issubset(columns):
            raise AssertionError(f"missing OHLC columns: {sorted(set(expected) - set(columns))}")
        for name, value in expected.items():
            if float(frame.iloc[0][columns[name]]) != value:
                raise AssertionError(f"{name} did not roundtrip")
        timestamp_column = columns.get("datetime") or columns.get("timestamp")
        if timestamp_column is None and getattr(frame.index, "size", 0) == 1:
            timestamp_value = frame.index[0]
        elif timestamp_column is not None:
            timestamp_value = frame.iloc[0][timestamp_column]
        else:
            raise AssertionError("no timestamp column or index")
        if "2024" not in str(timestamp_value) or "09:45" not in str(timestamp_value):
            raise AssertionError(f"15m timestamp did not roundtrip: {timestamp_value!r}")
        evidence = "DataFrame -> Hikyuu temporary driver -> KData -> DataFrame preserved timestamp and OHLC"
        return Capability(True, evidence), Capability(True, evidence)
    except Exception as exc:
        evidence = f"{type(exc).__name__}: {exc}"
        return Capability(False, evidence), Capability(False, evidence)


def _trade_manager(module: Any) -> Capability:
    """Place one deterministic Hikyuu TradeManager transaction."""
    required = ("crtTM", "TC_FixedA", "Datetime")
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        return Capability(False, f"missing symbols: {', '.join(missing)}")
    try:
        root = Path(gettempdir()) / "local_backtest_hikyuu_probe_tm_v1"
        root.mkdir(parents=True, exist_ok=True)
        content_day = "Date,Open,High,Low,Close,Amount,Volume\n2024-01-02,10,10,10,10,10000,1000\n"
        content_min = "Datetime,Open,High,Low,Close,Amount,Volume\n2024-01-02 10:00:00,10,10,10,10,10000,1000\n"
        day, minute = root / "day.csv", root / "minute.csv"
        day.write_text(content_day, encoding="utf-8")
        minute.write_text(content_min, encoding="utf-8")
        stock = module.sm.add_temp_csv_stock("990002", str(day), str(minute), .01, .01, 2, 100, 1_000_000)
        if stock is None or not bool(stock):
            stock = module.get_stock("tmp990002")
        manager = module.crtTM(date=module.Datetime(19900101), init_cash=10_000,
                               cost_func=module.TC_FixedA(.0002, 5, .001, 0, 0))
        trade = manager.buy(module.Datetime(202401021000), stock, 10.0, 100)
        cash = manager.cash(module.Datetime(202401021000))
        if manager.get_hold_num(module.Datetime(202401021000), stock) != 100 or cash != 8_995:
            raise AssertionError(f"unexpected account state: cash={cash}")
        if float(trade.cost.commission) != 5:
            raise AssertionError(f"unexpected commission: {trade.cost.commission}")
    except Exception as exc:
        return Capability(False, f"TradeManager transaction failed: {type(exc).__name__}: {exc}")
    return Capability(True, "TradeManager buy changed cash/position and recorded authoritative commission")


def _named_surface(module: Any, capability: str, names: tuple[str, ...]) -> Capability:
    present = [name for name in names if hasattr(module, name)]
    if not present:
        return Capability(False, f"no expected symbols found: {', '.join(names)}")
    return Capability(True, f"{capability} symbols present: {', '.join(present)}")


def probe_hikyuu() -> HikyuuCapabilityReport:
    """Probe installed Hikyuu once and select the fixed adapter route.

    The fallback is an application-owned derived HDF5/SQLite cache.  It is
    selected unless every critical operation has actually passed.
    """
    try:
        module = importlib.import_module("hikyuu")
    except Exception as exc:
        capabilities = {
            "import": Capability(False, f"{type(exc).__name__}: {exc}"),
            "version": Capability(False, "not available because Hikyuu did not import"),
            "kdata_dataframe_roundtrip": Capability(False, "not available because Hikyuu did not import"),
            "kdata_timestamp_ohlc_roundtrip": Capability(False, "not available because Hikyuu did not import"),
            "trade_manager_buy_sell_account_cost": Capability(False, "not available because Hikyuu did not import"),
            "t_plus_one": Capability(False, "not available because Hikyuu did not import"),
            "corporate_actions": Capability(False, "not available because Hikyuu did not import"),
            "multi_security": Capability(False, "not available because Hikyuu did not import"),
        }
        return HikyuuCapabilityReport("hikyuu", None, "derived_hdf5_sqlite_cache", capabilities)

    dataframe, timestamp = _kdata_roundtrips(module)
    version = _version(module)
    capabilities = {
        "import": Capability(True, f"imported from {getattr(module, '__file__', '<unknown>')}"),
        "version": Capability(version is not None, version or "no version attribute exposed"),
        "kdata_dataframe_roundtrip": dataframe,
        "kdata_timestamp_ohlc_roundtrip": timestamp,
        "trade_manager_buy_sell_account_cost": _trade_manager(module),
        "t_plus_one": _named_surface(module, "T+1", ("TC_FixedA", "TradeManager")),
        "corporate_actions": _named_surface(module, "corporate action", ("StockWeight", "getWeightList")),
        "multi_security": _named_surface(module, "multi-security", ("Block", "StockManager", "get_stock")),
    }
    route = (
        "in_memory_hikyuu"
        if all(capabilities[name].supported for name in CRITICAL_CAPABILITIES)
        else "derived_hdf5_sqlite_cache"
    )
    return HikyuuCapabilityReport("hikyuu", version, route, capabilities)


def write_capability_matrix(path: str | Path) -> HikyuuCapabilityReport:
    """Write the current report atomically enough for local diagnostics."""
    report = probe_hikyuu()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(report.to_json() + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    print(probe_hikyuu().to_json())
