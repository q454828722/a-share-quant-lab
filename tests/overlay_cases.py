"""Sample inputs and a scripted market for the exposure-overlay equivalence tests.

``make_cases`` builds the inputs only; the expected outputs in
``fixtures/overlay_cases.json`` were recorded from the pre-refactor runner
(``BacktestRunner._vol_exposure`` and friends) and must never be regenerated
from the new implementation.
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from types import SimpleNamespace
from typing import Any

from contracts.models import SecurityId

ASOF = date(2024, 3, 29)
INITIAL_CASH = 1_000_000.0


def _weekdays(end: date, count: int) -> list[date]:
    out: list[date] = []
    cursor = end
    while len(out) < count:
        if cursor.weekday() < 5:
            out.append(cursor)
        cursor -= timedelta(days=1)
    return out[::-1]


def build_market(spec: dict[str, Any]) -> tuple[SimpleNamespace, list[list[Any]]]:
    """Scripted market data.  Returns the namespace and the recorded call log."""
    calls: list[list[Any]] = []
    ns = SimpleNamespace()

    if "vol" in spec:
        vol = spec["vol"]

        def market_volatility(asof: date, lookback: int) -> Any:
            calls.append(["market_volatility", asof.isoformat(), lookback])
            if vol["kind"] == "raise":
                raise RuntimeError(vol["msg"])
            return None if vol["kind"] == "none" else vol["value"]

        ns.market_volatility = market_volatility

    if "trend" in spec:
        trend = spec["trend"]

        def market_trend_prices(asof: date, period: int) -> Any:
            calls.append(["market_trend_prices", asof.isoformat(), period])
            if trend["kind"] == "raise":
                raise RuntimeError(trend["msg"])
            return [(date.fromisoformat(d), v) for d, v in trend["prices"]]

        ns.market_trend_prices = market_trend_prices

    if "closes" in spec:
        closes = {
            code: {date.fromisoformat(d): v for d, v in series.items()}
            for code, series in spec["closes"].items()
        }

        def adjusted_closes(securities: Any, asof: date, sessions: int) -> Any:
            calls.append(["adjusted_closes", [s.code for s in securities], asof.isoformat(), sessions])
            return closes

        ns.adjusted_closes = adjusted_closes

    if "days" in spec:
        days = [date.fromisoformat(d) for d in spec["days"]]

        def trading_days(start: date, end: date) -> tuple[date, ...]:
            calls.append(["trading_days", start.isoformat(), end.isoformat()])
            return tuple(d for d in days if start <= d <= end)

        ns.trading_days = trading_days

    return ns, calls


def security_list(codes: list[str]) -> list[SecurityId]:
    return [SecurityId(code) for code in codes]


def make_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    def add(overlay: str, label: str, **fields: Any) -> None:
        case: dict[str, Any] = {
            "id": f"{overlay}-{label}", "overlay": overlay, "asof": ASOF.isoformat(),
            "params": {}, "market": {}, "equity": [], "securities": [], "formal": False,
        }
        case.update(fields)
        cases.append(case)

    # ---- market volatility -------------------------------------------------
    base = {"vol_min_annualized": 0.15, "vol_max_annualized": 0.4, "vol_min_exposure": 0.5}
    for v in (0.0, 0.1, 0.15, 0.2, 0.275, 0.3999, 0.4, 0.55, 1.5):
        add("vol", f"value-{v}", params=base, market={"vol": {"kind": "value", "value": v}})
    for v in (0.12, 0.3, 0.9):
        add("vol", f"alt-{v}", params={"vol_min_annualized": 0.1, "vol_max_annualized": 0.3,
                                       "vol_min_exposure": 0.2, "vol_lookback_days": 33},
            market={"vol": {"kind": "value", "value": v}})
    for v in (0.1, 0.3):
        add("vol", f"hi-le-lo-{v}", params={"vol_min_annualized": 0.3, "vol_max_annualized": 0.3},
            market={"vol": {"kind": "value", "value": v}})
    for formal in (False, True):
        add("vol", f"none-formal{formal}", params=base, formal=formal, market={"vol": {"kind": "none"}})
        add("vol", f"raise-formal{formal}", params=base, formal=formal,
            market={"vol": {"kind": "raise", "msg": "db offline"}})
        add("vol", f"normal-formal{formal}", params=base, formal=formal,
            market={"vol": {"kind": "value", "value": 0.25}})
    for bad in (-0.1, math.nan, math.inf):
        add("vol", f"invalid-{bad}", params=base, market={"vol": {"kind": "value", "value": bad}})
    add("vol", "int-vol-and-float-lookback", params={"vol_lookback_days": 20.0, "vol_min_exposure": 0},
        market={"vol": {"kind": "value", "value": 1}})

    # ---- drawdown ----------------------------------------------------------
    dd = {"dd_recovery": 0.03, "dd_full": 0.2, "dd_min_exposure": 0.45}

    def hist(values: list[float]) -> list[dict[str, Any]]:
        return [{"date": f"2024-01-{i + 2:02d}", "equity": v} for i, v in enumerate(values)]

    scenarios: dict[str, list[float]] = {
        "flat": [INITIAL_CASH] * 3,
        "rising": [1_010_000.0, 1_030_000.0, 1_050_000.0],
        "tiny-dd": [1_100_000.0, 1_090_000.0],
        "at-recovery": [1_000_000.0, 970_000.0],
        "mid-ramp": [1_000_000.0, 900_000.0],
        "from-peak-mid": [1_200_000.0, 1_100_000.0, 1_000_000.0],
        "at-full": [1_000_000.0, 800_000.0],
        "below-full": [1_000_000.0, 500_000.0],
        "zero-equity": [1_000_000.0, 0.0],
        "single": [987_654.321],
        "irrational": [1_000_000.0, 1_333_333.3333, 1_111_111.1111, 999_999.9999],
        "below-initial-peak-is-initial": [900_000.0, 880_000.0],
    }
    for name, values in scenarios.items():
        add("drawdown", name, params=dd, equity=hist(values))
    add("drawdown", "empty-history", params=dd, equity=[])
    add("drawdown", "negative", params=dd, equity=hist([1_000_000.0, -5.0]))
    add("drawdown", "nan", params=dd, equity=hist([1_000_000.0, math.nan]))
    add("drawdown", "inf", params=dd, equity=hist([1_000_000.0, math.inf]))
    add("drawdown", "full-le-recovery", params={"dd_recovery": 0.2, "dd_full": 0.1, "dd_min_exposure": 0.3},
        equity=hist([1_000_000.0, 700_000.0]))
    add("drawdown", "alt-params-ramp", params={"dd_recovery": 0.05, "dd_full": 0.15, "dd_min_exposure": 0.1},
        equity=hist([1_000_000.0, 920_000.0]))
    add("drawdown", "alt-params-floor", params={"dd_recovery": 0.05, "dd_full": 0.15, "dd_min_exposure": 0.1},
        equity=hist([1_000_000.0, 700_000.0]))
    add("drawdown", "small-initial-cash", params=dd, equity=hist([5.0, 4.0]), initial_cash=10.0)

    # ---- trend -------------------------------------------------------------
    def series(values: list[float]) -> list[list[Any]]:
        days = _weekdays(ASOF, len(values))
        return [[d.isoformat(), v] for d, v in zip(days, values, strict=True)]

    trend = {"trend_period": 20, "trend_band": 0.05, "trend_exposure": 0.5}
    flat20 = [10.0] * 20
    tr: dict[str, list[float]] = {
        "above-band": [10.0] * 19 + [11.0],
        "below-band": [10.0] * 19 + [9.0],
        "at-ma": flat20,
        "ramp-up": [10.0] * 19 + [10.3],
        "ramp-down": [10.0] * 19 + [9.8],
        "sine": [10 + math.sin(i / 3.0) for i in range(20)],
        "long-history": [8 + 0.05 * i for i in range(60)],
        "short-lt-min": [10.0] * 5,
        "half-period-only": [10.0] * 12,
    }
    for name, values in tr.items():
        for formal in (False, True):
            add("trend", f"{name}-formal{formal}", params=trend, formal=formal,
                market={"trend": {"kind": "prices", "prices": series(values)}})
    add("trend", "period-clamped-to-2", params={"trend_period": 1, "trend_band": 0.02, "trend_exposure": 0.4},
        market={"trend": {"kind": "prices", "prices": series([10.0 + 0.1 * i for i in range(12)])}})
    add("trend", "period-60-default", params={},
        market={"trend": {"kind": "prices", "prices": series([10 + math.cos(i / 7.0) for i in range(80)])}})
    add("trend", "period-60-incomplete", params={},
        market={"trend": {"kind": "prices", "prices": series([10 + math.cos(i / 7.0) for i in range(40)])}})
    add("trend", "period-60-incomplete-formal", params={}, formal=True,
        market={"trend": {"kind": "prices", "prices": series([10 + math.cos(i / 7.0) for i in range(40)])}})
    for formal in (False, True):
        add("trend", f"raise-formal{formal}", params=trend, formal=formal,
            market={"trend": {"kind": "raise", "msg": "no trend table"}})

    # ---- hybrid (min(vol, drawdown)) --------------------------------------
    hy = {**base, **dd, "risk_mode": "hybrid"}
    volspec: dict[str, Any] = {
        "v-low": {"kind": "value", "value": 0.1}, "v-mid": {"kind": "value", "value": 0.3},
        "v-high": {"kind": "value", "value": 0.8}, "v-none": {"kind": "none"},
        "v-raise": {"kind": "raise", "msg": "vol down"},
    }
    for vname, vs in volspec.items():
        for ename, ev in (("e-empty", []), ("e-mid", scenarios["mid-ramp"]), ("e-full", scenarios["below-full"]),
                          ("e-flat", scenarios["flat"])):
            for enabled in (True, False):
                for formal in (False, True):
                    if enabled is False and (vname, formal) not in {("v-mid", False), ("v-raise", True)}:
                        continue
                    add("hybrid", f"{vname}-{ename}-en{enabled}-f{formal}",
                        params={**hy, "vol_target_enabled": enabled}, formal=formal,
                        market={"vol": vs}, equity=hist(ev))
    for mode in ("Hybrid", "HYBRID"):
        for vname in ("v-mid", "v-high", "v-none"):
            for ename in ("e-mid", "e-full"):
                evs = scenarios["mid-ramp"] if ename == "e-mid" else scenarios["below-full"]
                add("hybrid", f"mode-{mode}-{vname}-{ename}", params={**hy, "risk_mode": mode},
                    market={"vol": volspec[vname]}, equity=hist(evs))
    add("hybrid", "dd-invalid", params={**hy, "vol_target_enabled": True},
        market={"vol": volspec["v-mid"]}, equity=hist([1_000_000.0, -1.0]))

    # ---- portfolio vol -----------------------------------------------------
    lb = 5
    days = [d.isoformat() for d in _weekdays(ASOF, 12)]
    pv = {"pvol_lookback_days": lb, "pvol_target": 0.15, "pvol_min_exposure": 0.3}
    window = days[-(lb + 1):]

    def px(values: list[float | None], keys: list[str] = window) -> dict[str, float]:
        return {k: v for k, v in zip(keys, values, strict=True) if v is not None}  # type: ignore[misc]

    closes_cases: dict[str, tuple[list[str], dict[str, dict[str, float]]]] = {
        "constant": (["600000.SH"], {"600000.SH": px([10.0] * 6)}),
        "mild": (["600000.SH"], {"600000.SH": px([10.0, 10.05, 10.0, 10.04, 10.01, 10.06])}),
        "wild": (["600000.SH"], {"600000.SH": px([10.0, 11.0, 9.5, 10.8, 9.0, 11.5])}),
        "two-names": (["600000.SH", "000001.SZ"],
                      {"600000.SH": px([10.0, 10.2, 10.1, 10.4, 10.3, 10.5]),
                       "000001.SZ": px([5.0, 4.9, 5.1, 5.0, 5.2, 5.1])}),
        "suspended-carry": (["600000.SH"], {"600000.SH": px([10.0, 10.2, None, None, 10.5, 10.4])}),
        "missing-code": (["600000.SH", "000002.SZ"], {"600000.SH": px([10.0, 10.3, 10.1, 10.6, 10.2, 10.9])}),
        "leading-gap": (["600000.SH"], {"600000.SH": px([None, None, 10.0, 10.5, 10.2, 10.8])}),
        "zero-price": (["600000.SH"], {"600000.SH": px([10.0, 0.0, 10.0, 10.5, 10.2, 10.8])}),
        "five-names": ([f"60000{i}.SH" for i in range(5)],
                       {c: px([10 + i * 0.1 + (j % 3) * 0.15 for j in range(6)])
                        for i, c in enumerate(f"60000{i}.SH" for i in range(5))}),
        "empty-closes": (["600000.SH"], {}),
        "big-gap-up": (["600000.SH"], {"600000.SH": px([10.0, 10.0, 10.0, 10.0, 10.0, 14.0])}),
    }
    for name, (codes, closes) in closes_cases.items():
        add("portfolio_vol", name, params=pv, securities=codes,
            market={"closes": closes, "days": days})
    for target, floor_ in ((0.05, 0.3), (0.05, 0.6), (5.0, 0.3), (0.15, 0.9)):
        add("portfolio_vol", f"target-{target}-floor-{floor_}",
            params={**pv, "pvol_target": target, "pvol_min_exposure": floor_}, securities=["600000.SH"],
            market={"closes": {"600000.SH": px([10.0, 11.0, 9.5, 10.8, 9.0, 11.5])}, "days": days})
    add("portfolio_vol", "empty-selection", params=pv, securities=[],
        market={"closes": {}, "days": days})
    add("portfolio_vol", "loader-missing", params=pv, securities=["600000.SH"], market={"days": days})
    add("portfolio_vol", "history-short", params=pv, securities=["600000.SH"],
        market={"closes": {"600000.SH": px([10.0] * 6)}, "days": days[-4:]})
    add("portfolio_vol", "history-just-enough", params=pv, securities=["600000.SH"],
        market={"closes": {"600000.SH": px([10.0, 10.1, 10.0, 10.2, 10.1, 10.3])}, "days": days[-6:]})
    add("portfolio_vol", "lookback-10", params={**pv, "pvol_lookback_days": 10}, securities=["600000.SH"],
        market={"closes": {"600000.SH": {d: 10 + 0.3 * math.sin(i) for i, d in enumerate(days[-11:])}},
                "days": days})
    add("portfolio_vol", "lookback-10-short", params={**pv, "pvol_lookback_days": 10}, securities=["600000.SH"],
        market={"closes": {"600000.SH": px([10.0] * 6)}, "days": days[-8:]})

    # ---- dispatch: runner._make_plan rule over risk_mode ------------------
    full_market = {"vol": {"kind": "value", "value": 0.3},
                   "trend": {"kind": "prices", "prices": series([10.0] * 19 + [9.0])},
                   "closes": {"600000.SH": px([10.0, 11.0, 9.5, 10.8, 9.0, 11.5])}, "days": days}
    full_params = {**base, **dd, **trend, **pv}
    for mode in ("none", "NONE", "", None, "vol", "VOL", "Vol", "drawdown", "DRAWDOWN", "trend", "Trend",
                 "hybrid", "HYBRID", "portfolio_vol", "PORTFOLIO_VOL", "foo", " vol", "vol "):
        for enabled in (True, False):
            for eq in ([], scenarios["mid-ramp"]):
                for kind in ("dispatch", "dispatch_daily"):
                    add(kind, f"{mode!r}-en{enabled}-eq{len(eq)}",
                        params={**full_params, "risk_mode": mode, "vol_target_enabled": enabled},
                        securities=["600000.SH"], market=full_market, equity=hist(eq))
    return cases
