"""Gross-exposure overlays: point-in-time risk controllers that scale a target plan.

Each overlay maps an :class:`OverlayContext` to a gross exposure in ``[0, 1]`` or
``None`` (no control applies / data unavailable).  The algorithm bodies are the
ones that used to live on ``BacktestRunner``; only the source of the inputs changed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from math import isfinite
from typing import Any, Protocol, cast

from contracts.models import SecurityId, StrategyParams

# record(kind, asof, **details) -> None; appends a runtime diagnostic.
DiagnosticRecorder = Callable[..., None]


@dataclass(frozen=True)
class OverlayContext:
    """Everything an overlay may read.  Only observations up to ``asof`` are legal."""

    asof: date
    params: StrategyParams
    market_data: Any
    record: DiagnosticRecorder
    formal: bool = False
    # Marked equity rows strictly before the signal day (drawdown / hybrid).
    equity_history: Sequence[Mapping[str, object]] = ()
    initial_cash: float = 0.0
    # Securities of the selection (portfolio-level overlays only).
    securities: Sequence[SecurityId] = ()


class ExposureOverlay(Protocol):
    """A risk controller returning gross exposure in [0, 1], or None."""

    # True when the exposure depends on the selected basket and therefore cannot be
    # evaluated by the intra-period daily risk control.
    uses_selection: bool

    def exposure(self, ctx: OverlayContext) -> float | None: ...


class MarketVolOverlay:
    """Market-volatility target (``vol_*`` fields)."""

    uses_selection = False

    def exposure(self, ctx: OverlayContext) -> float | None:
        asof = ctx.asof
        params = ctx.params
        try:
            ann_vol = ctx.market_data.market_volatility(asof, int(params.vol_lookback_days))
        except Exception as exc:
            if ctx.formal:
                raise RuntimeError("formal volatility provider failed") from exc
            ctx.record("volatility_provider_failed", asof, error=str(exc))
            return None
        if ann_vol is None:
            if ctx.formal:
                raise RuntimeError(f"formal volatility data unavailable at {asof.isoformat()}")
            ctx.record("volatility_data_unavailable", asof)
            return None
        if not isfinite(ann_vol) or ann_vol < 0:
            raise ValueError("volatility must be finite and non-negative")
        lo = float(params.vol_min_annualized)
        hi = float(params.vol_max_annualized)
        floor = float(params.vol_min_exposure)
        if hi <= lo:
            return 1.0
        if ann_vol <= lo:
            return 1.0
        if ann_vol >= hi:
            return floor
        return 1.0 - (1.0 - floor) * (ann_vol - lo) / (hi - lo)


class DrawdownOverlay:
    """Portfolio drawdown target.  Uses only marked equity strictly before the
    signal day (the runner appends the close mark after each day, so the
    current day is never included).  Drawdown below ``dd_recovery`` keeps
    full exposure; at/above ``dd_full`` drops to ``dd_min_exposure``.
    """

    uses_selection = False

    def exposure(self, ctx: OverlayContext) -> float | None:
        equity_history = ctx.equity_history
        params = ctx.params
        if not equity_history:
            return None
        values = [float(cast(float, row["equity"])) for row in equity_history]
        if any(not isfinite(value) or value < 0 for value in values):
            raise ValueError("invalid NAV in drawdown risk controller")
        peak = max(ctx.initial_cash, *values)
        current = values[-1]
        drawdown = 1.0 - current / peak if peak > 0 else 0.0
        recovery = float(params.dd_recovery)
        full = float(params.dd_full)
        floor = float(params.dd_min_exposure)
        if full <= recovery:
            return 1.0
        if drawdown <= recovery:
            return 1.0
        if drawdown >= full:
            return floor
        return 1.0 - (1.0 - floor) * (drawdown - recovery) / (full - recovery)


class TrendOverlay:
    """Market trend filter using the cross-sectional average close vs its MA.

    price above MA + band -> full exposure; below MA - band -> trend_exposure;
    linear ramp inside the band avoids a hard on/off switch.
    """

    uses_selection = False

    def exposure(self, ctx: OverlayContext) -> float | None:
        asof = ctx.asof
        params = ctx.params
        period = max(2, int(params.trend_period))
        try:
            prices = ctx.market_data.market_trend_prices(asof, period)
        except Exception as exc:
            if ctx.formal:
                raise RuntimeError("formal trend provider failed") from exc
            ctx.record("trend_provider_failed", asof, error=str(exc))
            return None
        if len(prices) < max(10, period // 2):
            if ctx.formal:
                raise RuntimeError(f"formal trend data unavailable at {asof.isoformat()}")
            ctx.record("trend_data_unavailable", asof)
            return None
        closes = [float(v) for _, v in prices]
        if len(closes) < period:
            if ctx.formal:
                raise RuntimeError("formal trend lookback is incomplete")
            return None
        window = closes[-period:]
        ma = sum(window) / len(window)
        last = closes[-1]
        band = float(params.trend_band)
        low = float(params.trend_exposure)
        if last >= ma * (1.0 + band):
            return 1.0
        if last <= ma * (1.0 - band):
            return low
        # Linear ramp from full exposure at MA*(1+band) down to trend_exposure.
        ratio = (last / ma - 1.0) / band  # in [-1, 1]
        return low + (1.0 - low) * (ratio + 1.0) / 2.0


class HybridOverlay:
    """Conservative ``min(vol, drawdown)``.  The vol leg only applies when
    ``vol_target_enabled``; a missing leg defers to the other one."""

    uses_selection = False

    def __init__(self) -> None:
        self._vol = MarketVolOverlay()
        self._drawdown = DrawdownOverlay()

    def exposure(self, ctx: OverlayContext) -> float | None:
        exposure: float | None = None
        if ctx.params.vol_target_enabled:
            exposure = self._vol.exposure(ctx)
        dd = self._drawdown.exposure(ctx)
        if exposure is None or dd is None:
            exposure = dd if exposure is None else exposure
        else:
            exposure = min(exposure, dd)
        return exposure


class PortfolioVolOverlay:
    """Ex-ante volatility of the equal-weight selected basket (PIT: closes up to asof)."""

    uses_selection = True

    def exposure(self, ctx: OverlayContext) -> float | None:
        asof = ctx.asof
        params = ctx.params
        securities = ctx.securities
        if not securities:
            return None
        lookback = int(params.pvol_lookback_days)
        loader = getattr(ctx.market_data, "adjusted_closes", None)
        if not callable(loader):
            ctx.record("portfolio_vol_unsupported", asof)
            return None
        closes = loader(securities, asof, lookback + 1)
        days = list(ctx.market_data.trading_days(asof - timedelta(days=lookback * 2 + 30), asof))[-(lookback + 1):]
        if len(days) < lookback + 1:
            ctx.record("portfolio_vol_history_short", asof)
            return None
        daily = [0.0] * lookback
        for security in securities:
            series = closes.get(security.code, {})
            last: float | None = None
            prices: list[float | None] = []
            for d in days:  # 停牌日沿用前价（收益记 0）
                last = series.get(d, last)
                prices.append(last)
            for i in range(1, len(prices)):
                a, b = prices[i - 1], prices[i]
                if a and b:
                    daily[i - 1] += (b / a - 1.0) / len(securities)
        mean = sum(daily) / len(daily)
        var = sum((x - mean) ** 2 for x in daily) / (len(daily) - 1)
        vol = (var ** 0.5) * (252 ** 0.5)
        if not isfinite(vol) or vol <= 0:
            return 1.0
        return max(float(params.pvol_min_exposure), min(1.0, float(params.pvol_target) / vol))
