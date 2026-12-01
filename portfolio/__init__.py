"""Position-sizing building blocks: exposure overlays, daily risk control, in-account sleeve."""

from __future__ import annotations

from contracts.models import StrategyParams

from .overlays import (
    DrawdownOverlay,
    ExposureOverlay,
    HybridOverlay,
    MarketVolOverlay,
    OverlayContext,
    PortfolioVolOverlay,
    TrendOverlay,
)

__all__ = [
    "DrawdownOverlay", "ExposureOverlay", "HybridOverlay", "MarketVolOverlay", "OverlayContext",
    "PortfolioVolOverlay", "TrendOverlay", "exposure_for", "overlay_for",
]


def overlay_for(params: StrategyParams) -> ExposureOverlay | None:
    """Map ``params.risk_mode`` to its overlay (None: no overlay, planner keeps only the cash buffer).

    'none'/empty -> None; 'vol' -> market vol target (only when ``vol_target_enabled``);
    'drawdown'; 'trend'; 'hybrid' -> min(vol, drawdown); 'portfolio_vol'.
    Matching is case-insensitive; an unknown mode behaves like 'none'.
    """
    mode = (params.risk_mode or "none").lower()
    if mode == "none":
        return None
    if mode == "vol":
        return MarketVolOverlay() if params.vol_target_enabled else None
    if mode == "drawdown":
        return DrawdownOverlay()
    if mode == "hybrid":
        return HybridOverlay()
    if mode == "trend":
        return TrendOverlay()
    if mode == "portfolio_vol":
        return PortfolioVolOverlay()
    return None


def exposure_for(ctx: OverlayContext, *, selection_based: bool = True) -> float | None:
    """Exposure of the configured overlay; ``selection_based=False`` skips overlays that
    need the selected basket (the daily risk control has none)."""
    overlay = overlay_for(ctx.params)
    if overlay is None or (overlay.uses_selection and not selection_based):
        return None
    return overlay.exposure(ctx)
