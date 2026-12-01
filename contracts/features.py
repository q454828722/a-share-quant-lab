"""Name -> market-data-method table behind :class:`contracts.ports.FeaturePort`.

Every feature name only forwards to an existing market-data method with the
same argument meaning; there is no extra query and no caching here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import date
from typing import Any

from .models import SecurityId

_Forward = Callable[[Any, date, "Sequence[SecurityId] | None", Mapping[str, Any]], Any]

FEATURE_TABLE: Mapping[str, _Forward] = {
    "factor_snapshot": lambda md, asof, secs, opt: md.factor_snapshot(asof, **opt),
    "momentum": lambda md, asof, secs, opt: md.momentums(secs, asof, opt["lookback_days"]),
    "industry": lambda md, asof, secs, opt: md.industry_map(asof, **opt),
    "market_vol": lambda md, asof, secs, opt: md.market_volatility(asof, **opt),
    "market_trend": lambda md, asof, secs, opt: md.market_trend_prices(asof, **opt),
    "daily_close": lambda md, asof, secs, opt: md.adjusted_closes(secs, asof, opt["sessions"]),
}


def feature_names() -> list[str]:
    return sorted(FEATURE_TABLE)


def dispatch_feature(market_data: Any, name: str, asof: date,
                     securities: Sequence[SecurityId] | None, options: Mapping[str, Any]) -> Any:
    try:
        forward = FEATURE_TABLE[name]
    except KeyError:
        raise KeyError(f"unknown feature {name!r}; available: {', '.join(feature_names())}") from None
    return forward(market_data, asof, securities, options)


class LegacyMarketFeaturePort:
    """Adapts an object that only implements the old per-feature methods."""

    def __init__(self, market_data: Any) -> None:
        self._market_data = market_data

    def feature(self, name: str, asof: date, securities: Sequence[SecurityId] | None = None, **options: Any) -> Any:
        return dispatch_feature(self._market_data, name, asof, securities, options)


def feature_port_for(market_data: Any) -> Any:
    """``market_data`` itself when its *class* defines ``feature``, else a legacy adapter around it.

    Looking at the type (not the instance) keeps ``__getattr__`` proxies on the
    old per-method path, so methods a wrapper overrides are never bypassed.
    """
    if callable(getattr(type(market_data), "feature", None)):
        return market_data
    return LegacyMarketFeaturePort(market_data)
