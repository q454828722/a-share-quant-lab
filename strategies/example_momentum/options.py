"""Options of the example strategy (YAML section ``strategy.options``)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MomentumOptions:
    # Number of trading sessions the return is measured over.
    lookback_sessions: int = 120
    # Most recent sessions left out of the return (the classic "skip the last month").
    skip_sessions: int = 20

    def __post_init__(self) -> None:
        for name in ("lookback_sessions", "skip_sessions"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.lookback_sessions <= self.skip_sessions:
            raise ValueError("lookback_sessions must be greater than skip_sessions")
