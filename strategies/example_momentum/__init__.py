"""Example strategy package; importing it registers the strategy as ``"example_momentum"``."""

from strategies import register
from strategies.example_momentum.options import MomentumOptions
from strategies.example_momentum.strategy import MomentumStrategy

register("example_momentum", MomentumStrategy, options_type=MomentumOptions)

__all__ = ["MomentumOptions", "MomentumStrategy"]
