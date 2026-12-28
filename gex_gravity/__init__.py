"""
Dynamic GEX Gravity / GEX Rotation Strategy

A generic, non-leaking options-based directional strategy that uses
Gamma Exposure (GEX) profiles to identify price destinations, VWAP
as a confirmation filter, and a three-layer stop loss system.
"""

from gex_gravity.core import GEXProfile, compute_gex_per_strike
from gex_gravity.signals import GEXGravitySignal, SignalResult
from gex_gravity.vwap import VWAP
from gex_gravity.stops import StopManager, StopResult
from gex_gravity.strategy import GEXGravityStrategy
from gex_gravity.backtest import BacktestEngine, BacktestResult
from gex_gravity.data_collector import (
    YFinanceCollector,
    TradierCollector,
    GreeksCalculator,
    DailySnapshotManager,
    collect_daily_snapshot,
)

__version__ = "0.2.0"

__all__ = [
    "GEXProfile",
    "compute_gex_per_strike",
    "GEXGravitySignal",
    "SignalResult",
    "VWAP",
    "StopManager",
    "StopResult",
    "GEXGravityStrategy",
    "BacktestEngine",
    "BacktestResult",
    "YFinanceCollector",
    "TradierCollector",
    "GreeksCalculator",
    "DailySnapshotManager",
    "collect_daily_snapshot",
]
