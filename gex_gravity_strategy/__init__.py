"""
Dynamic GEX Gravity / GEX Rotation Strategy

A regime-adaptive trading strategy that uses Gamma Exposure (GEX) profiles
to identify directional bias and price destinations, with VWAP confirmation
and a three-layer stop loss system.

Core Hypothesis:
    Price tends to migrate toward the side of the current price where the
    weighted GEX concentration is strongest. When price reaches that region
    and the GEX imbalance flips to the opposite side, the strategy exits
    and potentially reverses.
"""

__version__ = "0.1.0"
