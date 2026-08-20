"""
VWAP Confirmation Filter

VWAP is NOT the primary signal generator here. GEX determines direction
and destination. VWAP acts as a quality filter:

    - LONG signal + price above VWAP → high confidence, take the trade
    - LONG signal + price below VWAP → reduced confidence, wait or reduce size
    - SHORT signal + price below VWAP → high confidence, take the trade
    - SHORT signal + price above VWAP → reduced confidence, wait or reduce size

Additional VWAP conditions:
    - Price reclaiming VWAP after being below → potential LONG trigger
    - Price losing VWAP after being above → potential SHORT trigger
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional
from enum import Enum

from .signal import Direction


class VWAPConfidence(Enum):
    HIGH = "high"
    MODERATE = "moderate"
    LOW = "low"
    CONFLICTING = "conflicting"


@dataclass
class VWAPState:
    """Current VWAP analysis state."""
    vwap_value: float
    price_vs_vwap: float  # positive = above, negative = below
    price_vs_vwap_pct: float
    confidence: VWAPConfidence
    position_size_multiplier: float  # 0.0 to 1.0
    vwap_reclaim: bool  # Just crossed above
    vwap_loss: bool  # Just crossed below
    reason: str


class VWAPFilter:
    """
    VWAP-based trade quality filter.

    Parameters
    ----------
    reclaim_threshold_pct : float
        Price must be at least this far above VWAP (as % of VWAP)
        to count as a meaningful reclaim. Prevents noise crossings.
    conflict_reduction : float
        Position size multiplier when VWAP conflicts with GEX signal.
        E.g., 0.5 means half size. Set to 0.0 to reject conflicting trades.
    lookback_bars : int
        Number of bars to look back for VWAP cross detection.
    """

    def __init__(
        self,
        reclaim_threshold_pct: float = 0.001,
        conflict_reduction: float = 0.5,
        lookback_bars: int = 3,
    ):
        self.reclaim_threshold_pct = reclaim_threshold_pct
        self.conflict_reduction = conflict_reduction
        self.lookback_bars = lookback_bars

    def compute_vwap(self, bars: pd.DataFrame) -> pd.Series:
        """
        Compute VWAP from OHLCV bars.

        Parameters
        ----------
        bars : pd.DataFrame
            Must have columns: high, low, close, volume
            Index should be timestamps (intraday, same session).

        Returns
        -------
        pd.Series
            VWAP values aligned with bars index.
        """
        typical_price = (bars["high"] + bars["low"] + bars["close"]) / 3.0
        cumulative_tp_vol = (typical_price * bars["volume"]).cumsum()
        cumulative_vol = bars["volume"].cumsum()
        vwap = cumulative_tp_vol / cumulative_vol
        return vwap

    def evaluate(
        self,
        current_price: float,
        vwap_value: float,
        gex_direction: Direction,
        recent_prices: Optional[list[float]] = None,
        recent_vwaps: Optional[list[float]] = None,
    ) -> VWAPState:
        """
        Evaluate VWAP confirmation for a GEX signal.

        Parameters
        ----------
        current_price : float
            Current underlying price.
        vwap_value : float
            Current VWAP value.
        gex_direction : Direction
            The direction indicated by GEX analysis.
        recent_prices : list[float], optional
            Recent price history for cross detection.
        recent_vwaps : list[float], optional
            Recent VWAP values for cross detection.

        Returns
        -------
        VWAPState
            Complete VWAP evaluation.
        """
        price_diff = current_price - vwap_value
        price_diff_pct = price_diff / vwap_value if vwap_value != 0 else 0

        vwap_reclaim = False
        vwap_loss = False
        if recent_prices and recent_vwaps and len(recent_prices) >= 2:
            vwap_reclaim, vwap_loss = self._detect_crosses(
                recent_prices, recent_vwaps, current_price, vwap_value
            )

        confidence, size_mult, reason = self._assess_confidence(
            gex_direction, price_diff_pct, vwap_reclaim, vwap_loss
        )

        return VWAPState(
            vwap_value=vwap_value,
            price_vs_vwap=price_diff,
            price_vs_vwap_pct=price_diff_pct,
            confidence=confidence,
            position_size_multiplier=size_mult,
            vwap_reclaim=vwap_reclaim,
            vwap_loss=vwap_loss,
            reason=reason,
        )

    def _detect_crosses(
        self,
        recent_prices: list[float],
        recent_vwaps: list[float],
        current_price: float,
        current_vwap: float,
    ) -> tuple[bool, bool]:
        """Detect VWAP crosses in recent history."""
        threshold = current_vwap * self.reclaim_threshold_pct

        currently_above = current_price > current_vwap + threshold
        currently_below = current_price < current_vwap - threshold

        n = min(len(recent_prices), len(recent_vwaps), self.lookback_bars)
        was_below = any(
            recent_prices[-(i + 1)] < recent_vwaps[-(i + 1)] - threshold
            for i in range(n)
            if len(recent_prices) > i and len(recent_vwaps) > i
        )
        was_above = any(
            recent_prices[-(i + 1)] > recent_vwaps[-(i + 1)] + threshold
            for i in range(n)
            if len(recent_prices) > i and len(recent_vwaps) > i
        )

        reclaim = currently_above and was_below
        loss = currently_below and was_above

        return reclaim, loss

    def _assess_confidence(
        self,
        direction: Direction,
        price_vs_vwap_pct: float,
        vwap_reclaim: bool,
        vwap_loss: bool,
    ) -> tuple[VWAPConfidence, float, str]:
        """
        Assess confidence level based on VWAP alignment with GEX direction.
        """
        if direction == Direction.FLAT:
            return VWAPConfidence.MODERATE, 0.0, "No GEX direction; VWAP irrelevant"

        if direction == Direction.LONG:
            if price_vs_vwap_pct > self.reclaim_threshold_pct:
                if vwap_reclaim:
                    return (
                        VWAPConfidence.HIGH, 1.0,
                        "LONG: price above VWAP + fresh reclaim"
                    )
                return (
                    VWAPConfidence.HIGH, 1.0,
                    "LONG: price above VWAP, aligned with GEX"
                )
            elif price_vs_vwap_pct > -self.reclaim_threshold_pct:
                return (
                    VWAPConfidence.MODERATE, 0.75,
                    "LONG: price near VWAP, neutral confirmation"
                )
            else:
                return (
                    VWAPConfidence.CONFLICTING, self.conflict_reduction,
                    "LONG: price below VWAP, conflicts with GEX direction"
                )

        if direction == Direction.SHORT:
            if price_vs_vwap_pct < -self.reclaim_threshold_pct:
                if vwap_loss:
                    return (
                        VWAPConfidence.HIGH, 1.0,
                        "SHORT: price below VWAP + fresh loss"
                    )
                return (
                    VWAPConfidence.HIGH, 1.0,
                    "SHORT: price below VWAP, aligned with GEX"
                )
            elif price_vs_vwap_pct < self.reclaim_threshold_pct:
                return (
                    VWAPConfidence.MODERATE, 0.75,
                    "SHORT: price near VWAP, neutral confirmation"
                )
            else:
                return (
                    VWAPConfidence.CONFLICTING, self.conflict_reduction,
                    "SHORT: price above VWAP, conflicts with GEX direction"
                )

        return VWAPConfidence.MODERATE, 0.5, "Unknown state"
