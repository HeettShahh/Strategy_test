"""
Three-layer stop loss system for the GEX Gravity strategy.

Layer 1 — Structural GEX Stop:
    Stop is placed beyond the nearest meaningful opposing GEX level.
    If long at 345 and the nearest significant GEX below is at 340,
    the stop goes just below 340.

Layer 2 — ATR Safety Stop:
    Prevents absurdly tight stops when GEX levels are very close together.
    Uses ATR as a minimum stop distance.

Layer 3 — Thesis Invalidation Stop:
    If the GEX profile itself flips against the trade (even before
    price hits the hard stop), exit immediately. The informational
    edge has disappeared.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np

from gex_gravity.core import GEXProfile
from gex_gravity.signals import Direction, SignalResult


class StopReason(Enum):
    STRUCTURAL_GEX = "structural_gex"
    ATR_SAFETY = "atr_safety"
    THESIS_INVALIDATION = "thesis_invalidation"
    TARGET_REACHED = "target_reached"
    NONE = "none"


@dataclass(frozen=True)
class StopResult:
    """Stop loss evaluation result."""

    triggered: bool
    reason: StopReason
    stop_price: Optional[float]
    distance_to_stop_pct: float


class StopManager:
    """
    Manages the three-layer stop system.

    Parameters
    ----------
    atr : float
        Average True Range for minimum-distance calculation.
    structural_buffer_pct : float
        How far beyond the opposing GEX level to place the stop (0.002 = 0.2%).
    min_atr_multiple : float
        Minimum stop distance as a multiple of ATR.
    max_risk_pct : float
        Maximum allowed risk per trade as a percentage of entry price.
    thesis_invalidation_threshold : float
        If GEX bias flips beyond this threshold against the trade, exit.
    gex_significance_pct : float
        Minimum fraction of max GEX to count as a "significant" level.
    """

    def __init__(
        self,
        atr: float,
        structural_buffer_pct: float = 0.002,
        min_atr_multiple: float = 1.5,
        max_risk_pct: float = 0.03,
        thesis_invalidation_threshold: float = 0.15,
        gex_significance_pct: float = 0.20,
    ):
        self.atr = atr
        self.structural_buffer_pct = structural_buffer_pct
        self.min_atr_multiple = min_atr_multiple
        self.max_risk_pct = max_risk_pct
        self.thesis_invalidation_threshold = thesis_invalidation_threshold
        self.gex_significance_pct = gex_significance_pct

    def compute_stop(
        self,
        direction: Direction,
        entry_price: float,
        profile: GEXProfile,
    ) -> float:
        """
        Compute the hard stop-loss price from structural GEX and ATR.
        Combines layers 1 and 2.
        """
        structural_stop = self._structural_gex_stop(direction, entry_price, profile)
        atr_stop = self._atr_safety_stop(direction, entry_price)
        max_loss_stop = self._max_risk_stop(direction, entry_price)

        if direction == Direction.LONG:
            raw_stop = min(structural_stop, atr_stop)
            return max(raw_stop, max_loss_stop)
        elif direction == Direction.SHORT:
            raw_stop = max(structural_stop, atr_stop)
            return min(raw_stop, max_loss_stop)
        return entry_price

    def check_stop(
        self,
        direction: Direction,
        entry_price: float,
        current_price: float,
        stop_price: float,
        new_signal: Optional[SignalResult] = None,
    ) -> StopResult:
        """
        Check all three stop layers.

        Returns the first triggered stop, prioritizing thesis invalidation.
        """
        if new_signal is not None:
            invalidated = self._check_thesis_invalidation(direction, new_signal)
            if invalidated:
                dist = abs(current_price - entry_price) / entry_price if entry_price else 0
                return StopResult(
                    triggered=True,
                    reason=StopReason.THESIS_INVALIDATION,
                    stop_price=current_price,
                    distance_to_stop_pct=dist,
                )

        if direction == Direction.LONG and current_price <= stop_price:
            return StopResult(
                triggered=True,
                reason=StopReason.STRUCTURAL_GEX
                if self._is_near_gex_level(current_price, stop_price)
                else StopReason.ATR_SAFETY,
                stop_price=stop_price,
                distance_to_stop_pct=0.0,
            )

        if direction == Direction.SHORT and current_price >= stop_price:
            return StopResult(
                triggered=True,
                reason=StopReason.STRUCTURAL_GEX
                if self._is_near_gex_level(current_price, stop_price)
                else StopReason.ATR_SAFETY,
                stop_price=stop_price,
                distance_to_stop_pct=0.0,
            )

        if entry_price > 0:
            dist = abs(current_price - stop_price) / entry_price
        else:
            dist = 0.0

        return StopResult(
            triggered=False,
            reason=StopReason.NONE,
            stop_price=stop_price,
            distance_to_stop_pct=dist,
        )

    def _structural_gex_stop(
        self,
        direction: Direction,
        entry_price: float,
        profile: GEXProfile,
    ) -> float:
        """
        Find the nearest significant opposing GEX level and place
        the stop just beyond it.
        """
        if len(profile.strikes) == 0:
            return self._atr_safety_stop(direction, entry_price)

        abs_gex = np.abs(profile.net_gex)
        max_gex = abs_gex.max()
        if max_gex == 0:
            return self._atr_safety_stop(direction, entry_price)

        significance_mask = abs_gex >= (max_gex * self.gex_significance_pct)

        if direction == Direction.LONG:
            opposing_mask = (profile.strikes < entry_price) & significance_mask
            if not opposing_mask.any():
                return self._atr_safety_stop(direction, entry_price)
            nearest_opposing = float(profile.strikes[opposing_mask].max())
            return nearest_opposing * (1 - self.structural_buffer_pct)

        elif direction == Direction.SHORT:
            opposing_mask = (profile.strikes > entry_price) & significance_mask
            if not opposing_mask.any():
                return self._atr_safety_stop(direction, entry_price)
            nearest_opposing = float(profile.strikes[opposing_mask].min())
            return nearest_opposing * (1 + self.structural_buffer_pct)

        return entry_price

    def _atr_safety_stop(self, direction: Direction, entry_price: float) -> float:
        """Minimum stop distance based on ATR."""
        distance = self.atr * self.min_atr_multiple
        if direction == Direction.LONG:
            return entry_price - distance
        elif direction == Direction.SHORT:
            return entry_price + distance
        return entry_price

    def _max_risk_stop(self, direction: Direction, entry_price: float) -> float:
        """Hard maximum risk boundary."""
        if direction == Direction.LONG:
            return entry_price * (1 - self.max_risk_pct)
        elif direction == Direction.SHORT:
            return entry_price * (1 + self.max_risk_pct)
        return entry_price

    def _check_thesis_invalidation(
        self, direction: Direction, signal: SignalResult
    ) -> bool:
        """
        Layer 3: has the GEX landscape fundamentally changed against us?
        """
        threshold = self.thesis_invalidation_threshold
        if direction == Direction.LONG and signal.gex_bias < -threshold:
            return True
        if direction == Direction.SHORT and signal.gex_bias > threshold:
            return True
        return False

    def _is_near_gex_level(
        self, price: float, stop: float, tolerance: float = 0.005
    ) -> bool:
        return abs(price - stop) / max(price, 1e-9) < tolerance
