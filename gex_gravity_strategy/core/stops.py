"""
Three-Layer Stop Loss System

Layer 1: Structural GEX Stop
    Based on the nearest meaningful GEX level on the OPPOSING side.
    If price breaks through that structure, the thesis is likely wrong.

Layer 2: ATR Safety Stop
    Prevents absurdly tight or wide stops. Ensures the stop is at
    least a minimum ATR distance away.

Layer 3: Thesis Invalidation Stop
    If the GEX landscape itself flips (recalculated in real-time),
    exit even if price hasn't hit the structural stop.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional

from .gex_profile import GEXProfile, GEXLevel
from .signal import Direction, GEXSignal


@dataclass
class StopLevel:
    """Complete stop loss specification for a trade."""
    structural_stop: float
    atr_stop: float
    effective_stop: float  # The one actually used
    stop_distance: float
    stop_distance_pct: float
    risk_per_unit: float
    layer_used: str  # Which layer determined the effective stop
    opposing_gex_level: Optional[float]


class StopLossManager:
    """
    Three-layer stop loss system tied to GEX structure.

    Parameters
    ----------
    atr_multiplier_min : float
        Minimum stop distance as ATR multiple. Prevents too-tight stops.
    atr_multiplier_max : float
        Maximum stop distance as ATR multiple. Prevents too-wide stops.
    structural_buffer_pct : float
        Buffer beyond the structural GEX level (e.g., 0.002 = 0.2%).
        Stop is placed slightly beyond the level, not exactly at it.
    max_risk_pct : float
        Maximum risk as percentage of entry price. Hard ceiling.
    min_gex_for_structure : float
        Minimum absolute GEX at a level to consider it "structural."
        Prevents using noise levels as stop references.
    """

    def __init__(
        self,
        atr_multiplier_min: float = 1.0,
        atr_multiplier_max: float = 3.0,
        structural_buffer_pct: float = 0.002,
        max_risk_pct: float = 0.03,
        min_gex_for_structure: float = 0.0,
    ):
        self.atr_multiplier_min = atr_multiplier_min
        self.atr_multiplier_max = atr_multiplier_max
        self.structural_buffer_pct = structural_buffer_pct
        self.max_risk_pct = max_risk_pct
        self.min_gex_for_structure = min_gex_for_structure

    def compute_stop(
        self,
        entry_price: float,
        direction: Direction,
        profile: GEXProfile,
        atr: float,
    ) -> StopLevel:
        """
        Compute the stop loss for a new trade.

        Parameters
        ----------
        entry_price : float
            The entry price of the trade.
        direction : Direction
            LONG or SHORT.
        profile : GEXProfile
            Current GEX profile at entry time.
        atr : float
            Current ATR value.

        Returns
        -------
        StopLevel
            Complete stop specification.
        """
        structural_stop, opposing_level = self._structural_stop(
            entry_price, direction, profile
        )

        atr_stop = self._atr_stop(entry_price, direction, atr)

        if direction == Direction.LONG:
            effective_stop = self._resolve_long_stop(
                entry_price, structural_stop, atr_stop, atr
            )
        elif direction == Direction.SHORT:
            effective_stop = self._resolve_short_stop(
                entry_price, structural_stop, atr_stop, atr
            )
        else:
            effective_stop = entry_price

        effective_stop = self._apply_max_risk(entry_price, direction, effective_stop)

        stop_distance = abs(entry_price - effective_stop)
        stop_distance_pct = stop_distance / entry_price if entry_price != 0 else 0

        layer_used = self._identify_layer(
            effective_stop, structural_stop, atr_stop, direction
        )

        return StopLevel(
            structural_stop=structural_stop,
            atr_stop=atr_stop,
            effective_stop=effective_stop,
            stop_distance=stop_distance,
            stop_distance_pct=stop_distance_pct,
            risk_per_unit=stop_distance,
            layer_used=layer_used,
            opposing_gex_level=opposing_level,
        )

    def _structural_stop(
        self,
        entry_price: float,
        direction: Direction,
        profile: GEXProfile,
    ) -> tuple[float, Optional[float]]:
        """
        Layer 1: Find the nearest meaningful opposing GEX level.

        For LONG: look for significant GEX level BELOW entry
        For SHORT: look for significant GEX level ABOVE entry
        """
        if direction == Direction.LONG:
            candidates = [
                l for l in profile.levels_below
                if abs(l.net_gex) >= self.min_gex_for_structure
            ]
            if not candidates:
                buffer = entry_price * self.structural_buffer_pct
                return entry_price - buffer, None

            nearest = max(candidates, key=lambda l: l.strike)
            buffer = entry_price * self.structural_buffer_pct
            stop = nearest.strike - buffer
            return stop, nearest.strike

        elif direction == Direction.SHORT:
            candidates = [
                l for l in profile.levels_above
                if abs(l.net_gex) >= self.min_gex_for_structure
            ]
            if not candidates:
                buffer = entry_price * self.structural_buffer_pct
                return entry_price + buffer, None

            nearest = min(candidates, key=lambda l: l.strike)
            buffer = entry_price * self.structural_buffer_pct
            stop = nearest.strike + buffer
            return stop, nearest.strike

        return entry_price, None

    def _atr_stop(
        self,
        entry_price: float,
        direction: Direction,
        atr: float,
    ) -> float:
        """
        Layer 2: ATR-based safety stop.

        Ensures stop is at least atr_multiplier_min * ATR away
        but no more than atr_multiplier_max * ATR away.
        """
        min_distance = self.atr_multiplier_min * atr

        if direction == Direction.LONG:
            return entry_price - min_distance
        elif direction == Direction.SHORT:
            return entry_price + min_distance

        return entry_price

    def _resolve_long_stop(
        self,
        entry_price: float,
        structural_stop: float,
        atr_stop: float,
        atr: float,
    ) -> float:
        """
        For longs, the stop should be BELOW entry.
        Choose the one that provides reasonable protection.
        """
        min_stop = entry_price - self.atr_multiplier_min * atr
        max_stop_distance = entry_price - self.atr_multiplier_max * atr

        if structural_stop > min_stop:
            return min_stop
        elif structural_stop < max_stop_distance:
            return max_stop_distance
        else:
            return structural_stop

    def _resolve_short_stop(
        self,
        entry_price: float,
        structural_stop: float,
        atr_stop: float,
        atr: float,
    ) -> float:
        """
        For shorts, the stop should be ABOVE entry.
        """
        min_stop = entry_price + self.atr_multiplier_min * atr
        max_stop_distance = entry_price + self.atr_multiplier_max * atr

        if structural_stop < min_stop:
            return min_stop
        elif structural_stop > max_stop_distance:
            return max_stop_distance
        else:
            return structural_stop

    def _apply_max_risk(
        self,
        entry_price: float,
        direction: Direction,
        current_stop: float,
    ) -> float:
        """Apply hard maximum risk constraint."""
        max_distance = entry_price * self.max_risk_pct

        if direction == Direction.LONG:
            min_allowed = entry_price - max_distance
            return max(current_stop, min_allowed)
        elif direction == Direction.SHORT:
            max_allowed = entry_price + max_distance
            return min(current_stop, max_allowed)

        return current_stop

    def _identify_layer(
        self,
        effective: float,
        structural: float,
        atr: float,
        direction: Direction,
    ) -> str:
        """Identify which layer determined the final stop."""
        tol = 0.001
        if abs(effective - structural) / max(abs(effective), 1.0) < tol:
            return "structural_gex"
        elif abs(effective - atr) / max(abs(effective), 1.0) < tol:
            return "atr_safety"
        else:
            return "atr_bounded_structural"

    def should_exit_thesis_invalidation(
        self,
        current_signal: GEXSignal,
        trade_direction: Direction,
        entry_bias_score: float,
    ) -> tuple[bool, str]:
        """
        Layer 3: Thesis invalidation check.

        Exit if:
            - The GEX bias has flipped to the opposite direction
            - The flip is significant (not just noise)

        Parameters
        ----------
        current_signal : GEXSignal
            The latest signal from recalculated GEX profile.
        trade_direction : Direction
            The direction of the current open trade.
        entry_bias_score : float
            The bias score at entry time.

        Returns
        -------
        tuple[bool, str]
            (should_exit, reason)
        """
        if trade_direction == Direction.FLAT:
            return False, "No open position"

        if trade_direction == Direction.LONG and current_signal.bias_score < -self.structural_buffer_pct:
            if current_signal.direction == Direction.SHORT:
                return True, (
                    f"Thesis invalidated: was LONG (entry bias {entry_bias_score:.3f}), "
                    f"GEX now bearish (bias {current_signal.bias_score:.3f})"
                )

        if trade_direction == Direction.SHORT and current_signal.bias_score > self.structural_buffer_pct:
            if current_signal.direction == Direction.LONG:
                return True, (
                    f"Thesis invalidated: was SHORT (entry bias {entry_bias_score:.3f}), "
                    f"GEX now bullish (bias {current_signal.bias_score:.3f})"
                )

        return False, "Thesis intact"
