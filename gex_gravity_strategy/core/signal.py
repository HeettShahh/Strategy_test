"""
GEX Signal Generator

Implements the core "GEX Gravity" hypothesis:
    Price tends to migrate toward the side where weighted GEX concentration
    is strongest. Nearby strikes have more influence than distant ones.

Signal Components:
    1. GEX Bias Score: normalized [-1, +1] measuring upper vs lower imbalance
    2. Destination Strike: the specific GEX level price is likely to travel toward
    3. Signal Strength: confidence measure based on imbalance magnitude
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional
from enum import Enum

from .gex_profile import GEXProfile, GEXLevel


class Direction(Enum):
    LONG = 1
    SHORT = -1
    FLAT = 0


@dataclass
class GEXSignal:
    """Complete trading signal from GEX analysis."""
    direction: Direction
    bias_score: float  # [-1, +1]: positive = bullish, negative = bearish
    destination_strike: Optional[float]
    destination_gex: Optional[float]
    signal_strength: float  # [0, 1]: how confident the signal is
    upper_pressure: float
    lower_pressure: float
    spot_price: float
    reason: str


class GEXSignalGenerator:
    """
    Generates directional signals from GEX profiles.

    The key innovation: we don't just look at the single largest GEX level.
    We compute a distance-weighted aggregate that gives nearby strikes
    more influence, preventing far-away outliers from dominating.

    Parameters
    ----------
    distance_decay_power : float
        Controls how quickly distant strikes lose influence.
        Higher = more local focus. Default 1.0 (linear decay).
    atr_for_normalization : float
        ATR value used to normalize distances. If None, uses
        percentage-based normalization.
    min_bias_threshold : float
        Minimum absolute bias score to generate a directional signal.
        Below this → FLAT (no trade). Prevents weak/ambiguous signals.
    min_strength_threshold : float
        Minimum signal strength to act on.
    asymmetry_ratio_threshold : float
        Minimum ratio of dominant side to weak side.
        E.g., 1.5 means upper must be 1.5x lower to generate a LONG.
    """

    def __init__(
        self,
        distance_decay_power: float = 1.0,
        atr_for_normalization: Optional[float] = None,
        min_bias_threshold: float = 0.15,
        min_strength_threshold: float = 0.20,
        asymmetry_ratio_threshold: float = 1.3,
    ):
        self.distance_decay_power = distance_decay_power
        self.atr_for_normalization = atr_for_normalization
        self.min_bias_threshold = min_bias_threshold
        self.min_strength_threshold = min_strength_threshold
        self.asymmetry_ratio_threshold = asymmetry_ratio_threshold

    def generate_signal(
        self,
        profile: GEXProfile,
        atr: Optional[float] = None,
    ) -> GEXSignal:
        """
        Generate a trading signal from a GEX profile.

        Parameters
        ----------
        profile : GEXProfile
            The current GEX profile (must be from data available NOW).
        atr : float, optional
            Current ATR for distance normalization. If None, uses
            percentage-based normalization.

        Returns
        -------
        GEXSignal
            The complete signal with direction, destination, and confidence.
        """
        if not profile.levels:
            return GEXSignal(
                direction=Direction.FLAT,
                bias_score=0.0,
                destination_strike=None,
                destination_gex=None,
                signal_strength=0.0,
                upper_pressure=0.0,
                lower_pressure=0.0,
                spot_price=profile.spot_price,
                reason="No GEX levels available",
            )

        norm_distance = atr if atr else self.atr_for_normalization
        if norm_distance is None:
            norm_distance = profile.spot_price * 0.01

        upper_pressure = self._compute_pressure(
            profile.levels_above, profile.spot_price, norm_distance
        )
        lower_pressure = self._compute_pressure(
            profile.levels_below, profile.spot_price, norm_distance
        )

        total_pressure = upper_pressure + lower_pressure
        if total_pressure == 0:
            bias_score = 0.0
        else:
            bias_score = (upper_pressure - lower_pressure) / total_pressure

        destination_strike, destination_gex = self._select_destination(
            profile, norm_distance, bias_score
        )

        strength = self._compute_strength(
            upper_pressure, lower_pressure, profile
        )

        direction, reason = self._determine_direction(
            bias_score, strength, upper_pressure, lower_pressure
        )

        return GEXSignal(
            direction=direction,
            bias_score=bias_score,
            destination_strike=destination_strike,
            destination_gex=destination_gex,
            signal_strength=strength,
            upper_pressure=upper_pressure,
            lower_pressure=lower_pressure,
            spot_price=profile.spot_price,
            reason=reason,
        )

    def _compute_pressure(
        self,
        levels: list[GEXLevel],
        spot: float,
        norm_distance: float,
    ) -> float:
        """
        Compute distance-weighted GEX pressure for one side.

        Formula:
            W_i = |GEX_i| / (1 + (distance_i / norm_distance)^p)

        Nearby levels with high GEX dominate.
        Far levels with high GEX still contribute but less.
        """
        if not levels:
            return 0.0

        total = 0.0
        for level in levels:
            distance = abs(level.strike - spot)
            decay = 1.0 + (distance / norm_distance) ** self.distance_decay_power
            weight = abs(level.net_gex) / decay
            total += weight

        return total

    def _select_destination(
        self,
        profile: GEXProfile,
        norm_distance: float,
        bias_score: float,
    ) -> tuple[Optional[float], Optional[float]]:
        """
        Select the specific strike the market is likely to travel toward.

        This is NOT simply the largest GEX level. It's the level with
        the best combination of:
            - High absolute GEX
            - Reasonable proximity to current price

        We pick from the dominant side (as indicated by bias_score).
        """
        if bias_score > 0:
            candidates = profile.levels_above
        elif bias_score < 0:
            candidates = profile.levels_below
        else:
            return None, None

        if not candidates:
            return None, None

        best_score = -np.inf
        best_level = None

        for level in candidates:
            distance = abs(level.strike - profile.spot_price)
            decay = 1.0 + (distance / norm_distance) ** self.distance_decay_power
            attraction_score = abs(level.net_gex) / decay
            if attraction_score > best_score:
                best_score = attraction_score
                best_level = level

        if best_level is None:
            return None, None

        return best_level.strike, best_level.net_gex

    def _compute_strength(
        self,
        upper_pressure: float,
        lower_pressure: float,
        profile: GEXProfile,
    ) -> float:
        """
        Compute signal strength [0, 1].

        Strength is based on:
            1. How asymmetric the pressure is (higher = stronger)
            2. Whether there are enough meaningful levels
            3. Whether the total GEX is significant
        """
        total = upper_pressure + lower_pressure
        if total == 0:
            return 0.0

        asymmetry = abs(upper_pressure - lower_pressure) / total

        dominant = max(upper_pressure, lower_pressure)
        weak = min(upper_pressure, lower_pressure)
        if weak > 0:
            ratio_factor = min(dominant / weak, 5.0) / 5.0
        else:
            ratio_factor = 1.0

        n_levels = len(profile.levels)
        coverage_factor = min(n_levels / 10.0, 1.0)

        strength = asymmetry * 0.5 + ratio_factor * 0.3 + coverage_factor * 0.2
        return min(max(strength, 0.0), 1.0)

    def _determine_direction(
        self,
        bias_score: float,
        strength: float,
        upper_pressure: float,
        lower_pressure: float,
    ) -> tuple[Direction, str]:
        """
        Determine the final direction based on thresholds.

        Returns FLAT if the signal is too weak or ambiguous.
        """
        if strength < self.min_strength_threshold:
            return Direction.FLAT, f"Signal strength {strength:.3f} below threshold {self.min_strength_threshold}"

        if abs(bias_score) < self.min_bias_threshold:
            return Direction.FLAT, f"Bias score {bias_score:.3f} below threshold {self.min_bias_threshold}"

        dominant = max(upper_pressure, lower_pressure)
        weak = min(upper_pressure, lower_pressure)
        if weak > 0:
            ratio = dominant / weak
            if ratio < self.asymmetry_ratio_threshold:
                return Direction.FLAT, (
                    f"Asymmetry ratio {ratio:.2f} below threshold "
                    f"{self.asymmetry_ratio_threshold}"
                )

        if bias_score > 0:
            return Direction.LONG, (
                f"GEX bias +{bias_score:.3f}: upper pressure {upper_pressure:.1f} "
                f"dominates lower {lower_pressure:.1f}"
            )
        else:
            return Direction.SHORT, (
                f"GEX bias {bias_score:.3f}: lower pressure {lower_pressure:.1f} "
                f"dominates upper {upper_pressure:.1f}"
            )

    def check_thesis_invalidation(
        self,
        current_signal: GEXSignal,
        original_direction: Direction,
    ) -> bool:
        """
        Check if the current signal invalidates the original trade thesis.

        This is used for the thesis-invalidation stop: if the GEX landscape
        has flipped since entry, exit regardless of P&L.

        Returns True if thesis is invalidated (should exit).
        """
        if original_direction == Direction.FLAT:
            return False

        if current_signal.direction == Direction.FLAT:
            return abs(current_signal.bias_score) > self.min_bias_threshold * 0.5

        if current_signal.direction != original_direction:
            return True

        return False
