"""
GEX Gravity Signal Generator.

Implements the core hypothesis:
  "Price tends to migrate toward the side of the current price where
   the weighted GEX concentration is strongest.  When price reaches that
   region and the GEX imbalance flips, exit and potentially reverse."

The signal has two components:
  1. Direction — which side has more weighted GEX concentration
  2. Destination — which specific strike is the most attractive target
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np

from gex_gravity.core import GEXProfile


class Direction(Enum):
    LONG = 1
    SHORT = -1
    FLAT = 0


@dataclass(frozen=True)
class SignalResult:
    """Output of the GEX gravity signal computation."""

    direction: Direction
    gex_bias: float                # normalized [-1, +1], >0 = bullish
    upper_score: float             # weighted GEX attraction above
    lower_score: float             # weighted GEX attraction below
    target_strike: Optional[float] # destination strike
    target_gex: Optional[float]    # dollar-GEX at the destination
    confidence: float              # 0..1 based on score separation
    gamma_flip: Optional[float]    # gamma-flip level if it exists


class GEXGravitySignal:
    """
    Computes directional signal from a GEX profile using distance-weighted
    attraction scoring.

    Parameters
    ----------
    atr : float
        Average True Range of the underlying, used to normalize distances.
    distance_decay_power : float
        Exponent *p* in the decay function 1 / (1 + (d / ATR)^p).
        Higher = sharper decay = nearby levels matter more.
    min_bias_threshold : float
        Minimum |GEX bias| to generate a directional signal.
        Below this the signal is FLAT (avoids indecision trades).
    max_distance_pct : float
        Ignore GEX levels more than this percentage away from spot.
    """

    def __init__(
        self,
        atr: float,
        distance_decay_power: float = 1.5,
        min_bias_threshold: float = 0.10,
        max_distance_pct: float = 0.10,
    ):
        if atr <= 0:
            raise ValueError("ATR must be positive")
        self.atr = atr
        self.distance_decay_power = distance_decay_power
        self.min_bias_threshold = min_bias_threshold
        self.max_distance_pct = max_distance_pct

    def compute(self, profile: GEXProfile) -> SignalResult:
        """
        Compute the GEX gravity signal from a profile.

        The weighted score for each strike K is:
            w_K = |net_GEX_K| / (1 + (|K - spot| / ATR) ^ p)

        Upper score U = sum of w_K for K > spot
        Lower score L = sum of w_K for K < spot

        GEX bias = (U - L) / (U + L)   ∈ [-1, +1]

        Target = the strike with the highest w_K on the dominant side.
        """
        spot = profile.spot
        strikes = profile.strikes
        net_gex = profile.net_gex
        abs_gex = np.abs(net_gex)

        if len(strikes) == 0:
            return SignalResult(
                direction=Direction.FLAT,
                gex_bias=0.0,
                upper_score=0.0,
                lower_score=0.0,
                target_strike=None,
                target_gex=None,
                confidence=0.0,
                gamma_flip=profile.gamma_flip_level,
            )

        distances = np.abs(strikes - spot)
        max_dist = spot * self.max_distance_pct
        in_range = distances <= max_dist

        decay = 1.0 / (1.0 + (distances / self.atr) ** self.distance_decay_power)
        weights = abs_gex * decay * in_range

        upper_mask = (strikes > spot) & in_range
        lower_mask = (strikes < spot) & in_range

        upper_score = float(np.sum(weights[upper_mask]))
        lower_score = float(np.sum(weights[lower_mask]))
        total = upper_score + lower_score

        if total == 0:
            gex_bias = 0.0
        else:
            gex_bias = (upper_score - lower_score) / total

        if upper_score > 0 and upper_mask.any():
            upper_weights = weights.copy()
            upper_weights[~upper_mask] = 0
            best_upper_idx = int(np.argmax(upper_weights))
            upper_target = float(strikes[best_upper_idx])
            upper_target_gex = float(net_gex[best_upper_idx])
        else:
            upper_target = None
            upper_target_gex = None

        if lower_score > 0 and lower_mask.any():
            lower_weights = weights.copy()
            lower_weights[~lower_mask] = 0
            best_lower_idx = int(np.argmax(lower_weights))
            lower_target = float(strikes[best_lower_idx])
            lower_target_gex = float(net_gex[best_lower_idx])
        else:
            lower_target = None
            lower_target_gex = None

        if abs(gex_bias) < self.min_bias_threshold:
            direction = Direction.FLAT
            target_strike = None
            target_gex = None
            confidence = 0.0
        elif gex_bias > 0:
            direction = Direction.LONG
            target_strike = upper_target
            target_gex = upper_target_gex
            confidence = min(abs(gex_bias) / 0.5, 1.0)
        else:
            direction = Direction.SHORT
            target_strike = lower_target
            target_gex = lower_target_gex
            confidence = min(abs(gex_bias) / 0.5, 1.0)

        return SignalResult(
            direction=direction,
            gex_bias=gex_bias,
            upper_score=upper_score,
            lower_score=lower_score,
            target_strike=target_strike,
            target_gex=target_gex,
            confidence=confidence,
            gamma_flip=profile.gamma_flip_level,
        )

    def should_reverse(
        self,
        current_direction: Direction,
        new_signal: SignalResult,
        *,
        reversal_threshold: float = 0.15,
    ) -> bool:
        """
        Determine whether the strategy should reverse direction.

        A reversal requires the GEX bias to flip AND exceed the threshold
        on the opposite side. This prevents churn from minor fluctuations.
        """
        if current_direction == Direction.FLAT:
            return False

        if current_direction == Direction.LONG:
            return new_signal.gex_bias < -reversal_threshold

        if current_direction == Direction.SHORT:
            return new_signal.gex_bias > reversal_threshold

        return False
