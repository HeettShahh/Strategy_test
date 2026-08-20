"""
Core GEX computation engine.

Computes per-strike Gamma Exposure (GEX) from an option chain snapshot
and builds a GEX profile used by the signal generator.

Convention (standard dealer-position assumption):
  - Calls → dealers are short → positive gamma exposure
  - Puts  → dealers are short → negative gamma exposure

  Dollar GEX per strike = gamma × OI × contract_multiplier × spot² × 0.01
  Net GEX at strike K   = sum(call GEX at K) - |sum(put GEX at K)|
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class OptionRecord:
    """Single option contract snapshot at a point in time."""

    strike: float
    expiry_date: pd.Timestamp
    option_type: str          # "call" or "put"
    gamma: float
    open_interest: float
    contract_multiplier: float = 100.0
    iv: Optional[float] = None
    delta: Optional[float] = None


@dataclass
class GEXProfile:
    """
    GEX distribution across strikes for a single underlying at a point in time.

    Attributes:
        spot: current underlying price
        timestamp: when this profile was observed
        strikes: sorted array of strike prices
        net_gex: net dollar-GEX at each strike (positive = call-dominated)
        abs_gex: absolute dollar-GEX at each strike
        call_gex: call-side dollar-GEX at each strike
        put_gex: put-side dollar-GEX at each strike
    """

    spot: float
    timestamp: pd.Timestamp
    strikes: np.ndarray
    net_gex: np.ndarray
    abs_gex: np.ndarray
    call_gex: np.ndarray
    put_gex: np.ndarray

    @property
    def gamma_flip_level(self) -> Optional[float]:
        """
        Price level where net GEX crosses from positive to negative.
        Returns the linearly-interpolated crossing point nearest to spot,
        or None if no crossing exists.
        """
        if len(self.strikes) < 2:
            return None

        crossings = []
        for i in range(len(self.net_gex) - 1):
            if self.net_gex[i] * self.net_gex[i + 1] < 0:
                frac = abs(self.net_gex[i]) / (
                    abs(self.net_gex[i]) + abs(self.net_gex[i + 1])
                )
                cross = self.strikes[i] + frac * (
                    self.strikes[i + 1] - self.strikes[i]
                )
                crossings.append(cross)

        if not crossings:
            return None
        return float(min(crossings, key=lambda c: abs(c - self.spot)))

    def upper_levels(self, max_distance_pct: float = 0.10) -> pd.DataFrame:
        """GEX levels strictly above spot within *max_distance_pct* of spot."""
        mask = (self.strikes > self.spot) & (
            self.strikes <= self.spot * (1 + max_distance_pct)
        )
        return self._to_frame(mask)

    def lower_levels(self, max_distance_pct: float = 0.10) -> pd.DataFrame:
        """GEX levels strictly below spot within *max_distance_pct* of spot."""
        mask = (self.strikes < self.spot) & (
            self.strikes >= self.spot * (1 - max_distance_pct)
        )
        return self._to_frame(mask)

    def _to_frame(self, mask: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "strike": self.strikes[mask],
                "net_gex": self.net_gex[mask],
                "abs_gex": self.abs_gex[mask],
                "call_gex": self.call_gex[mask],
                "put_gex": self.put_gex[mask],
            }
        )


def compute_gex_per_strike(
    chain: List[OptionRecord],
    spot: float,
    timestamp: pd.Timestamp,
    *,
    min_dte: int = 0,
    max_dte: int = 60,
    min_oi: int = 10,
    moneyness_range: tuple[float, float] = (0.80, 1.20),
) -> GEXProfile:
    """
    Build a GEX profile from a list of option records.

    Parameters
    ----------
    chain : list[OptionRecord]
        Option chain snapshot available at *timestamp*.
    spot : float
        Current underlying price.
    timestamp : pd.Timestamp
        When this snapshot was observed (anti-leak boundary).
    min_dte / max_dte : int
        Only include contracts with DTE in [min_dte, max_dte].
    min_oi : int
        Filter out contracts with OI below this threshold.
    moneyness_range : tuple
        (lower, upper) bounds on strike/spot to exclude far-OTM noise.
    """
    ref_date = timestamp.normalize()
    filtered: list[OptionRecord] = []
    for opt in chain:
        dte = (opt.expiry_date.normalize() - ref_date).days
        if dte < min_dte or dte > max_dte:
            continue
        if opt.open_interest < min_oi:
            continue
        moneyness = opt.strike / spot
        if moneyness < moneyness_range[0] or moneyness > moneyness_range[1]:
            continue
        filtered.append(opt)

    if not filtered:
        empty = np.array([])
        return GEXProfile(spot, timestamp, empty, empty, empty, empty, empty)

    strike_map: dict[float, dict] = {}
    for opt in filtered:
        k = opt.strike
        if k not in strike_map:
            strike_map[k] = {"call_gex": 0.0, "put_gex": 0.0}

        dollar_gex = (
            opt.gamma * opt.open_interest * opt.contract_multiplier * spot * spot * 0.01
        )

        if opt.option_type == "call":
            strike_map[k]["call_gex"] += dollar_gex
        else:
            strike_map[k]["put_gex"] += dollar_gex

    strikes_sorted = np.array(sorted(strike_map.keys()))
    call_gex = np.array([strike_map[k]["call_gex"] for k in strikes_sorted])
    put_gex = np.array([strike_map[k]["put_gex"] for k in strikes_sorted])
    net_gex = call_gex - put_gex
    abs_gex = call_gex + put_gex

    return GEXProfile(
        spot=spot,
        timestamp=timestamp,
        strikes=strikes_sorted,
        net_gex=net_gex,
        abs_gex=abs_gex,
        call_gex=call_gex,
        put_gex=put_gex,
    )
