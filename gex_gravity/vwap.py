"""
VWAP (Volume Weighted Average Price) calculation and confirmation filter.

Used as a trade-quality filter rather than a standalone signal:
  - LONG  preferred when price > VWAP and trending above it
  - SHORT preferred when price < VWAP and trending below it
  - Conflicting signals reduce position size or reject the trade
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd


class VWAPConfirmation(Enum):
    CONFIRMED = "confirmed"
    CONFLICTING = "conflicting"
    NEUTRAL = "neutral"


@dataclass
class VWAPState:
    """Point-in-time VWAP state for filtering."""

    vwap: float
    price: float
    upper_band: float
    lower_band: float
    price_vs_vwap_pct: float
    confirmation: VWAPConfirmation


class VWAP:
    """
    Anchored VWAP calculator with standard-deviation bands.

    Resets at the start of each trading session (session_start_hour).
    Bands use a rolling standard deviation of (price - vwap) to create
    dynamic support/resistance levels.
    """

    def __init__(
        self,
        band_multiplier: float = 1.5,
        session_start_hour: int = 9,
        session_start_minute: int = 15,
        min_bars_for_band: int = 5,
    ):
        self.band_multiplier = band_multiplier
        self.session_start_hour = session_start_hour
        self.session_start_minute = session_start_minute
        self.min_bars_for_band = min_bars_for_band

    def compute(self, bars: pd.DataFrame) -> pd.DataFrame:
        """
        Compute VWAP from OHLCV bars.

        Parameters
        ----------
        bars : DataFrame
            Must have columns: timestamp (or DatetimeIndex), open, high, low, close, volume.

        Returns
        -------
        DataFrame with added columns: vwap, vwap_upper, vwap_lower, typical_price.
        """
        df = bars.copy()
        if "timestamp" in df.columns:
            df = df.set_index("timestamp")

        df["typical_price"] = (df["high"] + df["low"] + df["close"]) / 3.0
        df["tp_vol"] = df["typical_price"] * df["volume"]

        session_start = (
            df.index.hour * 60 + df.index.minute
            == self.session_start_hour * 60 + self.session_start_minute
        ) | (df.index.date != np.roll(df.index.date, 1))

        df["session_id"] = session_start.cumsum()

        df["cum_tp_vol"] = df.groupby("session_id")["tp_vol"].cumsum()
        df["cum_vol"] = df.groupby("session_id")["volume"].cumsum()
        df["vwap"] = df["cum_tp_vol"] / df["cum_vol"].replace(0, np.nan)

        df["deviation"] = df["typical_price"] - df["vwap"]
        df["deviation_sq"] = df["deviation"] ** 2

        df["cum_dev_sq"] = df.groupby("session_id")["deviation_sq"].cumsum()
        df["bar_count"] = df.groupby("session_id").cumcount() + 1
        df["vwap_std"] = np.sqrt(df["cum_dev_sq"] / df["bar_count"])

        mask = df["bar_count"] >= self.min_bars_for_band
        df["vwap_upper"] = np.where(
            mask, df["vwap"] + self.band_multiplier * df["vwap_std"], np.nan
        )
        df["vwap_lower"] = np.where(
            mask, df["vwap"] - self.band_multiplier * df["vwap_std"], np.nan
        )

        df.drop(
            columns=[
                "tp_vol", "cum_tp_vol", "cum_vol", "deviation",
                "deviation_sq", "cum_dev_sq", "bar_count", "session_id",
            ],
            inplace=True,
        )
        return df

    def get_state(
        self, price: float, vwap: float, upper: float, lower: float
    ) -> VWAPState:
        """Evaluate a single point-in-time VWAP state."""
        pct = (price - vwap) / vwap if vwap != 0 else 0.0
        return VWAPState(
            vwap=vwap,
            price=price,
            upper_band=upper,
            lower_band=lower,
            price_vs_vwap_pct=pct,
            confirmation=VWAPConfirmation.NEUTRAL,
        )

    def confirm_direction(
        self,
        direction: int,
        price: float,
        vwap: float,
        upper: float,
        lower: float,
        *,
        reclaim_tolerance: float = 0.001,
    ) -> VWAPConfirmation:
        """
        Check whether VWAP confirms or conflicts with a proposed direction.

        Parameters
        ----------
        direction : int
            +1 for long, -1 for short.
        price : float
            Current underlying price.
        vwap : float
            Current VWAP value.
        upper / lower : float
            VWAP bands.
        reclaim_tolerance : float
            Minimum pct above/below VWAP to count as confirmed (avoids churn).
        """
        if np.isnan(vwap) or np.isnan(upper) or np.isnan(lower):
            return VWAPConfirmation.NEUTRAL

        pct_from_vwap = (price - vwap) / vwap if vwap != 0 else 0.0

        if direction == 1:
            if pct_from_vwap > reclaim_tolerance:
                return VWAPConfirmation.CONFIRMED
            elif pct_from_vwap < -reclaim_tolerance:
                return VWAPConfirmation.CONFLICTING
            return VWAPConfirmation.NEUTRAL

        if direction == -1:
            if pct_from_vwap < -reclaim_tolerance:
                return VWAPConfirmation.CONFIRMED
            elif pct_from_vwap > reclaim_tolerance:
                return VWAPConfirmation.CONFLICTING
            return VWAPConfirmation.NEUTRAL

        return VWAPConfirmation.NEUTRAL
