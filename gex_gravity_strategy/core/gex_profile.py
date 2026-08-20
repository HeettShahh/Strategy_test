"""
GEX Profile Calculator

Computes the Gamma Exposure profile across all strikes for a given
option chain snapshot. This is the foundation of the strategy.

Anti-Leak Design:
    - Only uses data available at the decision timestamp
    - Rejects expired contracts
    - Does NOT use future OI or IV data
    - Clearly separates "when data was generated" from "when data is used"
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class GEXLevel:
    """A single GEX level at a specific strike."""
    strike: float
    net_gex: float
    call_gex: float
    put_gex: float
    distance_from_spot: float
    distance_pct: float


@dataclass
class GEXProfile:
    """Complete GEX profile at a point in time."""
    timestamp: pd.Timestamp
    spot_price: float
    levels: list[GEXLevel] = field(default_factory=list)
    total_gex: float = 0.0
    gamma_flip_level: Optional[float] = None

    @property
    def levels_above(self) -> list[GEXLevel]:
        return [l for l in self.levels if l.strike > self.spot_price]

    @property
    def levels_below(self) -> list[GEXLevel]:
        return [l for l in self.levels if l.strike < self.spot_price]

    @property
    def current_level(self) -> Optional[GEXLevel]:
        if not self.levels:
            return None
        return min(self.levels, key=lambda l: abs(l.strike - self.spot_price))


class GEXProfileCalculator:
    """
    Calculates the GEX profile from an option chain snapshot.

    Generic: works for any underlying (NIFTY, SPX, TSLA, etc.)
    by accepting the option chain data in a standardized format.

    Parameters
    ----------
    contract_multiplier : float
        Contract multiplier for the options (e.g., 100 for US equity options,
        50 for NIFTY options).
    min_dte : int
        Minimum days to expiration to include (filters out about-to-expire noise).
    max_dte : int
        Maximum days to expiration to include (filters out far-dated low-gamma).
    min_oi : int
        Minimum open interest threshold to include a contract.
    strike_range_pct : float
        Only include strikes within this percentage of spot price.
        E.g., 0.10 means +/- 10% from spot.
    """

    def __init__(
        self,
        contract_multiplier: float = 100.0,
        min_dte: int = 0,
        max_dte: int = 45,
        min_oi: int = 10,
        strike_range_pct: float = 0.10,
    ):
        self.contract_multiplier = contract_multiplier
        self.min_dte = min_dte
        self.max_dte = max_dte
        self.min_oi = min_oi
        self.strike_range_pct = strike_range_pct

    def calculate_dollar_gex(
        self,
        gamma: float,
        oi: int,
        spot: float,
        is_call: bool,
    ) -> float:
        """
        Calculate dollar GEX for a single contract.

        Convention (standard dealer-position assumption):
            - Calls: dealers are short calls → positive gamma exposure
            - Puts: dealers are short puts → negative gamma exposure

        Formula:
            GEX = gamma * OI * multiplier * spot^2 * 0.01

        The sign convention assumes dealers are net short options
        (which is the standard market-maker assumption).
        """
        sign = 1.0 if is_call else -1.0
        dollar_gex = sign * gamma * oi * self.contract_multiplier * (spot ** 2) * 0.01
        return dollar_gex

    def compute_profile(
        self,
        chain: pd.DataFrame,
        spot: float,
        timestamp: pd.Timestamp,
        current_date: Optional[pd.Timestamp] = None,
    ) -> GEXProfile:
        """
        Compute the full GEX profile from an option chain snapshot.

        Parameters
        ----------
        chain : pd.DataFrame
            Option chain with columns:
                - strike: float
                - expiration: datetime/Timestamp
                - option_type: str ('call' or 'put')
                - gamma: float
                - open_interest: int
                - (optional) iv: float - implied volatility
            This must be the chain snapshot available AT the decision timestamp.
        spot : float
            Current underlying price.
        timestamp : pd.Timestamp
            The timestamp of this computation (for audit trail).
        current_date : pd.Timestamp, optional
            The current date for DTE calculation. Defaults to timestamp date.

        Returns
        -------
        GEXProfile
            The computed GEX profile.
        """
        if current_date is None:
            current_date = timestamp

        filtered = self._filter_chain(chain, spot, current_date)

        if filtered.empty:
            return GEXProfile(timestamp=timestamp, spot_price=spot)

        strike_gex = {}

        for _, row in filtered.iterrows():
            strike = row["strike"]
            is_call = row["option_type"].lower() == "call"
            gamma = row["gamma"]
            oi = row["open_interest"]

            dollar_gex = self.calculate_dollar_gex(gamma, oi, spot, is_call)

            if strike not in strike_gex:
                strike_gex[strike] = {"call_gex": 0.0, "put_gex": 0.0}

            if is_call:
                strike_gex[strike]["call_gex"] += dollar_gex
            else:
                strike_gex[strike]["put_gex"] += dollar_gex

        levels = []
        for strike, gex_data in sorted(strike_gex.items()):
            net_gex = gex_data["call_gex"] + gex_data["put_gex"]
            distance = strike - spot
            distance_pct = distance / spot if spot != 0 else 0.0

            levels.append(GEXLevel(
                strike=strike,
                net_gex=net_gex,
                call_gex=gex_data["call_gex"],
                put_gex=gex_data["put_gex"],
                distance_from_spot=distance,
                distance_pct=distance_pct,
            ))

        total_gex = sum(l.net_gex for l in levels)
        gamma_flip = self._find_gamma_flip(levels, spot)

        return GEXProfile(
            timestamp=timestamp,
            spot_price=spot,
            levels=levels,
            total_gex=total_gex,
            gamma_flip_level=gamma_flip,
        )

    def _filter_chain(
        self,
        chain: pd.DataFrame,
        spot: float,
        current_date: pd.Timestamp,
    ) -> pd.DataFrame:
        """Filter chain by DTE, OI, and strike range."""
        df = chain.copy()

        if "expiration" in df.columns:
            df["expiration"] = pd.to_datetime(df["expiration"])
            current_dt = pd.to_datetime(current_date)
            df["dte"] = (df["expiration"] - current_dt).dt.days
            df = df[df["dte"] >= self.min_dte]
            df = df[df["dte"] <= self.max_dte]

        if "open_interest" in df.columns:
            df = df[df["open_interest"] >= self.min_oi]

        lower_bound = spot * (1 - self.strike_range_pct)
        upper_bound = spot * (1 + self.strike_range_pct)
        df = df[(df["strike"] >= lower_bound) & (df["strike"] <= upper_bound)]

        if "gamma" in df.columns:
            df = df[df["gamma"] > 0]

        return df

    def _find_gamma_flip(
        self,
        levels: list[GEXLevel],
        spot: float,
    ) -> Optional[float]:
        """
        Find the gamma flip level (where cumulative GEX crosses zero).
        This is the price level where dealer hedging behavior changes
        from dampening to amplifying.
        """
        if len(levels) < 2:
            return None

        for i in range(len(levels) - 1):
            if levels[i].net_gex * levels[i + 1].net_gex < 0:
                l1, l2 = levels[i], levels[i + 1]
                if l1.net_gex != l2.net_gex:
                    flip = l1.strike + (
                        (0 - l1.net_gex)
                        / (l2.net_gex - l1.net_gex)
                        * (l2.strike - l1.strike)
                    )
                    return flip

        return None
