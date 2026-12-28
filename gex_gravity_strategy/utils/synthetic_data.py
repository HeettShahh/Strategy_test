"""
Synthetic data generators for testing the strategy without real market data.

These generators create realistic-looking option chains and price bars
that can be used to verify the strategy logic works correctly before
connecting to real historical data.
"""

import numpy as np
import pandas as pd
from typing import Optional
from scipy.stats import norm


def generate_synthetic_bars(
    n_bars: int = 500,
    start_price: float = 345.0,
    volatility: float = 0.02,
    trend: float = 0.0001,
    timeframe: str = "5min",
    start_time: str = "2024-01-15 09:30:00",
) -> pd.DataFrame:
    """
    Generate synthetic OHLCV price bars.

    Creates price data with realistic microstructure including
    trends, mean-reversion, and volume patterns.
    """
    np.random.seed(42)

    timestamps = pd.date_range(
        start=start_time, periods=n_bars, freq=timeframe
    )

    returns = np.random.normal(trend, volatility, n_bars)

    regime_changes = np.random.choice([-1, 1], size=n_bars, p=[0.5, 0.5])
    regime = np.cumsum(regime_changes) * 0.0001
    returns += regime * 0.1

    closes = np.zeros(n_bars)
    closes[0] = start_price
    for i in range(1, n_bars):
        closes[i] = closes[i - 1] * (1 + returns[i])

    spread = volatility * 0.5
    highs = closes * (1 + np.abs(np.random.normal(0, spread, n_bars)))
    lows = closes * (1 - np.abs(np.random.normal(0, spread, n_bars)))
    opens = np.roll(closes, 1)
    opens[0] = start_price

    highs = np.maximum(highs, np.maximum(opens, closes))
    lows = np.minimum(lows, np.minimum(opens, closes))

    base_volume = 100000
    volume = np.random.lognormal(
        np.log(base_volume), 0.5, n_bars
    ).astype(int)
    volume[:10] *= 2  # Opening volume surge
    volume[-10:] = (volume[-10:] * 1.5).astype(int)  # Closing volume

    df = pd.DataFrame({
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volume,
    }, index=timestamps)

    return df


def generate_synthetic_chain(
    spot: float,
    timestamp: pd.Timestamp,
    n_strikes: int = 21,
    strike_spacing: float = 5.0,
    base_oi: int = 5000,
    iv_base: float = 0.25,
    days_to_exp: int = 7,
    gex_skew: float = 0.0,
) -> pd.DataFrame:
    """
    Generate a synthetic option chain for testing.

    Creates calls and puts with realistic gamma, OI, and IV distributions.

    Parameters
    ----------
    spot : float
        Current underlying price.
    timestamp : pd.Timestamp
        Timestamp for this chain snapshot.
    n_strikes : int
        Number of strikes on each side of ATM.
    strike_spacing : float
        Distance between strikes.
    base_oi : int
        Base open interest level.
    iv_base : float
        Base implied volatility.
    days_to_exp : int
        Days to expiration.
    gex_skew : float
        Positive = more call OI above spot (bullish GEX).
        Negative = more put OI below spot (bearish GEX).
    """
    atm_strike = round(spot / strike_spacing) * strike_spacing

    strikes = np.arange(
        atm_strike - n_strikes * strike_spacing,
        atm_strike + (n_strikes + 1) * strike_spacing,
        strike_spacing,
    )

    expiration = timestamp + pd.Timedelta(days=days_to_exp)
    T = days_to_exp / 365.0

    records = []

    for strike in strikes:
        moneyness = (strike - spot) / spot

        iv_call = iv_base * (1 + 0.5 * moneyness ** 2 + 0.1 * moneyness)
        iv_put = iv_base * (1 + 0.5 * moneyness ** 2 - 0.1 * moneyness)

        d1_call = (np.log(spot / strike) + (0.05 + iv_call ** 2 / 2) * T) / (iv_call * np.sqrt(T))
        gamma_call = norm.pdf(d1_call) / (spot * iv_call * np.sqrt(T))

        d1_put = (np.log(spot / strike) + (0.05 + iv_put ** 2 / 2) * T) / (iv_put * np.sqrt(T))
        gamma_put = norm.pdf(d1_put) / (spot * iv_put * np.sqrt(T))

        distance_factor = np.exp(-2 * abs(moneyness))

        # Positive gex_skew → more call OI above AND less put OI above
        # This creates stronger positive net GEX above spot
        if moneyness > 0:
            call_skew = 1.0 + gex_skew * moneyness * 10
            put_skew = 1.0 - gex_skew * 0.5
        else:
            call_skew = 1.0 - gex_skew * 0.3
            put_skew = 1.0 + gex_skew * abs(moneyness) * 10

        call_oi = int(base_oi * distance_factor * call_skew * (1 + 0.3 * np.random.randn()))
        put_oi = int(base_oi * distance_factor * put_skew * (1 + 0.3 * np.random.randn()))
        call_oi = max(call_oi, 10)
        put_oi = max(put_oi, 10)

        records.append({
            "strike": strike,
            "expiration": expiration,
            "option_type": "call",
            "gamma": gamma_call,
            "open_interest": call_oi,
            "iv": iv_call,
        })
        records.append({
            "strike": strike,
            "expiration": expiration,
            "option_type": "put",
            "gamma": gamma_put,
            "open_interest": put_oi,
            "iv": iv_put,
        })

    return pd.DataFrame(records)


def generate_gex_scenario(
    spot: float,
    scenario: str = "bullish_above",
    timestamp: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """
    Generate specific GEX scenarios for testing signal logic.

    Scenarios:
        - "bullish_above": Strong GEX concentration above spot
        - "bearish_below": Strong GEX concentration below spot
        - "balanced": Roughly equal above and below
        - "flip_zone": Near gamma flip with mixed signals
    """
    if timestamp is None:
        timestamp = pd.Timestamp("2024-01-15 10:00:00")

    if scenario == "bullish_above":
        return generate_synthetic_chain(
            spot, timestamp, gex_skew=0.6, base_oi=8000
        )
    elif scenario == "bearish_below":
        return generate_synthetic_chain(
            spot, timestamp, gex_skew=-0.6, base_oi=8000
        )
    elif scenario == "balanced":
        return generate_synthetic_chain(
            spot, timestamp, gex_skew=0.0, base_oi=5000
        )
    elif scenario == "flip_zone":
        return generate_synthetic_chain(
            spot, timestamp, gex_skew=0.1, base_oi=3000
        )
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
