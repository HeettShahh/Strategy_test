"""
Synthetic data generator for testing the GEX Gravity strategy
without requiring real option chain data.

Generates realistic-looking:
  - OHLCV bars with configurable trend, volatility, and mean-reversion
  - Option chain snapshots with GEX concentrations at key levels
  - Scenarios that exercise all strategy paths (trending, mean-reverting,
    GEX flip, etc.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from gex_gravity.core import OptionRecord


@dataclass
class ScenarioConfig:
    """Configuration for generating a synthetic test scenario."""

    symbol: str = "SYNTH"
    start_price: float = 100.0
    n_bars: int = 500
    bar_interval_minutes: int = 5
    volatility: float = 0.015
    trend: float = 0.0001
    mean_reversion_strength: float = 0.02
    n_strikes: int = 21
    strike_spacing: float = 2.5
    gex_concentration_strikes: Optional[List[float]] = None
    chain_update_frequency: int = 5
    seed: int = 42


def generate_ohlcv(config: ScenarioConfig) -> pd.DataFrame:
    """Generate synthetic OHLCV bars."""
    rng = np.random.RandomState(config.seed)

    prices = [config.start_price]
    mean_price = config.start_price

    for i in range(1, config.n_bars):
        noise = rng.randn() * config.volatility * prices[-1]
        drift = config.trend * prices[-1]
        reversion = config.mean_reversion_strength * (mean_price - prices[-1])
        new_price = prices[-1] + drift + noise + reversion
        prices.append(max(new_price, 1.0))
        mean_price = 0.99 * mean_price + 0.01 * new_price

    timestamps = pd.date_range(
        start="2024-01-02 09:15",
        periods=config.n_bars,
        freq=f"{config.bar_interval_minutes}min",
    )

    bars = []
    for i, (ts, close) in enumerate(zip(timestamps, prices)):
        intra_vol = config.volatility * close * 0.5
        high = close + abs(rng.randn() * intra_vol)
        low = close - abs(rng.randn() * intra_vol)
        open_price = prices[i - 1] if i > 0 else close + rng.randn() * intra_vol * 0.3
        volume = int(abs(rng.randn() * 50000 + 100000))
        bars.append(
            {
                "timestamp": ts,
                "open": round(open_price, 2),
                "high": round(high, 2),
                "low": round(low, 2),
                "close": round(close, 2),
                "volume": volume,
            }
        )

    return pd.DataFrame(bars)


def generate_option_chain(
    spot: float,
    timestamp: pd.Timestamp,
    config: ScenarioConfig,
    rng: np.random.RandomState,
) -> List[OptionRecord]:
    """
    Generate a synthetic option chain snapshot around *spot*.

    Creates realistic GEX concentrations that can be above or below
    the current price, enabling the strategy to generate signals.
    """
    center_strike = round(spot / config.strike_spacing) * config.strike_spacing
    half = config.n_strikes // 2
    strikes = [
        center_strike + (i - half) * config.strike_spacing
        for i in range(config.n_strikes)
    ]

    concentration_strikes = config.gex_concentration_strikes
    if concentration_strikes is None:
        concentration_strikes = [
            center_strike + 2 * config.strike_spacing,
            center_strike - 2 * config.strike_spacing,
        ]

    expiry = timestamp + pd.Timedelta(days=int(rng.randint(7, 45)))
    records = []

    for strike in strikes:
        moneyness = strike / spot
        if moneyness < 0.80 or moneyness > 1.20:
            continue

        base_oi = int(rng.exponential(5000))
        base_gamma = max(0.001, rng.exponential(0.02) * np.exp(-2 * abs(moneyness - 1.0)))

        oi_boost = 1.0
        for cs in concentration_strikes:
            if abs(strike - cs) < config.strike_spacing * 0.6:
                oi_boost = rng.uniform(3.0, 8.0)
                break

        for opt_type in ["call", "put"]:
            oi = int(base_oi * oi_boost * rng.uniform(0.5, 1.5))
            if opt_type == "put":
                oi = int(oi * rng.uniform(0.6, 1.4))

            gamma = base_gamma * rng.uniform(0.8, 1.2)

            records.append(
                OptionRecord(
                    strike=strike,
                    expiry_date=expiry,
                    option_type=opt_type,
                    gamma=gamma,
                    open_interest=max(oi, 10),
                    contract_multiplier=100.0,
                )
            )

    return records


class SyntheticOptionProvider:
    """
    OptionDataProvider backed by synthetic data.

    Generates option chains on-the-fly based on a scenario config,
    updating every *chain_update_frequency* bars.
    """

    def __init__(self, bars: pd.DataFrame, config: ScenarioConfig):
        self.bars = bars
        self.config = config
        self._rng = np.random.RandomState(config.seed + 1)
        self._cache: dict[pd.Timestamp, List[OptionRecord]] = {}
        self._last_chain_ts: Optional[pd.Timestamp] = None
        self._bar_counter = 0

        self._pregenerate_chains()

    def _pregenerate_chains(self) -> None:
        """Pre-generate chains so they're deterministic."""
        for i, row in self.bars.iterrows():
            if i % self.config.chain_update_frequency == 0:
                ts = row["timestamp"]
                spot = row["close"]
                chain = generate_option_chain(spot, ts, self.config, self._rng)
                self._cache[ts] = chain

    def get_chain(
        self, symbol: str, timestamp: pd.Timestamp
    ) -> Optional[List[OptionRecord]]:
        available = [t for t in sorted(self._cache.keys()) if t <= timestamp]
        if not available:
            return None
        return self._cache[available[-1]]


def generate_trending_scenario() -> Tuple[pd.DataFrame, SyntheticOptionProvider, ScenarioConfig]:
    """Scenario with a clear upward trend — tests trend-following behavior."""
    config = ScenarioConfig(
        symbol="TREND_UP",
        start_price=100.0,
        n_bars=500,
        volatility=0.012,
        trend=0.0003,
        mean_reversion_strength=0.005,
        gex_concentration_strikes=[105.0, 107.5, 110.0],
        seed=42,
    )
    bars = generate_ohlcv(config)
    provider = SyntheticOptionProvider(bars, config)
    return bars, provider, config


def generate_mean_reverting_scenario() -> Tuple[pd.DataFrame, SyntheticOptionProvider, ScenarioConfig]:
    """Scenario with strong mean reversion — tests range-bound behavior."""
    config = ScenarioConfig(
        symbol="MEAN_REV",
        start_price=100.0,
        n_bars=500,
        volatility=0.018,
        trend=0.0,
        mean_reversion_strength=0.05,
        gex_concentration_strikes=[102.5, 97.5],
        seed=123,
    )
    bars = generate_ohlcv(config)
    provider = SyntheticOptionProvider(bars, config)
    return bars, provider, config


def generate_volatile_scenario() -> Tuple[pd.DataFrame, SyntheticOptionProvider, ScenarioConfig]:
    """High volatility scenario — tests stop loss behavior."""
    config = ScenarioConfig(
        symbol="VOLATILE",
        start_price=100.0,
        n_bars=500,
        volatility=0.03,
        trend=0.0,
        mean_reversion_strength=0.01,
        gex_concentration_strikes=[105.0, 95.0, 110.0, 90.0],
        seed=456,
    )
    bars = generate_ohlcv(config)
    provider = SyntheticOptionProvider(bars, config)
    return bars, provider, config
