"""
Data collection pipeline for the GEX Gravity strategy.

Combines multiple free/cheap data sources to build the required
historical option chain dataset:

  1. OHLCV bars    → yfinance (free, unlimited)
  2. Option chains → yfinance (free) or Tradier sandbox (free)
  3. Greeks        → computed locally via Black-Scholes (vollib)
  4. Historical OI → daily snapshots saved to local storage

The key insight: no single free source provides everything.
yfinance gives OI + IV but no Greeks. We compute gamma ourselves
from IV + spot + strike + DTE using Black-Scholes.

This module provides:
  - YFinanceCollector: live/daily snapshot collector
  - TradierCollector: alternative with better rate limits
  - GreeksCalculator: compute gamma/delta from IV + price data
  - DailySnapshotManager: accumulate daily snapshots into a
    historical dataset over time
"""

from __future__ import annotations

import os
import time
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Dict, Any

import math

import numpy as np
import pandas as pd

from gex_gravity.core import OptionRecord

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Greeks calculator (compute gamma from IV — the missing piece)
# ---------------------------------------------------------------------------

class GreeksCalculator:
    """
    Compute option Greeks from market data using Black-Scholes.

    This fills the gap that free data sources leave: yfinance provides
    implied volatility but not gamma. We compute gamma (and delta)
    ourselves, which is all the GEX engine needs.

    Uses the vollib library if available, otherwise falls back to
    a pure-numpy Black-Scholes implementation.
    """

    def __init__(self, risk_free_rate: float = 0.05):
        self.risk_free_rate = risk_free_rate
        self._use_vollib = False
        try:
            from vollib.black_scholes.greeks.analytical import delta as bs_delta
            from vollib.black_scholes.greeks.analytical import gamma as bs_gamma
            self._bs_delta = bs_delta
            self._bs_gamma = bs_gamma
            self._use_vollib = True
            logger.info("Using vollib for Greeks calculation")
        except ImportError:
            logger.info("vollib not installed; using built-in Black-Scholes")

    def compute_gamma(
        self,
        spot: float,
        strike: float,
        dte_years: float,
        iv: float,
        option_type: str = "call",
    ) -> float:
        """Compute Black-Scholes gamma for a single contract."""
        if dte_years <= 0 or iv <= 0 or spot <= 0 or strike <= 0:
            return 0.0

        if self._use_vollib:
            flag = "c" if option_type == "call" else "p"
            try:
                return float(self._bs_gamma(flag, spot, strike, dte_years, self.risk_free_rate, iv))
            except Exception:
                return self._numpy_gamma(spot, strike, dte_years, iv)

        return self._numpy_gamma(spot, strike, dte_years, iv)

    def compute_delta(
        self,
        spot: float,
        strike: float,
        dte_years: float,
        iv: float,
        option_type: str = "call",
    ) -> float:
        """Compute Black-Scholes delta for a single contract."""
        if dte_years <= 0 or iv <= 0 or spot <= 0 or strike <= 0:
            return 0.0

        if self._use_vollib:
            flag = "c" if option_type == "call" else "p"
            try:
                return float(self._bs_delta(flag, spot, strike, dte_years, self.risk_free_rate, iv))
            except Exception:
                return self._numpy_delta(spot, strike, dte_years, iv, option_type)

        return self._numpy_delta(spot, strike, dte_years, iv, option_type)

    def _numpy_gamma(self, S: float, K: float, T: float, sigma: float) -> float:
        """Pure-numpy Black-Scholes gamma (same for calls and puts)."""
        d1 = (np.log(S / K) + (self.risk_free_rate + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        return float(self._norm_pdf(d1) / (S * sigma * np.sqrt(T)))

    def _numpy_delta(self, S: float, K: float, T: float, sigma: float, opt_type: str) -> float:
        """Pure-numpy Black-Scholes delta."""
        d1 = (np.log(S / K) + (self.risk_free_rate + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        if opt_type == "call":
            return float(self._norm_cdf(d1))
        return float(self._norm_cdf(d1) - 1.0)

    @staticmethod
    def _norm_pdf(x: float) -> float:
        return float(np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi))

    @staticmethod
    def _norm_cdf(x: float) -> float:
        return float(0.5 * (1.0 + math.erf(x / math.sqrt(2.0))))


# ---------------------------------------------------------------------------
# yfinance collector
# ---------------------------------------------------------------------------

class YFinanceCollector:
    """
    Collect option chain snapshots from Yahoo Finance via yfinance.

    What yfinance provides (free):
      - All expiration dates for a symbol
      - Per-contract: strike, bid, ask, last, volume, open_interest,
        impliedVolatility, inTheMoney
      - Does NOT provide Greeks (delta, gamma, etc.)

    What we do:
      - Pull the full chain (all expirations)
      - Compute gamma ourselves from impliedVolatility using Black-Scholes
      - Save as timestamped snapshots

    Limitations:
      - Data is delayed ~15 minutes
      - No historical option chain data (snapshot-only)
      - Must collect daily to build history
    """

    def __init__(
        self,
        risk_free_rate: float = 0.05,
        min_oi: int = 10,
        max_expirations: Optional[int] = None,
    ):
        self.greeks = GreeksCalculator(risk_free_rate)
        self.min_oi = min_oi
        self.max_expirations = max_expirations

    def collect_chain(
        self, symbol: str, max_dte: int = 60
    ) -> tuple[List[OptionRecord], pd.DataFrame]:
        """
        Collect the full option chain for a symbol.

        Returns:
            (list of OptionRecord for the strategy, raw DataFrame for storage)
        """
        try:
            import yfinance as yf
        except ImportError:
            raise ImportError(
                "yfinance is required: pip install yfinance"
            )

        ticker = yf.Ticker(symbol)
        spot_data = ticker.history(period="1d")
        if spot_data.empty:
            raise ValueError(f"Could not get price data for {symbol}")
        spot = float(spot_data["Close"].iloc[-1])

        expirations = ticker.options
        if not expirations:
            raise ValueError(f"No options available for {symbol}")

        now = pd.Timestamp.now()
        cutoff = now + pd.Timedelta(days=max_dte)

        valid_exps = []
        for exp_str in expirations:
            exp_date = pd.Timestamp(exp_str)
            if exp_date <= cutoff:
                valid_exps.append(exp_str)

        if self.max_expirations:
            valid_exps = valid_exps[: self.max_expirations]

        all_rows = []
        records = []

        for exp_str in valid_exps:
            try:
                chain = ticker.option_chain(exp_str)
            except Exception as e:
                logger.warning(f"Failed to get chain for {symbol} {exp_str}: {e}")
                continue

            exp_date = pd.Timestamp(exp_str)
            dte_days = max((exp_date - now).days, 1)
            dte_years = dte_days / 365.0

            for opt_type, df in [("call", chain.calls), ("put", chain.puts)]:
                for _, row in df.iterrows():
                    oi = int(row.get("openInterest", 0) or 0)
                    if oi < self.min_oi:
                        continue

                    strike = float(row["strike"])
                    iv = float(row.get("impliedVolatility", 0) or 0)

                    if iv <= 0:
                        gamma = 0.001
                        delta = 0.5 if opt_type == "call" else -0.5
                    else:
                        gamma = self.greeks.compute_gamma(spot, strike, dte_years, iv, opt_type)
                        delta = self.greeks.compute_delta(spot, strike, dte_years, iv, opt_type)

                    record = OptionRecord(
                        strike=strike,
                        expiry_date=exp_date,
                        option_type=opt_type,
                        gamma=gamma,
                        open_interest=oi,
                        contract_multiplier=100.0,
                        iv=iv,
                        delta=delta,
                    )
                    records.append(record)

                    all_rows.append({
                        "timestamp": now,
                        "symbol": symbol,
                        "strike": strike,
                        "expiry_date": exp_date,
                        "option_type": opt_type,
                        "gamma": gamma,
                        "delta": delta,
                        "iv": iv,
                        "open_interest": oi,
                        "volume": int(row.get("volume", 0) or 0),
                        "bid": float(row.get("bid", 0) or 0),
                        "ask": float(row.get("ask", 0) or 0),
                        "last": float(row.get("lastPrice", 0) or 0),
                        "contract_multiplier": 100.0,
                        "spot": spot,
                        "dte_days": dte_days,
                    })

            time.sleep(0.2)

        raw_df = pd.DataFrame(all_rows)
        logger.info(
            f"Collected {len(records)} contracts for {symbol} "
            f"across {len(valid_exps)} expirations (spot={spot:.2f})"
        )
        return records, raw_df

    def collect_ohlcv(
        self,
        symbol: str,
        period: str = "60d",
        interval: str = "5m",
    ) -> pd.DataFrame:
        """
        Collect OHLCV bars for the underlying.

        Parameters
        ----------
        symbol : str
            Ticker symbol.
        period : str
            yfinance period string (e.g., "60d", "1y").
        interval : str
            Bar interval (e.g., "5m", "15m", "1d").
        """
        try:
            import yfinance as yf
        except ImportError:
            raise ImportError("yfinance is required: pip install yfinance")

        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period, interval=interval)
        df = df.reset_index()
        df.columns = [c.lower().replace(" ", "_") for c in df.columns]

        col_map = {"date": "timestamp", "datetime": "timestamp"}
        df = df.rename(columns=col_map)

        required = ["timestamp", "open", "high", "low", "close", "volume"]
        available = [c for c in required if c in df.columns]
        return df[available]


# ---------------------------------------------------------------------------
# Tradier sandbox collector (alternative free source)
# ---------------------------------------------------------------------------

class TradierCollector:
    """
    Collect option chains from Tradier's free sandbox API.

    Advantages over yfinance:
      - Better rate limits (120 req/min)
      - More reliable data
      - Greeks included when greeks=true parameter is set

    Setup:
      1. Sign up at https://developer.tradier.com (free)
      2. Get a sandbox API token
      3. Pass it as api_token or set TRADIER_API_TOKEN env var
    """

    BASE_URL = "https://sandbox.tradier.com/v1"

    def __init__(
        self,
        api_token: Optional[str] = None,
        risk_free_rate: float = 0.05,
        min_oi: int = 10,
    ):
        self.api_token = api_token or os.environ.get("TRADIER_API_TOKEN", "")
        if not self.api_token:
            raise ValueError(
                "Tradier API token required. Sign up free at "
                "https://developer.tradier.com and pass api_token or "
                "set TRADIER_API_TOKEN env var."
            )
        self.greeks_calc = GreeksCalculator(risk_free_rate)
        self.min_oi = min_oi

    def collect_chain(
        self, symbol: str, max_dte: int = 60
    ) -> tuple[List[OptionRecord], pd.DataFrame]:
        """Collect option chain from Tradier sandbox."""
        import requests

        headers = {
            "Authorization": f"Bearer {self.api_token}",
            "Accept": "application/json",
        }

        exp_resp = requests.get(
            f"{self.BASE_URL}/markets/options/expirations",
            headers=headers,
            params={"symbol": symbol},
        )
        exp_resp.raise_for_status()
        exp_data = exp_resp.json()
        dates = exp_data.get("expirations", {}).get("date", [])

        if isinstance(dates, str):
            dates = [dates]

        now = pd.Timestamp.now()
        cutoff = now + pd.Timedelta(days=max_dte)
        valid_dates = [d for d in dates if pd.Timestamp(d) <= cutoff]

        quote_resp = requests.get(
            f"{self.BASE_URL}/markets/quotes",
            headers=headers,
            params={"symbols": symbol},
        )
        quote_data = quote_resp.json()
        quotes = quote_data.get("quotes", {}).get("quote", {})
        spot = float(quotes.get("last", 0))

        all_rows = []
        records = []

        for exp_date_str in valid_dates:
            chain_resp = requests.get(
                f"{self.BASE_URL}/markets/options/chains",
                headers=headers,
                params={
                    "symbol": symbol,
                    "expiration": exp_date_str,
                    "greeks": "true",
                },
            )
            chain_data = chain_resp.json()
            options = chain_data.get("options", {}).get("option", [])

            if isinstance(options, dict):
                options = [options]

            exp_date = pd.Timestamp(exp_date_str)
            dte_days = max((exp_date - now).days, 1)
            dte_years = dte_days / 365.0

            for opt in options:
                oi = int(opt.get("open_interest", 0) or 0)
                if oi < self.min_oi:
                    continue

                strike = float(opt["strike"])
                opt_type = opt["option_type"]

                greeks_data = opt.get("greeks", {}) or {}
                gamma = float(greeks_data.get("gamma", 0) or 0)
                delta = float(greeks_data.get("delta", 0) or 0)
                iv = float(greeks_data.get("mid_iv", 0) or 0)

                if gamma <= 0 and iv > 0 and spot > 0:
                    gamma = self.greeks_calc.compute_gamma(spot, strike, dte_years, iv, opt_type)
                    delta = self.greeks_calc.compute_delta(spot, strike, dte_years, iv, opt_type)

                record = OptionRecord(
                    strike=strike,
                    expiry_date=exp_date,
                    option_type=opt_type,
                    gamma=gamma if gamma > 0 else 0.001,
                    open_interest=oi,
                    contract_multiplier=100.0,
                    iv=iv if iv > 0 else None,
                    delta=delta,
                )
                records.append(record)

                all_rows.append({
                    "timestamp": now,
                    "symbol": symbol,
                    "strike": strike,
                    "expiry_date": exp_date,
                    "option_type": opt_type,
                    "gamma": gamma,
                    "delta": delta,
                    "iv": iv,
                    "open_interest": oi,
                    "volume": int(opt.get("volume", 0) or 0),
                    "bid": float(opt.get("bid", 0) or 0),
                    "ask": float(opt.get("ask", 0) or 0),
                    "last": float(opt.get("last", 0) or 0),
                    "contract_multiplier": 100.0,
                    "spot": spot,
                    "dte_days": dte_days,
                })

            time.sleep(0.5)

        raw_df = pd.DataFrame(all_rows)
        logger.info(f"Collected {len(records)} contracts from Tradier for {symbol}")
        return records, raw_df


# ---------------------------------------------------------------------------
# Daily snapshot manager (build your own historical dataset)
# ---------------------------------------------------------------------------

class DailySnapshotManager:
    """
    Accumulates daily option chain snapshots into a growing historical
    dataset stored as parquet files.

    Usage:
        manager = DailySnapshotManager("./data")
        manager.save_snapshot("TSLA", raw_df)  # called daily
        history = manager.load_history("TSLA")  # load all snapshots
        provider = manager.to_option_provider("TSLA")  # for backtesting

    Directory structure:
        data_dir/
          TSLA/
            chain_2024-01-15.parquet
            chain_2024-01-16.parquet
            ...
            ohlcv_5m.parquet
          SPY/
            chain_2024-01-15.parquet
            ...
    """

    def __init__(self, data_dir: str = "./data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def save_snapshot(self, symbol: str, chain_df: pd.DataFrame) -> Path:
        """Save a daily chain snapshot."""
        sym_dir = self.data_dir / symbol.upper()
        sym_dir.mkdir(exist_ok=True)

        date_str = pd.Timestamp.now().strftime("%Y-%m-%d")
        filepath = sym_dir / f"chain_{date_str}.parquet"
        chain_df.to_parquet(filepath, index=False)

        logger.info(f"Saved snapshot: {filepath} ({len(chain_df)} rows)")
        return filepath

    def save_ohlcv(self, symbol: str, bars_df: pd.DataFrame, interval: str = "5m") -> Path:
        """Save/append OHLCV bars."""
        sym_dir = self.data_dir / symbol.upper()
        sym_dir.mkdir(exist_ok=True)

        filepath = sym_dir / f"ohlcv_{interval}.parquet"

        if filepath.exists():
            existing = pd.read_parquet(filepath)
            combined = pd.concat([existing, bars_df]).drop_duplicates(
                subset=["timestamp"], keep="last"
            )
            combined = combined.sort_values("timestamp").reset_index(drop=True)
            combined.to_parquet(filepath, index=False)
            logger.info(f"Updated OHLCV: {filepath} ({len(combined)} total bars)")
        else:
            bars_df.to_parquet(filepath, index=False)
            logger.info(f"Saved OHLCV: {filepath} ({len(bars_df)} bars)")

        return filepath

    def load_history(self, symbol: str) -> pd.DataFrame:
        """Load all historical snapshots for a symbol into one DataFrame."""
        sym_dir = self.data_dir / symbol.upper()
        if not sym_dir.exists():
            return pd.DataFrame()

        chain_files = sorted(sym_dir.glob("chain_*.parquet"))
        if not chain_files:
            return pd.DataFrame()

        dfs = [pd.read_parquet(f) for f in chain_files]
        combined = pd.concat(dfs, ignore_index=True)
        combined = combined.sort_values("timestamp").reset_index(drop=True)
        return combined

    def load_ohlcv(self, symbol: str, interval: str = "5m") -> pd.DataFrame:
        """Load stored OHLCV bars."""
        filepath = self.data_dir / symbol.upper() / f"ohlcv_{interval}.parquet"
        if not filepath.exists():
            return pd.DataFrame()
        return pd.read_parquet(filepath)

    def to_option_provider(self, symbol: str):
        """
        Create a CSVOptionDataProvider-compatible object from
        accumulated snapshots.
        """
        from gex_gravity.backtest import CSVOptionDataProvider

        history = self.load_history(symbol)
        if history.empty:
            raise ValueError(f"No historical data for {symbol}")

        tmp_path = self.data_dir / symbol.upper() / "_combined_history.parquet"
        history.to_parquet(tmp_path, index=False)
        return CSVOptionDataProvider(str(tmp_path))

    def get_snapshot_dates(self, symbol: str) -> List[str]:
        """List all dates with saved snapshots."""
        sym_dir = self.data_dir / symbol.upper()
        if not sym_dir.exists():
            return []
        files = sorted(sym_dir.glob("chain_*.parquet"))
        return [f.stem.replace("chain_", "") for f in files]


# ---------------------------------------------------------------------------
# Convenience: collect everything for one symbol
# ---------------------------------------------------------------------------

def collect_daily_snapshot(
    symbol: str,
    data_dir: str = "./data",
    source: str = "yfinance",
    tradier_token: Optional[str] = None,
    max_dte: int = 60,
    ohlcv_period: str = "60d",
    ohlcv_interval: str = "5m",
) -> Dict[str, Any]:
    """
    One-call daily collection routine. Run this once per day per symbol
    to build up a historical dataset.

    Returns a dict with collection results.
    """
    manager = DailySnapshotManager(data_dir)

    if source == "tradier":
        collector = TradierCollector(api_token=tradier_token)
    else:
        collector = YFinanceCollector()

    records, chain_df = collector.collect_chain(symbol, max_dte=max_dte)
    chain_path = manager.save_snapshot(symbol, chain_df)

    yf_collector = YFinanceCollector()
    ohlcv_df = yf_collector.collect_ohlcv(symbol, period=ohlcv_period, interval=ohlcv_interval)
    ohlcv_path = manager.save_ohlcv(symbol, ohlcv_df, interval=ohlcv_interval)

    return {
        "symbol": symbol,
        "contracts_collected": len(records),
        "chain_path": str(chain_path),
        "ohlcv_bars": len(ohlcv_df),
        "ohlcv_path": str(ohlcv_path),
        "snapshot_dates": manager.get_snapshot_dates(symbol),
        "source": source,
    }
