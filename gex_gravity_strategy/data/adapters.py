"""
Data Adapters

These implement the OptionDataProvider protocol for different data sources.
Add your own adapter for your specific data feed.

The critical contract: get_chain_at(timestamp) must return ONLY data
that was genuinely available at that timestamp. No future data.
"""

import pandas as pd
from typing import Optional
from pathlib import Path


class InMemoryOptionDataProvider:
    """
    Simple in-memory provider for pre-loaded data.

    Use this when you've already loaded and validated your historical
    option chain snapshots.
    """

    def __init__(self):
        self._chains: dict[str, dict[pd.Timestamp, pd.DataFrame]] = {}
        self._spots: dict[str, dict[pd.Timestamp, float]] = {}

    def add_chain(self, symbol: str, timestamp: pd.Timestamp, chain: pd.DataFrame):
        if symbol not in self._chains:
            self._chains[symbol] = {}
        self._chains[symbol][timestamp] = chain

    def add_spot(self, symbol: str, timestamp: pd.Timestamp, spot: float):
        if symbol not in self._spots:
            self._spots[symbol] = {}
        self._spots[symbol][timestamp] = spot

    def get_chain_at(self, timestamp: pd.Timestamp, symbol: str) -> Optional[pd.DataFrame]:
        """
        Returns the most recent chain snapshot AT OR BEFORE the timestamp.
        This ensures no look-ahead: we use the latest available data, not future data.
        """
        if symbol not in self._chains:
            return None

        available = {ts: chain for ts, chain in self._chains[symbol].items() if ts <= timestamp}
        if not available:
            return None

        latest_ts = max(available.keys())
        return available[latest_ts]

    def get_spot_at(self, timestamp: pd.Timestamp, symbol: str) -> Optional[float]:
        if symbol not in self._spots:
            return None

        available = {ts: spot for ts, spot in self._spots[symbol].items() if ts <= timestamp}
        if not available:
            return None

        latest_ts = max(available.keys())
        return available[latest_ts]


class CSVOptionDataProvider:
    """
    CSV-based data provider.

    Expects a directory structure:
        data_dir/
            {symbol}/
                chains/
                    {YYYYMMDD_HHMM}.csv
                spots/
                    {YYYYMMDD}.csv

    Chain CSV format:
        strike, expiration, option_type, gamma, open_interest, iv

    Spots CSV format:
        timestamp, price
    """

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self._chain_cache: dict[str, dict[pd.Timestamp, pd.DataFrame]] = {}
        self._spot_cache: dict[str, pd.DataFrame] = {}

    def get_chain_at(self, timestamp: pd.Timestamp, symbol: str) -> Optional[pd.DataFrame]:
        if symbol not in self._chain_cache:
            self._load_chains(symbol)

        if symbol not in self._chain_cache:
            return None

        available = {ts: chain for ts, chain in self._chain_cache[symbol].items() if ts <= timestamp}
        if not available:
            return None

        latest_ts = max(available.keys())
        return available[latest_ts]

    def get_spot_at(self, timestamp: pd.Timestamp, symbol: str) -> Optional[float]:
        if symbol not in self._spot_cache:
            self._load_spots(symbol)

        if symbol not in self._spot_cache or self._spot_cache[symbol].empty:
            return None

        df = self._spot_cache[symbol]
        available = df[df.index <= timestamp]
        if available.empty:
            return None

        return float(available.iloc[-1]["price"])

    def _load_chains(self, symbol: str):
        chain_dir = self.data_dir / symbol / "chains"
        if not chain_dir.exists():
            return

        self._chain_cache[symbol] = {}

        for csv_file in sorted(chain_dir.glob("*.csv")):
            try:
                ts = pd.Timestamp(csv_file.stem.replace("_", " "))
                df = pd.read_csv(csv_file)
                df["expiration"] = pd.to_datetime(df["expiration"])
                self._chain_cache[symbol][ts] = df
            except (ValueError, KeyError):
                continue

    def _load_spots(self, symbol: str):
        spot_dir = self.data_dir / symbol / "spots"
        if not spot_dir.exists():
            return

        frames = []
        for csv_file in sorted(spot_dir.glob("*.csv")):
            try:
                df = pd.read_csv(csv_file, parse_dates=["timestamp"], index_col="timestamp")
                frames.append(df)
            except (ValueError, KeyError):
                continue

        if frames:
            self._spot_cache[symbol] = pd.concat(frames).sort_index()
        else:
            self._spot_cache[symbol] = pd.DataFrame()
