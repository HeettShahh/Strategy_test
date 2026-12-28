"""
Non-leaking backtest engine for the GEX Gravity strategy.

Critical anti-leak guarantees:
  1. GEX profiles are supplied with timestamps; the engine only uses
     profiles whose timestamp <= the current bar's timestamp.
  2. VWAP is computed cumulatively within each session (no future data).
  3. ATR is computed from bars strictly before the evaluation window.
  4. Option chain snapshots are never forward-filled beyond their
     availability time.

The engine supports walk-forward optimization via configurable
train/test window splits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable

import numpy as np
import pandas as pd

from gex_gravity.core import GEXProfile, OptionRecord, compute_gex_per_strike
from gex_gravity.strategy import (
    GEXGravityStrategy,
    StrategyConfig,
    TradeAction,
    TradeRecord,
)
from gex_gravity.vwap import VWAP


@dataclass
class BacktestResult:
    """Complete backtest output."""

    trades: List[TradeRecord]
    equity_curve: pd.Series
    daily_returns: pd.Series
    performance: Dict[str, Any]
    config: StrategyConfig
    bars_processed: int
    signals_generated: int
    trades_taken: int
    trades_filtered_by_vwap: int


class OptionDataProvider:
    """
    Abstract interface for supplying option chain snapshots.

    Subclass this for your specific data source (CSV files, database,
    API, etc.). The backtest engine calls `get_chain()` for each bar.
    """

    def get_chain(
        self, symbol: str, timestamp: pd.Timestamp
    ) -> Optional[List[OptionRecord]]:
        """
        Return the option chain snapshot available at *timestamp*.

        CRITICAL: must return only data that was genuinely available
        at *timestamp*. If using end-of-day OI, return None for
        intraday bars on the same day (the OI wasn't known yet).
        Return the previous day's closing OI instead.
        """
        raise NotImplementedError


class CSVOptionDataProvider(OptionDataProvider):
    """
    Loads option chain snapshots from a CSV/parquet file.

    Expected columns:
        timestamp, strike, expiry_date, option_type, gamma,
        open_interest, contract_multiplier (optional), iv (optional)
    """

    def __init__(self, filepath: str, timestamp_col: str = "timestamp"):
        ext = filepath.rsplit(".", 1)[-1].lower()
        if ext == "parquet":
            self._data = pd.read_parquet(filepath)
        else:
            self._data = pd.read_csv(filepath, parse_dates=[timestamp_col, "expiry_date"])

        self._data[timestamp_col] = pd.to_datetime(self._data[timestamp_col])
        self._data = self._data.sort_values(timestamp_col)
        self._timestamps = sorted(self._data[timestamp_col].unique())
        self._ts_col = timestamp_col

    def get_chain(
        self, symbol: str, timestamp: pd.Timestamp
    ) -> Optional[List[OptionRecord]]:
        available_ts = [t for t in self._timestamps if t <= timestamp]
        if not available_ts:
            return None

        latest_ts = available_ts[-1]
        subset = self._data[self._data[self._ts_col] == latest_ts]

        records = []
        for _, row in subset.iterrows():
            records.append(
                OptionRecord(
                    strike=float(row["strike"]),
                    expiry_date=pd.Timestamp(row["expiry_date"]),
                    option_type=str(row["option_type"]).lower(),
                    gamma=float(row["gamma"]),
                    open_interest=float(row["open_interest"]),
                    contract_multiplier=float(
                        row.get("contract_multiplier", 100)
                    ),
                    iv=float(row["iv"]) if "iv" in row and pd.notna(row.get("iv")) else None,
                )
            )
        return records if records else None


class BacktestEngine:
    """
    Run the GEX Gravity strategy over historical data.

    Parameters
    ----------
    bars : DataFrame
        OHLCV bars with columns: timestamp, open, high, low, close, volume.
    option_provider : OptionDataProvider
        Supplies timestamped option chain snapshots.
    symbol : str
        Ticker/symbol being traded.
    config : StrategyConfig
        Strategy parameters.
    warmup_bars : int
        Number of bars reserved for ATR calculation before trading starts.
    """

    def __init__(
        self,
        bars: pd.DataFrame,
        option_provider: OptionDataProvider,
        symbol: str = "GENERIC",
        config: Optional[StrategyConfig] = None,
        warmup_bars: int = 20,
    ):
        self.bars = bars.copy()
        if "timestamp" in self.bars.columns:
            self.bars["timestamp"] = pd.to_datetime(self.bars["timestamp"])
            self.bars = self.bars.sort_values("timestamp").reset_index(drop=True)
        self.option_provider = option_provider
        self.symbol = symbol
        self.config = config or StrategyConfig()
        self.warmup_bars = warmup_bars

    def run(self) -> BacktestResult:
        """Execute the full backtest. Returns a BacktestResult."""
        strategy = GEXGravityStrategy(self.config)

        vwap_calc = VWAP(band_multiplier=self.config.vwap_band_multiplier)
        vwap_df = vwap_calc.compute(self.bars)

        warmup = self.bars.iloc[: self.warmup_bars]
        strategy.initialize_atr(warmup)

        equity = [0.0]
        signals_generated = 0
        trades_filtered = 0
        last_profile: Optional[GEXProfile] = None

        for i in range(self.warmup_bars, len(self.bars)):
            row = self.bars.iloc[i]
            ts = pd.Timestamp(row["timestamp"]) if "timestamp" in row.index else pd.Timestamp.now()
            price = float(row["close"])

            v = vwap_df.iloc[i]
            vwap_val = float(v["vwap"]) if pd.notna(v.get("vwap")) else price
            vwap_upper = float(v["vwap_upper"]) if pd.notna(v.get("vwap_upper")) else price * 1.01
            vwap_lower = float(v["vwap_lower"]) if pd.notna(v.get("vwap_lower")) else price * 0.99

            chain = self.option_provider.get_chain(self.symbol, ts)
            if chain is not None:
                profile = compute_gex_per_strike(
                    chain,
                    price,
                    ts,
                    min_dte=self.config.min_dte,
                    max_dte=self.config.max_dte,
                    min_oi=self.config.min_oi,
                    moneyness_range=self.config.moneyness_range,
                )
                last_profile = profile
            elif last_profile is not None:
                profile = GEXProfile(
                    spot=price,
                    timestamp=last_profile.timestamp,
                    strikes=last_profile.strikes,
                    net_gex=last_profile.net_gex,
                    abs_gex=last_profile.abs_gex,
                    call_gex=last_profile.call_gex,
                    put_gex=last_profile.put_gex,
                )
            else:
                equity.append(equity[-1])
                continue

            if i % max(self.config.atr_period * 2, 50) == 0 and i > self.warmup_bars + 10:
                strategy.update_atr(self.bars.iloc[max(0, i - self.config.atr_period * 3) : i])

            signals_generated += 1
            action = strategy.on_bar(ts, price, vwap_val, vwap_upper, vwap_lower, profile)

            if action == TradeAction.NO_TRADE and strategy.position is None:
                trades_filtered += 1

            if strategy.trades and len(strategy.trades) > len(equity) - 1 - self.warmup_bars:
                equity.append(equity[-1] + strategy.trades[-1].pnl)
            else:
                current_pnl = 0.0
                if strategy.position is not None:
                    pos = strategy.position
                    if pos.direction.value == 1:
                        current_pnl = (price - pos.entry_price) * pos.size
                    else:
                        current_pnl = (pos.entry_price - price) * pos.size
                equity.append(equity[-1] + current_pnl - (equity[-1] if len(equity) > 1 else 0))

        realized_equity = [0.0]
        for t in strategy.trades:
            realized_equity.append(realized_equity[-1] + t.pnl)

        eq_series = pd.Series(realized_equity, name="equity")
        daily_returns = eq_series.diff().dropna()

        return BacktestResult(
            trades=strategy.trades,
            equity_curve=eq_series,
            daily_returns=daily_returns,
            performance=strategy.get_performance_summary(),
            config=self.config,
            bars_processed=len(self.bars) - self.warmup_bars,
            signals_generated=signals_generated,
            trades_taken=len(strategy.trades),
            trades_filtered_by_vwap=trades_filtered,
        )


class WalkForwardOptimizer:
    """
    Walk-forward optimization framework.

    Splits data into sequential train/test windows, optimizes parameters
    on each train window, then evaluates out-of-sample on the test window.
    This prevents overfitting to a single historical period.

    Parameters
    ----------
    bars : DataFrame
        Full OHLCV dataset.
    option_provider : OptionDataProvider
        Option chain data source.
    symbol : str
        Ticker being tested.
    train_ratio : float
        Fraction of each window used for training (e.g., 0.7 = 70% train).
    n_windows : int
        Number of walk-forward windows.
    param_grid : dict
        Parameter names → lists of values to search.
    objective : str
        Metric to optimize: "profit_factor", "total_pnl", "win_rate",
        "expectancy", "sharpe".
    """

    def __init__(
        self,
        bars: pd.DataFrame,
        option_provider: OptionDataProvider,
        symbol: str = "GENERIC",
        train_ratio: float = 0.70,
        n_windows: int = 5,
        param_grid: Optional[Dict[str, list]] = None,
        objective: str = "profit_factor",
    ):
        self.bars = bars
        self.option_provider = option_provider
        self.symbol = symbol
        self.train_ratio = train_ratio
        self.n_windows = n_windows
        self.param_grid = param_grid or {}
        self.objective = objective

    def run(self) -> Dict[str, Any]:
        """
        Execute walk-forward optimization.

        Returns a dict with per-window results and aggregate out-of-sample
        performance.
        """
        total_len = len(self.bars)
        window_size = total_len // self.n_windows
        results = []

        for w in range(self.n_windows):
            start = w * window_size
            end = min(start + window_size, total_len)
            window_bars = self.bars.iloc[start:end].reset_index(drop=True)

            train_end = int(len(window_bars) * self.train_ratio)
            train_bars = window_bars.iloc[:train_end].reset_index(drop=True)
            test_bars = window_bars.iloc[train_end:].reset_index(drop=True)

            if len(train_bars) < 30 or len(test_bars) < 10:
                continue

            best_config = self._optimize_window(train_bars)

            test_engine = BacktestEngine(
                test_bars, self.option_provider, self.symbol, best_config
            )
            test_result = test_engine.run()

            results.append(
                {
                    "window": w,
                    "train_bars": len(train_bars),
                    "test_bars": len(test_bars),
                    "best_config": best_config,
                    "test_performance": test_result.performance,
                    "test_trades": len(test_result.trades),
                }
            )

        all_oos_trades = []
        for r in results:
            all_oos_trades.extend(
                r.get("test_performance", {}).get("total_trades", 0)
                for _ in [1]
            )

        return {
            "n_windows": len(results),
            "window_results": results,
            "aggregate_oos_trades": sum(
                r["test_performance"].get("total_trades", 0) for r in results
            ),
            "aggregate_oos_pnl": sum(
                r["test_performance"].get("total_pnl", 0) for r in results
            ),
            "aggregate_oos_win_rate": np.mean(
                [r["test_performance"].get("win_rate", 0) for r in results if r["test_performance"].get("total_trades", 0) > 0]
            ) if results else 0,
        }

    def _optimize_window(self, train_bars: pd.DataFrame) -> StrategyConfig:
        """Grid search over param_grid on the training window."""
        if not self.param_grid:
            return StrategyConfig()

        import itertools

        keys = list(self.param_grid.keys())
        values = list(self.param_grid.values())
        best_score = float("-inf")
        best_config = StrategyConfig()

        for combo in itertools.product(*values):
            params = dict(zip(keys, combo))
            config = StrategyConfig(**params)

            try:
                engine = BacktestEngine(
                    train_bars, self.option_provider, self.symbol, config
                )
                result = engine.run()
                perf = result.performance
            except Exception:
                continue

            if perf.get("total_trades", 0) < 3:
                continue

            score = perf.get(self.objective, 0)
            if isinstance(score, (int, float)) and score > best_score:
                best_score = score
                best_config = config

        return best_config
