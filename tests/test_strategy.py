"""Tests for the full GEX Gravity strategy orchestrator."""

import numpy as np
import pandas as pd
import pytest

from gex_gravity.strategy import GEXGravityStrategy, StrategyConfig, TradeAction
from gex_gravity.synthetic import (
    generate_ohlcv,
    generate_mean_reverting_scenario,
    SyntheticOptionProvider,
    ScenarioConfig,
)
from gex_gravity.backtest import BacktestEngine


def _make_warmup_bars(n=25, start_price=100.0):
    """Generate simple warmup bars for ATR initialization."""
    rng = np.random.RandomState(42)
    rows = []
    price = start_price
    for i in range(n):
        noise = rng.randn() * 0.01 * price
        close = price + noise
        rows.append({
            "timestamp": pd.Timestamp("2024-01-02 09:15") + pd.Timedelta(minutes=5 * i),
            "open": price,
            "high": max(price, close) + abs(rng.randn() * 0.5),
            "low": min(price, close) - abs(rng.randn() * 0.5),
            "close": close,
            "volume": 100000,
        })
        price = close
    return pd.DataFrame(rows)


class TestStrategyInitialization:
    def test_atr_initialization(self):
        strategy = GEXGravityStrategy()
        bars = _make_warmup_bars()
        atr = strategy.initialize_atr(bars)
        assert atr > 0

    def test_on_bar_requires_init(self):
        strategy = GEXGravityStrategy()
        with pytest.raises(RuntimeError, match="initialize_atr"):
            from gex_gravity.core import GEXProfile
            profile = GEXProfile(100.0, pd.Timestamp.now(),
                                 np.array([]), np.array([]),
                                 np.array([]), np.array([]), np.array([]))
            strategy.on_bar(pd.Timestamp.now(), 100.0, 100.0, 101.0, 99.0, profile)


class TestStrategyConfig:
    def test_default_config(self):
        config = StrategyConfig()
        assert config.min_bias_threshold == 0.10
        assert config.max_risk_pct == 0.03
        assert config.vwap_rejection_mode in ("reduce", "reject", "ignore")

    def test_custom_config(self):
        config = StrategyConfig(min_bias_threshold=0.20, max_risk_pct=0.05)
        assert config.min_bias_threshold == 0.20
        assert config.max_risk_pct == 0.05


class TestBacktestIntegration:
    def test_backtest_runs_without_error(self):
        bars, provider, sc = generate_mean_reverting_scenario()
        engine = BacktestEngine(bars, provider, "TEST", StrategyConfig())
        result = engine.run()

        assert result.bars_processed > 0
        assert result.signals_generated >= 0
        assert isinstance(result.performance, dict)

    def test_performance_metrics(self):
        bars, provider, sc = generate_mean_reverting_scenario()
        engine = BacktestEngine(bars, provider, "TEST", StrategyConfig())
        result = engine.run()

        perf = result.performance
        if perf["total_trades"] > 0:
            assert 0 <= perf["win_rate"] <= 1
            assert perf["profit_factor"] >= 0
            assert "exit_reasons" in perf

    def test_no_future_leak_basic(self):
        """
        Verify that the strategy doesn't use future information.
        Truncating the data should produce the same trades for
        overlapping bars.
        """
        bars, provider, sc = generate_mean_reverting_scenario()
        config = StrategyConfig()

        full_engine = BacktestEngine(bars, provider, "TEST", config)
        full_result = full_engine.run()

        half = len(bars) // 2
        half_bars = bars.iloc[:half].reset_index(drop=True)
        half_engine = BacktestEngine(half_bars, provider, "TEST", config)
        half_result = half_engine.run()

        if half_result.trades and full_result.trades:
            for ht in half_result.trades:
                matching = [
                    ft for ft in full_result.trades
                    if ft.entry_time == ht.entry_time
                ]
                if matching:
                    assert abs(matching[0].entry_price - ht.entry_price) < 1e-6
