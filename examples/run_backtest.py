"""
Example: Run the GEX Gravity strategy backtest with synthetic data.

This demonstrates the full pipeline:
  1. Generate synthetic OHLCV + option chain data
  2. Run the backtest with default parameters
  3. Display performance metrics
  4. Compare three versions (VWAP only, VWAP+GEX, VWAP+GEX+GammaFlip)

Usage:
    python examples/run_backtest.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gex_gravity.backtest import BacktestEngine
from gex_gravity.strategy import StrategyConfig
from gex_gravity.synthetic import (
    generate_trending_scenario,
    generate_mean_reverting_scenario,
    generate_volatile_scenario,
)


def run_scenario(name: str, bars, provider, config_overrides=None):
    """Run a single scenario and print results."""
    print(f"\n{'='*60}")
    print(f"  SCENARIO: {name}")
    print(f"{'='*60}")

    config = StrategyConfig()
    if config_overrides:
        for k, v in config_overrides.items():
            setattr(config, k, v)

    engine = BacktestEngine(
        bars=bars,
        option_provider=provider,
        symbol=name,
        config=config,
    )
    result = engine.run()

    perf = result.performance
    print(f"\n  Bars processed:        {result.bars_processed}")
    print(f"  Signals generated:     {result.signals_generated}")
    print(f"  Trades taken:          {result.trades_taken}")
    print(f"  Trades filtered:       {result.trades_filtered_by_vwap}")

    if perf.get("total_trades", 0) > 0:
        print(f"\n  --- Performance ---")
        print(f"  Total PnL:             {perf['total_pnl']:.2f}")
        print(f"  Win Rate:              {perf['win_rate']:.1%}")
        print(f"  Profit Factor:         {perf['profit_factor']:.2f}")
        print(f"  Payoff Ratio:          {perf['payoff_ratio']:.2f}")
        print(f"  Expectancy:            {perf['expectancy']:.4f}")
        print(f"  Max Drawdown:          {perf['max_drawdown']:.2f}")
        print(f"  Avg Bars Held:         {perf['avg_bars_held']:.1f}")
        print(f"  Long/Short Trades:     {perf['long_trades']}/{perf['short_trades']}")
        print(f"  Long PnL:              {perf['long_pnl']:.2f}")
        print(f"  Short PnL:             {perf['short_pnl']:.2f}")
        print(f"  Exit Reasons:          {perf['exit_reasons']}")
    else:
        print("  No trades generated.")

    return result


def compare_versions(bars, provider):
    """
    Compare three strategy versions as recommended in the conversation:
      V1: High bias threshold (effectively VWAP-only, GEX barely filters)
      V2: VWAP + GEX regime filter (normal parameters)
      V3: VWAP + GEX + tighter parameters (leverages gamma flip)
    """
    print("\n" + "=" * 60)
    print("  VERSION COMPARISON")
    print("=" * 60)

    versions = {
        "V1 (Loose GEX filter)": {"min_bias_threshold": 0.50, "vwap_rejection_mode": "ignore"},
        "V2 (VWAP + GEX)": {"min_bias_threshold": 0.10, "vwap_rejection_mode": "reduce"},
        "V3 (VWAP + GEX + Tight)": {"min_bias_threshold": 0.05, "vwap_rejection_mode": "reject"},
    }

    results = {}
    for name, overrides in versions.items():
        config = StrategyConfig()
        for k, v in overrides.items():
            setattr(config, k, v)

        engine = BacktestEngine(bars, provider, "COMPARE", config)
        result = engine.run()
        results[name] = result

    print(f"\n  {'Version':<30} {'Trades':>7} {'Win%':>7} {'PF':>7} {'PnL':>10} {'MaxDD':>10}")
    print(f"  {'-'*71}")
    for name, r in results.items():
        p = r.performance
        if p.get("total_trades", 0) > 0:
            print(
                f"  {name:<30} {p['total_trades']:>7} "
                f"{p['win_rate']:>6.1%} {p['profit_factor']:>7.2f} "
                f"{p['total_pnl']:>10.2f} {p['max_drawdown']:>10.2f}"
            )
        else:
            print(f"  {name:<30} {'no trades':>7}")


def main():
    print("GEX Gravity Strategy — Backtest Demo")
    print("=" * 60)

    bars_t, prov_t, _ = generate_trending_scenario()
    bars_m, prov_m, _ = generate_mean_reverting_scenario()
    bars_v, prov_v, _ = generate_volatile_scenario()

    run_scenario("Trending Up", bars_t, prov_t)
    run_scenario("Mean Reverting", bars_m, prov_m)
    run_scenario("High Volatility", bars_v, prov_v)

    compare_versions(bars_m, prov_m)

    print("\n" + "=" * 60)
    print("  Backtest complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
