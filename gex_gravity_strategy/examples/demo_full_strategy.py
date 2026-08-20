"""
Full Strategy Demo

Demonstrates the complete GEX Gravity Strategy using synthetic data.
This proves the logic works end-to-end and shows how to connect
each component.

Run with:
    python -m gex_gravity_strategy.examples.demo_full_strategy
"""

import numpy as np
import pandas as pd

from gex_gravity_strategy.core.gex_profile import GEXProfileCalculator, GEXProfile
from gex_gravity_strategy.core.signal import GEXSignalGenerator, Direction
from gex_gravity_strategy.core.stops import StopLossManager
from gex_gravity_strategy.core.vwap import VWAPFilter
from gex_gravity_strategy.backtest.engine import BacktestEngine, BacktestConfig
from gex_gravity_strategy.backtest.metrics import compute_metrics
from gex_gravity_strategy.utils.synthetic_data import (
    generate_synthetic_bars,
    generate_synthetic_chain,
)


def demo_single_signal():
    """Demonstrate a single GEX signal computation."""
    print("=" * 70)
    print("DEMO 1: Single GEX Signal Computation")
    print("=" * 70)

    spot = 345.0
    timestamp = pd.Timestamp("2024-01-15 10:00:00")

    chain = generate_synthetic_chain(
        spot=spot,
        timestamp=timestamp,
        gex_skew=0.5,
        base_oi=8000,
        strike_spacing=5.0,
    )

    calc = GEXProfileCalculator(
        contract_multiplier=100,
        min_dte=0,
        max_dte=45,
        min_oi=10,
        strike_range_pct=0.10,
    )

    profile = calc.compute_profile(chain, spot, timestamp)

    print(f"\nSpot Price: ${spot:.2f}")
    print(f"Total GEX: ${profile.total_gex:,.0f}")
    print(f"Gamma Flip Level: ${profile.gamma_flip_level:.2f}" if profile.gamma_flip_level else "Gamma Flip: N/A")
    print(f"\nTop 5 GEX Levels Above:")
    for level in sorted(profile.levels_above, key=lambda l: abs(l.net_gex), reverse=True)[:5]:
        print(f"  ${level.strike:.0f}: ${level.net_gex:,.0f} (dist: {level.distance_pct*100:.2f}%)")

    print(f"\nTop 5 GEX Levels Below:")
    for level in sorted(profile.levels_below, key=lambda l: abs(l.net_gex), reverse=True)[:5]:
        print(f"  ${level.strike:.0f}: ${level.net_gex:,.0f} (dist: {level.distance_pct*100:.2f}%)")

    signal_gen = GEXSignalGenerator(
        distance_decay_power=1.0,
        min_bias_threshold=0.10,
        min_strength_threshold=0.15,
        asymmetry_ratio_threshold=1.2,
    )

    atr = spot * 0.015
    signal = signal_gen.generate_signal(profile, atr)

    print(f"\n--- SIGNAL ---")
    print(f"Direction: {signal.direction.name}")
    print(f"Bias Score: {signal.bias_score:+.4f}")
    print(f"Signal Strength: {signal.signal_strength:.4f}")
    print(f"Destination: ${signal.destination_strike:.2f}" if signal.destination_strike else "Destination: None")
    print(f"Reason: {signal.reason}")

    print(f"\nUpper Pressure: {signal.upper_pressure:.2f}")
    print(f"Lower Pressure: {signal.lower_pressure:.2f}")

    return profile, signal


def demo_stop_loss():
    """Demonstrate the three-layer stop system."""
    print("\n" + "=" * 70)
    print("DEMO 2: Three-Layer Stop Loss System")
    print("=" * 70)

    spot = 345.0
    timestamp = pd.Timestamp("2024-01-15 10:00:00")

    chain = generate_synthetic_chain(spot=spot, timestamp=timestamp, gex_skew=0.4)
    calc = GEXProfileCalculator(contract_multiplier=100)
    profile = calc.compute_profile(chain, spot, timestamp)

    stop_mgr = StopLossManager(
        atr_multiplier_min=1.0,
        atr_multiplier_max=3.0,
        structural_buffer_pct=0.002,
        max_risk_pct=0.03,
    )

    atr = 5.0
    entry_price = 345.0

    stop_long = stop_mgr.compute_stop(entry_price, Direction.LONG, profile, atr)

    print(f"\nEntry: ${entry_price:.2f} (LONG)")
    print(f"ATR: ${atr:.2f}")
    print(f"\nLayer 1 - Structural GEX Stop: ${stop_long.structural_stop:.2f}")
    print(f"  Opposing GEX Level: ${stop_long.opposing_gex_level:.2f}" if stop_long.opposing_gex_level else "  No opposing level")
    print(f"Layer 2 - ATR Safety Stop: ${stop_long.atr_stop:.2f}")
    print(f"\nEffective Stop: ${stop_long.effective_stop:.2f}")
    print(f"Stop Distance: ${stop_long.stop_distance:.2f} ({stop_long.stop_distance_pct*100:.2f}%)")
    print(f"Layer Used: {stop_long.layer_used}")

    stop_short = stop_mgr.compute_stop(entry_price, Direction.SHORT, profile, atr)

    print(f"\n--- SHORT Stop ---")
    print(f"Entry: ${entry_price:.2f} (SHORT)")
    print(f"Effective Stop: ${stop_short.effective_stop:.2f}")
    print(f"Stop Distance: ${stop_short.stop_distance:.2f} ({stop_short.stop_distance_pct*100:.2f}%)")
    print(f"Layer Used: {stop_short.layer_used}")


def demo_vwap_filter():
    """Demonstrate VWAP confirmation logic."""
    print("\n" + "=" * 70)
    print("DEMO 3: VWAP Confirmation Filter")
    print("=" * 70)

    vwap_filter = VWAPFilter(
        reclaim_threshold_pct=0.001,
        conflict_reduction=0.5,
    )

    scenarios = [
        ("LONG + Above VWAP", 347.0, 345.0, Direction.LONG),
        ("LONG + Below VWAP", 343.0, 345.0, Direction.LONG),
        ("SHORT + Below VWAP", 343.0, 345.0, Direction.SHORT),
        ("SHORT + Above VWAP", 347.0, 345.0, Direction.SHORT),
    ]

    for name, price, vwap, direction in scenarios:
        state = vwap_filter.evaluate(
            current_price=price,
            vwap_value=vwap,
            gex_direction=direction,
        )
        print(f"\n{name}:")
        print(f"  Price=${price:.2f}, VWAP=${vwap:.2f}")
        print(f"  Confidence: {state.confidence.value}")
        print(f"  Size Multiplier: {state.position_size_multiplier:.2f}")
        print(f"  Reason: {state.reason}")


def demo_full_backtest():
    """Demonstrate full backtest with synthetic data."""
    print("\n" + "=" * 70)
    print("DEMO 4: Full Backtest (Synthetic Data)")
    print("=" * 70)

    bars = generate_synthetic_bars(
        n_bars=200,
        start_price=345.0,
        volatility=0.015,
        trend=0.0002,
    )

    print(f"\nGenerated {len(bars)} bars from {bars.index[0]} to {bars.index[-1]}")
    print(f"Price range: ${bars['close'].min():.2f} - ${bars['close'].max():.2f}")

    calc = GEXProfileCalculator(contract_multiplier=100, strike_range_pct=0.08)

    gex_profiles = {}
    for i in range(0, len(bars), 5):
        ts = bars.index[i]
        spot = bars.iloc[i]["close"]
        skew = 0.3 * np.sin(i / 20) + 0.1 * np.random.randn()
        chain = generate_synthetic_chain(
            spot=spot,
            timestamp=ts,
            gex_skew=skew,
            base_oi=5000,
        )
        profile = calc.compute_profile(chain, spot, ts)
        gex_profiles[ts] = profile

    print(f"Generated {len(gex_profiles)} GEX profiles")

    config = BacktestConfig(
        symbol="TSLA",
        bar_timeframe="5min",
        contract_multiplier=100,
        distance_decay_power=1.0,
        min_bias_threshold=0.12,
        min_strength_threshold=0.18,
        asymmetry_ratio_threshold=1.25,
        atr_multiplier_min=1.0,
        atr_multiplier_max=2.5,
        structural_buffer_pct=0.002,
        max_risk_pct=0.025,
        slippage_pct=0.0003,
        commission_per_trade=0.0,
        max_hold_bars=40,
        atr_period=14,
        gex_recalc_frequency=1,
    )

    engine = BacktestEngine(config)
    metrics = engine.run(
        bars,
        gex_profiles=gex_profiles,
        show_progress=False,
    )

    print(f"\n{'─' * 50}")
    print(f"  BACKTEST RESULTS")
    print(f"{'─' * 50}")
    print(f"  Total Trades:      {metrics.total_trades}")
    print(f"  Win Rate:          {metrics.win_rate*100:.1f}%")
    print(f"  Profit Factor:     {metrics.profit_factor:.2f}")
    print(f"  Expectancy/Trade:  ${metrics.expectancy_per_trade:.4f}")
    print(f"  Total P&L:         ${metrics.total_pnl:.2f}")
    print(f"  Total P&L %:       {metrics.total_pnl_pct*100:.2f}%")
    print(f"  Max Drawdown:      ${metrics.max_drawdown:.2f}")
    print(f"  Max Drawdown %:    {metrics.max_drawdown_pct*100:.2f}%")
    print(f"  Sharpe Ratio:      {metrics.sharpe_ratio:.2f}")
    print(f"  Avg Hold (bars):   {metrics.avg_hold_bars:.1f}")
    print(f"{'─' * 50}")
    print(f"  Long Trades:       {metrics.long_trades} (WR: {metrics.long_win_rate*100:.1f}%)")
    print(f"  Short Trades:      {metrics.short_trades} (WR: {metrics.short_win_rate*100:.1f}%)")
    print(f"  Long P&L:          ${metrics.long_pnl:.2f}")
    print(f"  Short P&L:         ${metrics.short_pnl:.2f}")
    print(f"{'─' * 50}")
    print(f"  Exit Breakdown:")
    print(f"    Target Reached:  {metrics.target_exits}")
    print(f"    Stop Hit:        {metrics.stop_exits}")
    print(f"    Thesis Invalid:  {metrics.thesis_exits}")
    print(f"    Signal Reversal: {metrics.reversal_exits}")
    print(f"    Session End:     {metrics.session_exits}")
    print(f"{'─' * 50}")

    if engine.trade_log.trades:
        df = engine.trade_log.to_dataframe()
        print(f"\nSample Trades:")
        print(df[["entry_time", "direction", "entry_price", "exit_price", "pnl", "exit_reason"]].head(10).to_string())

    return metrics


def main():
    print("\n" + "╔" + "═" * 68 + "╗")
    print("║" + " DYNAMIC GEX GRAVITY / ROTATION STRATEGY ".center(68) + "║")
    print("║" + " Proof of Concept Demonstration ".center(68) + "║")
    print("╚" + "═" * 68 + "╝")

    demo_single_signal()
    demo_stop_loss()
    demo_vwap_filter()
    metrics = demo_full_backtest()

    print("\n" + "=" * 70)
    print("STRATEGY SUMMARY")
    print("=" * 70)
    print("""
    Core Hypothesis:
        Price migrates toward the side with stronger weighted GEX
        concentration. When it reaches that region and the imbalance
        flips, exit and potentially reverse.

    Components:
        1. GEX Profile Calculator → builds the gamma landscape
        2. Weighted Signal Generator → identifies direction + destination
        3. Three-Layer Stop System → structural, ATR, thesis invalidation
        4. VWAP Filter → confirmation / position sizing
        5. Backtest Engine → non-leaking evaluation

    Next Steps:
        1. Connect to real historical option chain data
        2. Run walk-forward optimization
        3. Compare Version 1 (GEX only) vs Version 2 (GEX + VWAP)
        4. Statistical significance testing
    """)


if __name__ == "__main__":
    main()
