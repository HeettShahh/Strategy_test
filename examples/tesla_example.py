"""
Example: Tesla-like GEX Gravity scenario.

Recreates the exact scenario from the conversation:
  - TSLA at $345, current GEX row at $54M
  - $350 has higher GEX ($55.5M) → expect upward move → LONG
  - After price reaches $350, GEX below is dominant → expect downward → SHORT

This demonstrates how the strategy dynamically rotates between
GEX gravity points.

Usage:
    python examples/tesla_example.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from gex_gravity.core import GEXProfile, OptionRecord, compute_gex_per_strike
from gex_gravity.signals import GEXGravitySignal, Direction
from gex_gravity.stops import StopManager
from gex_gravity.vwap import VWAP, VWAPConfirmation


def create_tesla_scenario():
    """
    Build the Tesla GEX profile from the conversation.

    At $345:
      - $350 has $55.5M GEX (above current)
      - $345 has $54.0M GEX (current)
      - Below $345: mostly green but lower values

    The strategy should signal LONG because the weighted GEX
    concentration above ($350 @ $55.5M) exceeds what's below.
    """
    print("=" * 60)
    print("  TESLA GEX GRAVITY — Step-by-Step Walkthrough")
    print("=" * 60)

    spot = 345.0
    atr = 5.0  # typical 5-min ATR for TSLA
    ts = pd.Timestamp("2024-06-15 10:00")

    gex_levels = {
        330.0: 20_000_000,
        332.5: 25_000_000,
        335.0: 35_000_000,
        337.5: 40_000_000,
        340.0: 45_000_000,
        342.5: 50_000_000,
        345.0: 54_000_000,  # current price
        347.5: 52_000_000,
        350.0: 55_500_000,  # maximum
        352.5: 48_000_000,
        355.0: 42_000_000,
        357.5: 35_000_000,
        360.0: 28_000_000,
    }

    chain = _gex_levels_to_chain(gex_levels, spot, ts)
    profile = compute_gex_per_strike(
        chain, spot, ts, min_dte=0, max_dte=60, min_oi=1, moneyness_range=(0.90, 1.10)
    )

    signal_engine = GEXGravitySignal(atr=atr, distance_decay_power=1.5, min_bias_threshold=0.05)
    signal = signal_engine.compute(profile)

    print(f"\n  Step 1: TSLA @ ${spot:.0f}")
    print(f"  GEX Profile:")
    for k, v in sorted(gex_levels.items()):
        marker = " <<<" if k == spot else ""
        print(f"    ${k:>6.1f}  →  ${v/1e6:>5.1f}M{marker}")

    print(f"\n  Signal:")
    print(f"    Direction:    {signal.direction.name}")
    print(f"    GEX Bias:     {signal.gex_bias:+.3f}")
    print(f"    Upper Score:  {signal.upper_score:,.0f}")
    print(f"    Lower Score:  {signal.lower_score:,.0f}")
    print(f"    Target:       ${signal.target_strike}")
    print(f"    Confidence:   {signal.confidence:.1%}")
    print(f"    Gamma Flip:   {signal.gamma_flip}")

    stop_mgr = StopManager(atr=atr, min_atr_multiple=1.5, max_risk_pct=0.03)
    stop = stop_mgr.compute_stop(signal.direction, spot, profile)
    print(f"    Stop Price:   ${stop:.2f}")

    print(f"\n  → Strategy enters LONG at ${spot:.0f}, target ${signal.target_strike}, stop ${stop:.2f}")

    print(f"\n{'-'*60}")
    print(f"  Step 2: TSLA reaches $350 — recalculate")
    print(f"{'-'*60}")

    new_spot = 350.0
    gex_levels_at_350 = {
        330.0: 18_000_000,
        332.5: 22_000_000,
        335.0: 30_000_000,
        337.5: 38_000_000,
        340.0: 44_000_000,
        342.5: 50_000_000,
        345.0: 54_000_000,  # big level BELOW current
        347.5: 51_000_000,
        350.0: 53_000_000,  # current price — GEX has decreased
        352.5: 40_000_000,
        355.0: 35_000_000,
        357.5: 28_000_000,
        360.0: 22_000_000,
    }

    chain2 = _gex_levels_to_chain(gex_levels_at_350, new_spot, ts + pd.Timedelta(minutes=30))
    profile2 = compute_gex_per_strike(
        chain2, new_spot, ts + pd.Timedelta(minutes=30),
        min_dte=0, max_dte=60, min_oi=1, moneyness_range=(0.90, 1.10),
    )

    signal2 = signal_engine.compute(profile2)

    print(f"\n  GEX Profile at $350:")
    for k, v in sorted(gex_levels_at_350.items()):
        marker = " <<<" if k == new_spot else ""
        print(f"    ${k:>6.1f}  →  ${v/1e6:>5.1f}M{marker}")

    print(f"\n  New Signal:")
    print(f"    Direction:    {signal2.direction.name}")
    print(f"    GEX Bias:     {signal2.gex_bias:+.3f}")
    print(f"    Upper Score:  {signal2.upper_score:,.0f}")
    print(f"    Lower Score:  {signal2.lower_score:,.0f}")
    print(f"    Target:       ${signal2.target_strike}")
    print(f"    Confidence:   {signal2.confidence:.1%}")

    should_rev = signal_engine.should_reverse(Direction.LONG, signal2)
    print(f"\n  Should reverse?  {should_rev}")

    if signal2.direction == Direction.SHORT:
        stop2 = stop_mgr.compute_stop(signal2.direction, new_spot, profile2)
        print(f"  → Strategy EXITS LONG, ENTERS SHORT at ${new_spot:.0f}")
        print(f"    New target: ${signal2.target_strike}")
        print(f"    New stop:   ${stop2:.2f}")
    else:
        print(f"  → GEX landscape hasn't flipped enough. HOLD long position.")

    print(f"\n{'='*60}")
    print(f"  This demonstrates the GEX Gravity rotation concept:")
    print(f"  Price migrates between GEX concentration points,")
    print(f"  and the strategy dynamically adjusts as the")
    print(f"  landscape changes.")
    print(f"{'='*60}")


def _gex_levels_to_chain(
    gex_levels: dict, spot: float, ts: pd.Timestamp
) -> list:
    """Convert {strike: dollar_gex} map into synthetic OptionRecords."""
    rng = np.random.RandomState(99)
    records = []
    expiry = ts + pd.Timedelta(days=14)

    for strike, target_gex in gex_levels.items():
        gamma = 0.02
        contract_mult = 100.0
        target_oi = target_gex / (gamma * contract_mult * spot * spot * 0.01)

        call_oi = int(target_oi * 0.6)
        put_oi = int(target_oi * 0.4)

        records.append(OptionRecord(
            strike=strike, expiry_date=expiry, option_type="call",
            gamma=gamma, open_interest=max(call_oi, 10), contract_multiplier=contract_mult,
        ))
        records.append(OptionRecord(
            strike=strike, expiry_date=expiry, option_type="put",
            gamma=gamma, open_interest=max(put_oi, 10), contract_multiplier=contract_mult,
        ))

    return records


if __name__ == "__main__":
    create_tesla_scenario()
