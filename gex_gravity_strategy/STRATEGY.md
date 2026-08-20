# Dynamic GEX Gravity / GEX Rotation Strategy

## Proof Strategy Document

---

## 1. Core Hypothesis

> **Price tends to migrate toward the side of the current price where the weighted GEX concentration is strongest. When price reaches that region and the GEX imbalance flips to the opposite side, the strategy exits and potentially reverses.**

This is NOT the conventional "positive GEX = low vol, negative GEX = high vol" approach. Instead, this strategy treats the **shape of the GEX profile as a directional map** — price is attracted to regions of high gamma concentration.

---

## 2. Strategy Logic (Step-by-Step)

### Step 1: Build the GEX Profile

At every decision timestamp `t`:

1. Fetch the option chain snapshot **available at time `t`** (critical anti-leak rule)
2. For each strike/expiry/type combination:
   ```
   Dollar GEX = sign × gamma × OI × multiplier × spot² × 0.01
   ```
   - Calls → positive sign (dealer short assumption)
   - Puts → negative sign
3. Aggregate by strike to get `net_GEX` per price level
4. Filter: only include strikes within ±X% of spot, with minimum OI and valid DTE

### Step 2: Compute Weighted GEX Imbalance

NOT "which single level is biggest" — instead, a **distance-weighted aggregate**:

```
Weight_i = |GEX_i| / (1 + (distance_i / ATR)^p)
```

Then:
```
Upper Pressure = Σ weights for strikes ABOVE spot
Lower Pressure = Σ weights for strikes BELOW spot

GEX Bias = (Upper - Lower) / (Upper + Lower)
```

Result: normalized score in [-1, +1]
- Positive → bullish (more GEX gravity above)
- Negative → bearish (more GEX gravity below)

### Step 3: Select Destination (Target)

The destination is the specific strike with the **highest attraction score** on the dominant side:

```
Attraction_i = |GEX_i| / (1 + (distance_i / ATR)^p)
```

This ensures:
- A $55M GEX level 1 strike away dominates a $60M level 4 strikes away
- The strategy picks the most *reachable* strong level, not the largest far-away one

### Step 4: Generate Signal

| Condition | Action |
|-----------|--------|
| Bias > +threshold AND strength > min | **LONG** → target = destination strike above |
| Bias < -threshold AND strength > min | **SHORT** → target = destination strike below |
| |Bias| < threshold OR strength too low | **FLAT** → no trade |

Additional filter: **asymmetry ratio** must exceed threshold (e.g., dominant side must be 1.3x the weak side).

### Step 5: VWAP Confirmation

VWAP does NOT determine direction. It determines **trade quality**:

| GEX Direction | Price vs VWAP | Confidence | Size |
|---------------|---------------|------------|------|
| LONG | Above VWAP | HIGH | 100% |
| LONG | Below VWAP | CONFLICTING | 50% (or skip) |
| SHORT | Below VWAP | HIGH | 100% |
| SHORT | Above VWAP | CONFLICTING | 50% (or skip) |

### Step 6: Entry

Enter when all conditions align:
- GEX bias is clear (above threshold)
- Signal strength is sufficient
- Destination exists and is on the correct side
- VWAP doesn't conflict (or accept reduced size)

Apply slippage to entry price.

### Step 7: Stop Loss (Three Layers)

**Layer 1 — Structural GEX Stop:**
Find the nearest meaningful GEX level on the OPPOSING side. Place stop slightly beyond it.

*Logic: "If price breaks the opposing GEX structure, my thesis is probably wrong."*

**Layer 2 — ATR Safety Stop:**
Enforce minimum distance (1×ATR) and maximum distance (3×ATR). Prevents:
- Too tight: getting stopped on noise
- Too wide: taking catastrophic loss

**Layer 3 — Thesis Invalidation Stop:**
Recalculate GEX signal at every bar. If the bias has FLIPPED to the opposite direction:
- Exit immediately
- Potentially reverse

*This means the system doesn't wait for a price stop to acknowledge that its informational edge disappeared.*

### Step 8: Exit / Target

Exit when:
1. Price reaches the destination strike (target)
2. Stop is hit (any of the three layers)
3. GEX landscape flips (thesis invalidation)
4. Signal reverses (new signal contradicts position)
5. Max hold time exceeded
6. Session end

### Step 9: Potential Reversal

When the target is reached:
1. Recompute the full GEX profile from the new current price
2. If the imbalance has flipped (now heavy below), enter SHORT
3. Strategy becomes a **GEX oscillation / rotation** between gravity points

---

## 3. Anti-Leak Design

### Critical Rules

1. **Temporal integrity**: At bar[t], only use data that existed at time t
2. **OI timing**: End-of-day OI can only be used AFTER the close
3. **No future profiles**: GEX must be computed from chain snapshots timestamped ≤ t
4. **VWAP is cumulative**: computed incrementally from session open
5. **ATR uses only past data**: standard trailing window
6. **Dynamic targets are valid**: updating a target from NEW information available at t+1 is allowed; using t+1 info to pretend you knew it at t is NOT

### What This Means for Backtesting

- You NEED historical option chain snapshots (timestamped OI, gamma, IV)
- A simple OHLCV backtest of the underlying CANNOT recreate non-leaking GEX signals
- If you only have EOD OI: use it only on the next trading day's signals
- If you have intraday snapshots: great, but verify timestamps

---

## 4. Parameters (Walk-Forward Optimizable)

| Parameter | Description | Suggested Range |
|-----------|-------------|-----------------|
| `distance_decay_power` | How quickly distant strikes lose influence | [0.5, 2.0] |
| `min_bias_threshold` | Minimum bias to generate a signal | [0.08, 0.25] |
| `min_strength_threshold` | Minimum signal strength | [0.10, 0.30] |
| `asymmetry_ratio_threshold` | Required dominance ratio | [1.1, 2.0] |
| `atr_multiplier_min` | Minimum stop distance (ATR units) | [0.5, 1.5] |
| `atr_multiplier_max` | Maximum stop distance (ATR units) | [2.0, 4.0] |
| `structural_buffer_pct` | Buffer beyond GEX stop level | [0.001, 0.005] |
| `max_risk_pct` | Hard max risk per trade | [0.01, 0.04] |
| `conflict_reduction` | Size reduction on VWAP conflict | [0.0, 0.7] |
| `strike_range_pct` | Which strikes to include | [0.05, 0.15] |
| `max_hold_bars` | Maximum position duration | [10, 100] |
| `gex_recalc_frequency` | How often to recompute signal | [1, 10] |

---

## 5. Testing Protocol

### Phase 1: Signal Quality

Before optimizing entries/exits, test whether the core hypothesis holds:

> **Does weighted GEX imbalance around spot have statistically significant predictive power for the next price move?**

Test:
- Forward return (1-bar, 5-bar, 10-bar) conditioned on GEX bias sign
- Hit rate: does price reach the destination strike within N bars?
- Compare to random: is the signal better than coin-flip?

### Phase 2: Three Version Comparison

| Version | Description |
|---------|-------------|
| V1 - GEX Only | Signal + destination + structural stop |
| V2 - GEX + VWAP | Add VWAP confirmation filter |
| V3 - GEX + VWAP + Dynamic | Add thesis invalidation + reversal |

Compare:
- Profit factor
- Win rate
- Expectancy
- Max drawdown
- Number of trades (fewer trades is fine if quality improves)
- Long vs short performance
- Performance by time of day
- Performance in trending vs sideways markets

### Phase 3: Walk-Forward Optimization

- Train window: N bars (e.g., 1000 bars / ~2 weeks of 5-min data)
- Test window: M bars (e.g., 200 bars)
- Step: S bars (e.g., 100 bars)
- Optimize on train, evaluate on test, roll forward
- Report ONLY out-of-sample results

### Phase 4: Statistical Significance

- Monte Carlo permutation test: shuffle signal labels, compare to actual
- Bootstrap confidence intervals on key metrics
- Minimum 100+ trades for statistical reliability
- Account for multiple testing if comparing many parameter sets

---

## 6. Key Insight: Why This Is Different

**Standard GEX approach:**
> "Positive aggregate GEX = market is stable. Negative = market is volatile."

**Your approach:**
> "Where are the GEX concentrations relative to me? Which direction has more gravitational pull? Travel toward it."

This is more specific, more actionable, and more testable. It generates:
- A **direction** (which side is heavier)
- A **destination** (where exactly to target)
- A **confidence** (how asymmetric is the pull)
- A **stop** (where is the opposing structure)
- A **reversal condition** (when does the landscape flip)

---

## 7. Important Caveats

1. **Dealer position assumption**: We assume dealers are net short options. This is generally true for liquid names but not always.

2. **OI ≠ dealer position**: Open interest tells you total positions, not who holds what. The call-positive/put-negative convention is an approximation.

3. **Liquidity matters**: GEX is more reliable for liquid index complexes (SPX, NIFTY) than thinly-traded individual names.

4. **GEX is derivative**: It's computed from OI and gamma, which themselves have measurement issues.

5. **Intraday OI changes**: If using snapshot data, OI can change during the day (new positions opened/closed). The GEX profile at 10:00 may differ from 14:00.

6. **This is NOT a guaranteed edge**: The hypothesis needs empirical validation. The framework here is designed to test it rigorously.

---

## 8. Data Requirements

### Minimum Viable:
- Historical option chain snapshots (strike, type, OI, gamma, expiration)
- Underlying OHLCV at your trading timeframe (5-min recommended)
- Timestamps on all data

### Ideal:
- Intraday option chain snapshots (every 5-15 minutes)
- Multiple expiries simultaneously
- Volume data for the underlying
- Bid-ask spreads for realistic slippage

### Sources (examples):
- **US markets**: CBOE data, OptionMetrics, Polygon.io
- **Indian markets (NIFTY)**: NSE option chain data, Sensibull
- **Generic**: Any provider with historical OI + greeks snapshots

---

## 9. File Structure

```
gex_gravity_strategy/
├── __init__.py
├── STRATEGY.md              ← This file
├── requirements.txt
├── core/
│   ├── __init__.py
│   ├── gex_profile.py      ← GEX calculation engine
│   ├── signal.py           ← Weighted imbalance + destination
│   ├── stops.py            ← Three-layer stop system
│   └── vwap.py             ← VWAP confirmation filter
├── backtest/
│   ├── __init__.py
│   ├── engine.py           ← Event-driven backtest + walk-forward
│   ├── metrics.py          ← Performance analytics
│   └── trade.py            ← Trade recording
├── utils/
│   ├── __init__.py
│   └── synthetic_data.py   ← Test data generators
├── tests/
│   ├── __init__.py
│   └── test_core.py        ← Unit tests
└── examples/
    ├── __init__.py
    └── demo_full_strategy.py ← End-to-end demo
```
