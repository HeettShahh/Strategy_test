# Dynamic GEX Gravity / GEX Rotation Strategy

A generic, non-leaking options-based directional trading strategy that uses **Gamma Exposure (GEX) profiles** to identify price destinations, **VWAP** as a confirmation filter, and a **three-layer stop loss system**.

## Core Hypothesis

> **Price tends to migrate toward the side of the current price where the weighted GEX concentration is strongest. When price reaches that region and the GEX imbalance flips to the opposite side, the strategy exits and potentially reverses.**

This is a **GEX Gravity / Rotation** strategy — not a simple "positive GEX = buy" system. It treats the GEX distribution as a gravitational landscape and continuously asks: *"Given where I am now, which side has the stronger nearby GEX attraction?"*

## Architecture

```
Option Chain Snapshot → GEX Profile (per-strike net GEX)
                            ↓
                   Distance-Weighted Scoring
                    (nearby levels matter more)
                            ↓
                    GEX Bias = (Upper - Lower) / (Upper + Lower)
                            ↓
                 Direction (+1 LONG, -1 SHORT, 0 FLAT)
                 + Destination (target strike)
                            ↓
                    VWAP Confirmation Filter
                 (confirmed / conflicting / neutral)
                            ↓
                  Three-Layer Stop Loss System
                            ↓
                      Trade Action
              (enter / exit / reverse / hold)
```

## Strategy Components

### 1. GEX Profile Computation (`core.py`)

Computes per-strike dollar GEX from option chain snapshots:

```
Dollar GEX = gamma × OI × contract_multiplier × spot² × 0.01
```

- Calls → positive GEX (dealer short gamma)
- Puts → negative GEX (dealer short gamma)
- Configurable filters: DTE range, OI minimum, moneyness bounds

### 2. GEX Gravity Signal (`signals.py`)

The weighted attraction score for each strike K:

```
w_K = |net_GEX_K| / (1 + (|K - spot| / ATR)^p)
```

- **Upper score U** = sum of w_K for strikes above spot
- **Lower score L** = sum of w_K for strikes below spot
- **GEX Bias** = (U - L) / (U + L) ∈ [-1, +1]
- **Target** = strike with highest w_K on the dominant side

The distance decay parameter `p` controls how much nearby levels dominate distant ones. This prevents a massive GEX wall far away from overriding a strong nearby concentration.

### 3. VWAP Confirmation Filter (`vwap.py`)

VWAP acts as a **trade-quality filter**, not a signal source:

| GEX Direction | Price vs VWAP | Action |
|---|---|---|
| LONG | Above VWAP | **Confirmed** — full position |
| LONG | Below VWAP | **Conflicting** — reduce size or reject |
| SHORT | Below VWAP | **Confirmed** — full position |
| SHORT | Above VWAP | **Conflicting** — reduce size or reject |

Three rejection modes: `"reduce"` (half position), `"reject"` (skip trade), `"ignore"` (no filter).

### 4. Three-Layer Stop Loss System (`stops.py`)

**Layer 1 — Structural GEX Stop:**
Stop is placed just beyond the nearest significant opposing GEX level. If long at $345 and the nearest significant GEX below is $340, the stop goes to $339.32 (340 × 0.998).

**Layer 2 — ATR Safety Stop:**
Prevents absurdly tight stops when GEX levels are very close. Enforces a minimum stop distance of `min_atr_multiple × ATR`.

**Layer 3 — Thesis Invalidation:**
If the GEX profile flips against the trade (bias exceeds threshold on the wrong side), exit immediately — even if price hasn't hit the hard stop. The informational edge has disappeared.

### 5. Dynamic Reversal

When the strategy exits (target reached or thesis invalidated), it recalculates the GEX signal. If the bias has now flipped strongly enough, it reverses into the opposite direction. This creates the **rotation** behavior: price oscillates between GEX gravity points.

## Anti-Leak Guarantees

1. **Timestamped data pipeline**: GEX profiles carry timestamps; the engine only uses profiles with `timestamp <= current_bar`
2. **No forward-fill of future OI**: If using end-of-day OI, it's only available after the close — not during that session
3. **ATR computed from prior bars**: Never includes the current evaluation window
4. **VWAP computed cumulatively**: Standard session-anchored VWAP with no future data
5. **Walk-forward optimization**: Parameters are optimized on training windows and evaluated out-of-sample

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Tesla Walkthrough

```bash
python examples/tesla_example.py
```

Recreates the TSLA scenario from the strategy design:
- At $345, GEX concentration is stronger above ($350 @ $55.5M) → LONG
- Price reaches $350, GEX landscape flips heavier below → REVERSE to SHORT

### Backtest with Synthetic Data

```bash
python examples/run_backtest.py
```

Runs the strategy across three market scenarios (trending, mean-reverting, volatile) with synthetic option chains, and compares three versions:
- V1: Loose GEX filter
- V2: VWAP + GEX regime filter
- V3: VWAP + GEX + tight parameters

### Using with Real Data

```python
from gex_gravity.backtest import BacktestEngine, CSVOptionDataProvider
from gex_gravity.strategy import StrategyConfig

# Load your data
import pandas as pd
bars = pd.read_csv("your_ohlcv.csv", parse_dates=["timestamp"])
option_provider = CSVOptionDataProvider("your_option_chain.csv")

# Configure and run
config = StrategyConfig(
    min_bias_threshold=0.10,
    distance_decay_power=1.5,
    max_risk_pct=0.03,
    vwap_rejection_mode="reduce",
)

engine = BacktestEngine(bars, option_provider, "TSLA", config)
result = engine.run()

print(result.performance)
```

**Required option chain CSV columns:**
`timestamp, strike, expiry_date, option_type, gamma, open_interest`

**Optional columns:**
`contract_multiplier` (default 100), `iv`

## Configuration Reference

| Parameter | Default | Description |
|---|---|---|
| `distance_decay_power` | 1.5 | Exponent for distance weighting (higher = nearby matters more) |
| `min_bias_threshold` | 0.10 | Minimum \|GEX bias\| to generate a signal |
| `max_distance_pct` | 0.10 | Ignore GEX levels beyond 10% from spot |
| `structural_buffer_pct` | 0.002 | Buffer beyond structural GEX stop level |
| `min_atr_multiple` | 1.5 | Minimum stop distance in ATR multiples |
| `max_risk_pct` | 0.03 | Maximum risk per trade (3%) |
| `thesis_invalidation_threshold` | 0.15 | Bias threshold for thesis invalidation exit |
| `reversal_threshold` | 0.15 | Minimum bias flip to trigger reversal |
| `vwap_rejection_mode` | "reduce" | How to handle VWAP conflicts |
| `position_size_on_conflict` | 0.5 | Position size when VWAP conflicts |
| `min_dte` / `max_dte` | 0 / 60 | DTE range for option chain filtering |
| `min_oi` | 10 | Minimum open interest threshold |
| `slippage_pct` | 0.0005 | Slippage per side as fraction of price |
| `commission_per_trade` | 0.0 | Commission per side |

## Walk-Forward Optimization

```python
from gex_gravity.backtest import WalkForwardOptimizer

optimizer = WalkForwardOptimizer(
    bars=bars,
    option_provider=provider,
    symbol="TSLA",
    train_ratio=0.70,
    n_windows=5,
    param_grid={
        "min_bias_threshold": [0.05, 0.10, 0.15, 0.20],
        "distance_decay_power": [1.0, 1.5, 2.0],
        "reversal_threshold": [0.10, 0.15, 0.20],
    },
    objective="profit_factor",
)

results = optimizer.run()
```

## Testing

```bash
python -m pytest tests/ -v
```

29 tests covering:
- Core GEX computation (filters, profiles, gamma-flip detection)
- Signal generation (directional bias, distance decay, reversal detection)
- Stop loss system (structural, ATR safety, max risk, thesis invalidation)
- Full strategy integration (initialization, backtest execution, no-leak verification)

## Important Caveats

1. **GEX is an estimate, not observed data.** Open interest doesn't reveal who is long/short. The call-positive/put-negative convention assumes dealers are net short, which is common but not guaranteed.

2. **Data quality matters enormously.** The strategy requires historically timestamped option chain snapshots (OI, gamma, strikes). A normal OHLCV backtest cannot recreate a genuine GEX signal.

3. **"Generic" means same engine, adaptive inputs** — not "one parameter set works equally well for every asset." Liquid index complexes (SPX, NIFTY, QQQ) have more reliable GEX dynamics than thinly traded names.

4. **The synthetic data backtests show strategy mechanics, not expected real-world performance.** Real option chain data with genuine GEX dynamics is required to validate the core hypothesis.

## Project Structure

```
gex_gravity/
├── __init__.py        # Package exports
├── core.py            # GEX profile computation engine
├── signals.py         # GEX Gravity signal generator
├── vwap.py            # VWAP calculator and confirmation filter
├── stops.py           # Three-layer stop loss system
├── strategy.py        # Full strategy orchestrator
├── backtest.py        # Backtest engine + walk-forward optimizer
└── synthetic.py       # Synthetic data generator for testing

examples/
├── run_backtest.py    # Multi-scenario backtest demo
└── tesla_example.py   # TSLA step-by-step walkthrough

tests/
├── test_core.py       # GEX computation tests
├── test_signals.py    # Signal generation tests
├── test_stops.py      # Stop loss system tests
└── test_strategy.py   # Integration tests
```
