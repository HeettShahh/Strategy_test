# Data Sources Guide — What You Need and Where to Get It

## What the Strategy Needs (Exactly)

The GEX Gravity strategy requires **two datasets** per symbol:

### Dataset 1: OHLCV Bars (underlying price)

| Field | Required | Used For |
|---|---|---|
| `timestamp` | Yes | Time alignment |
| `open` | Yes | Intrabar reference |
| `high` | Yes | ATR calculation |
| `low` | Yes | ATR calculation |
| `close` | Yes | Signal generation, VWAP |
| `volume` | Yes | VWAP calculation |

**This is easy to get for free.** yfinance provides unlimited historical OHLCV at 1m/5m/15m/1d intervals.

### Dataset 2: Option Chain Snapshots

| Field | Required | Used For | Free Source |
|---|---|---|---|
| `timestamp` | Yes | Anti-leak boundary | Any |
| `strike` | Yes | GEX profile | Any |
| `expiry_date` | Yes | DTE filtering | Any |
| `option_type` | Yes | Call/put separation | Any |
| `open_interest` | Yes | GEX calculation | yfinance, Tradier |
| `gamma` | Yes | GEX calculation | **Computed from IV** |
| `implied_volatility` | Needed to compute gamma | Greeks computation | yfinance |
| `contract_multiplier` | Yes (default 100) | GEX scaling | Standard for US options |

**The critical insight:** No free source provides `gamma` directly. But yfinance provides `impliedVolatility`, and gamma can be computed from IV + spot + strike + DTE using Black-Scholes. The `data_collector.py` module does this automatically.

---

## The Free Stack (Recommended Starting Point)

### Option A: yfinance Only — $0/month

**What you get:**
- Unlimited OHLCV bars (1m/5m/15m/1d, up to 60 days of intraday)
- Live option chains with OI, IV, volume, bid/ask
- All US equity and ETF options
- No API key required

**What you DON'T get:**
- Greeks (we compute them ourselves)
- Historical option chains (snapshot-only — you must collect daily)

**Setup:**
```bash
pip install yfinance
python examples/collect_data.py TSLA SPY AAPL
```

**Daily automation (cron):**
```bash
# Run at 4:30 PM ET, Monday-Friday
30 16 * * 1-5 cd /path/to/project && python3 examples/collect_data.py TSLA SPY AAPL NVDA QQQ >> data/collection.log 2>&1
```

**Timeline to useful data:** 2-4 weeks of daily collection gives you enough for initial backtesting. 3+ months gives you solid walk-forward material.

### Option B: yfinance + Tradier Sandbox — $0/month

**Advantage:** Tradier provides Greeks directly (gamma, delta, theta, vega), better rate limits (120 req/min), and more reliable data than yfinance.

**Setup:**
1. Sign up at https://developer.tradier.com (free, no credit card)
2. Get your sandbox API token
3. Run:

```bash
export TRADIER_API_TOKEN=your_token_here
python examples/collect_data.py TSLA SPY --source tradier
```

**Limitation:** Sandbox data is 15-minute delayed. No historical data.

---

## The Budget Stack ($29-40/month)

If you want historical data without waiting weeks to collect it yourself:

### Option C: ThetaData Value — $40/month

**Best value for historical option chain data.**

- 4 years of 1-minute historical options data (OI + OHLC per contract)
- Open Interest endpoint included
- US stocks + index options
- No Greeks on this tier (compute yourself, same as yfinance)
- Real-time access

**What to download:**
```
# EOD option chain snapshots with OI for every trading day
# Available back to 2021-01-01
GET /v2/bulk_hist/option/ohlc?root=TSLA&exp=0&start_date=20240101&end_date=20240630&ivl=0
```

**Upgrade to Standard ($80/mo) for:** Greeks, IV, tick-level data, 8 years history.

Website: https://thetadata.net

### Option D: Massive (Polygon.io) Starter — $29/month

- 2 years of historical options data
- 15-minute delayed data
- Minute-level aggregates
- No Greeks or IV on this tier

**Upgrade to Advanced ($199/mo) for:** Real-time Greeks, IV, daily OI, 5+ years history.

Website: https://massive.com (formerly polygon.io)

### Option E: EODHD — ~$20/month

- 2.5 years of EOD historical options data (since Q4 2023)
- All 5 Greeks included (delta, gamma, theta, vega, rho)
- Implied volatility included
- 6,600+ US stocks
- 42+ data fields per contract

**Best if:** You want Greeks pre-computed and don't need intraday granularity.

Website: https://eodhd.com

---

## The Premium Stack (Best Data Quality)

### Option F: FlashAlpha — from $0 (limited) to $1,299/month (Alpha)

**The only source that provides pre-computed historical GEX.**

- Free tier: Live single-expiry GEX, exposure levels, basic Greeks
- Growth ($239/mo): Full-chain GEX, 0DTE analytics, options chain, max pain
- Alpha ($1,299/mo): **Historical API** — replay any minute since 2018, per-strike GEX, VRP, full chain, no-lookahead guarantee

**If money is no object:** FlashAlpha Alpha tier gives you exactly what the strategy needs (historical per-strike GEX) without building anything yourself.

**Free tier is still useful for:** Live signals, validating your own GEX computation against theirs.

Website: https://flashalpha.com

### Option G: Czar28 — from $0 (1000 requests/month)

- EOD quotes, intraday ticks, full chain snapshots
- Clean REST API designed for AI agents
- No Greeks (compute yourself)
- Good for supplementing other sources

Website: https://czar28.com

---

## The "Piece It Together" Approach (Most Practical for Free)

Here's the exact setup I recommend if you want to spend $0:

### Phase 1: Start Collecting Today (Day 0)

```bash
pip install yfinance numpy pandas

# Collect your first snapshot
python examples/collect_data.py TSLA SPY AAPL NVDA QQQ
```

### Phase 2: Automate Daily Collection (Day 1)

Set up a cron job or scheduled task:

```bash
# Linux/Mac crontab
30 16 * * 1-5 cd /path/to/project && python3 examples/collect_data.py TSLA SPY AAPL NVDA QQQ IWM META MSFT AMZN GOOG >> data/collection.log 2>&1
```

**Windows Task Scheduler:** Create a task that runs `python examples/collect_data.py TSLA SPY` at 4:30 PM ET on weekdays.

### Phase 3: First Backtest (Day 10-14)

After 2 weeks of daily collection, you have enough data to run a preliminary backtest:

```python
from gex_gravity.data_collector import DailySnapshotManager
from gex_gravity.backtest import BacktestEngine
from gex_gravity.strategy import StrategyConfig

manager = DailySnapshotManager("./data")
bars = manager.load_ohlcv("TSLA", "5m")
provider = manager.to_option_provider("TSLA")

engine = BacktestEngine(bars, provider, "TSLA", StrategyConfig())
result = engine.run()
print(result.performance)
```

### Phase 4: Serious Backtesting (Day 30-60+)

With 1-2 months of data, you can do walk-forward optimization. For deeper history, subscribe to ThetaData Value ($40/mo) for 1 month, download 4 years of data, cancel. That gives you a permanent historical dataset to supplement your daily collection going forward.

---

## Data Quality Comparison Table

| Source | Price | OHLCV | OI | IV | Greeks | Historical Options | GEX Pre-computed |
|---|---|---|---|---|---|---|---|
| **yfinance** | Free | Yes (unlimited) | Yes | Yes | No (compute) | No (collect daily) | No |
| **Tradier Sandbox** | Free | No | Yes | Via greeks param | Basic | No | No |
| **ThetaData Free** | Free | Yes (1yr EOD) | No | No | No | 1yr EOD | No |
| **Czar28 Free** | Free | No | Yes | No | No | 1000 req/mo | No |
| **ThetaData Value** | $40/mo | Yes | Yes | No | No | 4yr 1-min | No |
| **EODHD** | ~$20/mo | Yes | Yes | Yes | Yes | 2.5yr EOD | No |
| **Massive Starter** | $29/mo | Yes | Yes | No | No | 2yr | No |
| **Massive Advanced** | $199/mo | Yes | Yes | Yes | Yes | 5yr+ | No |
| **FlashAlpha Free** | Free | No | No | No | Yes | No | Single-expiry |
| **FlashAlpha Alpha** | $1,299/mo | Yes | Yes | Yes | Yes | Since 2018 (1-min) | Full per-strike |

---

## FAQ

**Q: Can I use end-of-day OI for an intraday strategy?**

Yes, but with the correct anti-leak treatment. EOD OI from day T is only available after market close on day T. For intraday bars on day T+1, use day T's closing OI. Never use day T's OI for intraday bars on day T itself — that's look-ahead bias. The data collector timestamps everything correctly.

**Q: How accurate is computing gamma from IV myself?**

Very accurate for ATM and near-the-money options. The Black-Scholes gamma formula is deterministic given IV, spot, strike, and DTE. The only error source is the IV itself, which is provided by the exchange/data source. For far OTM options, the accuracy degrades slightly, but those contracts have low GEX impact anyway (small OI and gamma).

**Q: Do I need real-time data?**

Not for backtesting. For live trading, 15-minute delayed data is usually sufficient for the GEX Gravity strategy because GEX profiles change slowly (OI only updates daily, and the main driver is the relative distribution, not absolute values). Real-time OHLCV for entry/exit execution is more important.

**Q: What about NIFTY / Indian options?**

yfinance supports NSE options (`yf.Ticker("NIFTY.NS")`), but the data quality for Indian options is less reliable than US options. For serious NIFTY backtesting, consider:
- NSE's own data portal (limited free access)
- Collecting daily from yfinance over time
- Third-party providers like OptionIVY or Quantsapp

**Q: How much disk space does daily collection need?**

Each daily snapshot per symbol is roughly 50-200 KB (parquet format). Collecting 10 symbols daily for a year uses approximately 500 MB. OHLCV bars at 5-minute intervals for 10 symbols over a year use roughly 200 MB. Total: well under 1 GB per year.
