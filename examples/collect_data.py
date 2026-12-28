"""
Daily data collection script for the GEX Gravity strategy.

Run this once per trading day (after market close) to build your
historical option chain dataset. The more days you collect,
the better your backtest will be.

Usage:
    # Collect TSLA data using yfinance (free, no API key needed)
    python examples/collect_data.py TSLA

    # Collect multiple symbols
    python examples/collect_data.py TSLA SPY AAPL NVDA QQQ

    # Use Tradier as data source (free sandbox API key required)
    TRADIER_API_TOKEN=your_token python examples/collect_data.py TSLA --source tradier

    # Specify custom data directory
    python examples/collect_data.py TSLA --data-dir ./my_data

    # Collect with custom parameters
    python examples/collect_data.py TSLA --max-dte 45 --interval 5m

Automation (cron job for daily collection):
    # Add to crontab -e (runs at 4:30 PM ET Monday-Friday):
    30 16 * * 1-5 cd /path/to/project && python3 examples/collect_data.py TSLA SPY AAPL NVDA >> data/collection.log 2>&1
"""

import sys
import os
import argparse
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gex_gravity.data_collector import collect_daily_snapshot, DailySnapshotManager


def main():
    parser = argparse.ArgumentParser(
        description="Collect daily option chain snapshots for GEX Gravity strategy"
    )
    parser.add_argument(
        "symbols",
        nargs="+",
        help="Ticker symbol(s) to collect (e.g., TSLA SPY AAPL)",
    )
    parser.add_argument(
        "--data-dir",
        default="./data",
        help="Directory to store collected data (default: ./data)",
    )
    parser.add_argument(
        "--source",
        default="yfinance",
        choices=["yfinance", "tradier"],
        help="Data source (default: yfinance)",
    )
    parser.add_argument(
        "--max-dte",
        type=int,
        default=60,
        help="Maximum days to expiration for option chain (default: 60)",
    )
    parser.add_argument(
        "--interval",
        default="5m",
        help="OHLCV bar interval (default: 5m)",
    )
    parser.add_argument(
        "--ohlcv-period",
        default="60d",
        help="OHLCV history period (default: 60d)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    tradier_token = os.environ.get("TRADIER_API_TOKEN")
    if args.source == "tradier" and not tradier_token:
        print("ERROR: Set TRADIER_API_TOKEN environment variable for Tradier source")
        print("Sign up free at: https://developer.tradier.com")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  GEX Gravity — Daily Data Collection")
    print(f"  Source: {args.source}")
    print(f"  Symbols: {', '.join(args.symbols)}")
    print(f"  Data dir: {args.data_dir}")
    print(f"{'='*60}\n")

    results = []
    for symbol in args.symbols:
        print(f"Collecting {symbol}...")
        try:
            result = collect_daily_snapshot(
                symbol=symbol.upper(),
                data_dir=args.data_dir,
                source=args.source,
                tradier_token=tradier_token,
                max_dte=args.max_dte,
                ohlcv_period=args.ohlcv_period,
                ohlcv_interval=args.interval,
            )
            results.append(result)
            print(f"  Contracts: {result['contracts_collected']}")
            print(f"  OHLCV bars: {result['ohlcv_bars']}")
            print(f"  Snapshots: {len(result['snapshot_dates'])} days")
            print(f"  OK\n")
        except Exception as e:
            print(f"  FAILED: {e}\n")
            logging.exception(f"Failed to collect {symbol}")

    print(f"\n{'='*60}")
    print(f"  Collection Summary")
    print(f"{'='*60}")
    for r in results:
        print(f"  {r['symbol']}: {r['contracts_collected']} contracts, "
              f"{r['ohlcv_bars']} bars, {len(r['snapshot_dates'])} snapshots")

    manager = DailySnapshotManager(args.data_dir)
    print(f"\n  Data stored in: {os.path.abspath(args.data_dir)}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
