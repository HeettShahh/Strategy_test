"""
Backtest Engine for the GEX Gravity Strategy

Non-leaking design principles:
    1. At bar[t], only data available at time t is used
    2. Option chain snapshots must be timestamped; the engine
       will NOT use a snapshot from a future time
    3. VWAP is computed incrementally (cumulative)
    4. GEX profiles are recalculated only from available data
    5. No parameter optimization is done inside the backtest loop

Walk-Forward Architecture:
    - Train window → optimize parameters
    - Test window → evaluate with fixed parameters
    - Roll forward → repeat
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional, Protocol, Callable
from tqdm import tqdm

from ..core.gex_profile import GEXProfileCalculator, GEXProfile
from ..core.signal import GEXSignalGenerator, GEXSignal, Direction
from ..core.stops import StopLossManager, StopLevel
from ..core.vwap import VWAPFilter, VWAPState, VWAPConfidence
from .trade import Trade, TradeLog, ExitReason
from .metrics import PerformanceMetrics, compute_metrics


class OptionDataProvider(Protocol):
    """
    Protocol for providing option chain data.

    Implementations must return the chain snapshot that was
    ACTUALLY AVAILABLE at the requested timestamp.
    This is the critical anti-leak interface.
    """

    def get_chain_at(self, timestamp: pd.Timestamp, symbol: str) -> Optional[pd.DataFrame]:
        """Return option chain available at this timestamp, or None."""
        ...

    def get_spot_at(self, timestamp: pd.Timestamp, symbol: str) -> Optional[float]:
        """Return spot price at this timestamp."""
        ...


@dataclass
class BacktestConfig:
    """Configuration for the backtest engine."""
    symbol: str
    bar_timeframe: str = "5min"

    # GEX Profile params
    contract_multiplier: float = 100.0
    min_dte: int = 0
    max_dte: int = 45
    min_oi: int = 10
    strike_range_pct: float = 0.10

    # Signal params
    distance_decay_power: float = 1.0
    min_bias_threshold: float = 0.15
    min_strength_threshold: float = 0.20
    asymmetry_ratio_threshold: float = 1.3

    # Stop params
    atr_multiplier_min: float = 1.0
    atr_multiplier_max: float = 3.0
    structural_buffer_pct: float = 0.002
    max_risk_pct: float = 0.03

    # VWAP params
    reclaim_threshold_pct: float = 0.001
    conflict_reduction: float = 0.5

    # Execution params
    slippage_pct: float = 0.0005
    commission_per_trade: float = 0.0
    max_hold_bars: int = 60  # Maximum bars to hold a position
    session_close_bar: Optional[int] = None  # Bar index at which session ends

    # ATR params
    atr_period: int = 14

    # GEX recalculation frequency (every N bars)
    gex_recalc_frequency: int = 1

    # Position sizing
    base_position_size: float = 1.0


@dataclass
class OpenPosition:
    """State of an open position."""
    direction: Direction
    entry_price: float
    entry_time: pd.Timestamp
    entry_bar_idx: int
    target_price: float
    stop: StopLevel
    entry_bias_score: float
    entry_signal: GEXSignal
    vwap_confidence: str
    position_size_mult: float


class BacktestEngine:
    """
    Event-driven backtest engine for the GEX Gravity Strategy.

    Processes bars sequentially, maintaining strict temporal ordering
    to prevent look-ahead bias.
    """

    def __init__(self, config: BacktestConfig):
        self.config = config

        self.gex_calc = GEXProfileCalculator(
            contract_multiplier=config.contract_multiplier,
            min_dte=config.min_dte,
            max_dte=config.max_dte,
            min_oi=config.min_oi,
            strike_range_pct=config.strike_range_pct,
        )

        self.signal_gen = GEXSignalGenerator(
            distance_decay_power=config.distance_decay_power,
            min_bias_threshold=config.min_bias_threshold,
            min_strength_threshold=config.min_strength_threshold,
            asymmetry_ratio_threshold=config.asymmetry_ratio_threshold,
        )

        self.stop_mgr = StopLossManager(
            atr_multiplier_min=config.atr_multiplier_min,
            atr_multiplier_max=config.atr_multiplier_max,
            structural_buffer_pct=config.structural_buffer_pct,
            max_risk_pct=config.max_risk_pct,
        )

        self.vwap_filter = VWAPFilter(
            reclaim_threshold_pct=config.reclaim_threshold_pct,
            conflict_reduction=config.conflict_reduction,
        )

        self.trade_log = TradeLog()
        self.position: Optional[OpenPosition] = None
        self._bar_count = 0
        self._recent_prices: list[float] = []
        self._recent_vwaps: list[float] = []

    def run(
        self,
        bars: pd.DataFrame,
        option_data_provider: Optional[OptionDataProvider] = None,
        gex_profiles: Optional[dict[pd.Timestamp, GEXProfile]] = None,
        show_progress: bool = True,
    ) -> PerformanceMetrics:
        """
        Run the backtest on historical data.

        Parameters
        ----------
        bars : pd.DataFrame
            OHLCV bars with DatetimeIndex. Columns: open, high, low, close, volume
        option_data_provider : OptionDataProvider, optional
            Provider for option chain data. Use this for real historical data.
        gex_profiles : dict, optional
            Pre-computed GEX profiles keyed by timestamp.
            Use this when you've already calculated profiles offline.
            Exactly one of option_data_provider or gex_profiles must be provided.
        show_progress : bool
            Show tqdm progress bar.

        Returns
        -------
        PerformanceMetrics
            Complete strategy performance.
        """
        if option_data_provider is None and gex_profiles is None:
            raise ValueError("Must provide either option_data_provider or gex_profiles")

        self.trade_log = TradeLog()
        self.position = None
        self._bar_count = 0
        self._recent_prices = []
        self._recent_vwaps = []

        vwap_series = self.vwap_filter.compute_vwap(bars)
        atr_series = self._compute_atr(bars)

        iterator = tqdm(range(len(bars)), desc="Backtesting") if show_progress else range(len(bars))

        for i in iterator:
            bar = bars.iloc[i]
            timestamp = bars.index[i]
            price = bar["close"]
            vwap = vwap_series.iloc[i]
            atr = atr_series.iloc[i] if i >= self.config.atr_period else price * 0.01

            self._recent_prices.append(price)
            self._recent_vwaps.append(vwap)
            if len(self._recent_prices) > 20:
                self._recent_prices = self._recent_prices[-20:]
                self._recent_vwaps = self._recent_vwaps[-20:]

            profile = None
            if gex_profiles and timestamp in gex_profiles:
                profile = gex_profiles[timestamp]
            elif option_data_provider:
                chain = option_data_provider.get_chain_at(timestamp, self.config.symbol)
                if chain is not None:
                    profile = self.gex_calc.compute_profile(
                        chain, price, timestamp
                    )

            if profile is None and self._bar_count % self.config.gex_recalc_frequency != 0:
                self._bar_count += 1
                continue

            if profile is None:
                self._bar_count += 1
                continue

            signal = self.signal_gen.generate_signal(profile, atr)

            if self.position is not None:
                self._manage_position(
                    i, timestamp, bar, price, signal, atr, vwap
                )

            if self.position is None:
                self._evaluate_entry(
                    i, timestamp, price, signal, profile, atr, vwap
                )

            self._bar_count += 1

        if self.position is not None:
            self._close_position(
                len(bars) - 1,
                bars.index[-1],
                bars.iloc[-1]["close"],
                ExitReason.SESSION_END,
                0.0,
            )

        return compute_metrics(self.trade_log)

    def _evaluate_entry(
        self,
        bar_idx: int,
        timestamp: pd.Timestamp,
        price: float,
        signal: GEXSignal,
        profile: GEXProfile,
        atr: float,
        vwap: float,
    ):
        """Evaluate whether to enter a new position."""
        if signal.direction == Direction.FLAT:
            return

        vwap_state = self.vwap_filter.evaluate(
            current_price=price,
            vwap_value=vwap,
            gex_direction=signal.direction,
            recent_prices=self._recent_prices[-5:],
            recent_vwaps=self._recent_vwaps[-5:],
        )

        if vwap_state.position_size_multiplier == 0.0:
            return

        stop = self.stop_mgr.compute_stop(
            entry_price=price,
            direction=signal.direction,
            profile=profile,
            atr=atr,
        )

        target = signal.destination_strike
        if target is None:
            return

        if signal.direction == Direction.LONG and target <= price:
            return
        if signal.direction == Direction.SHORT and target >= price:
            return

        entry_price = price
        if signal.direction == Direction.LONG:
            entry_price += price * self.config.slippage_pct
        else:
            entry_price -= price * self.config.slippage_pct

        self.position = OpenPosition(
            direction=signal.direction,
            entry_price=entry_price,
            entry_time=timestamp,
            entry_bar_idx=bar_idx,
            target_price=target,
            stop=stop,
            entry_bias_score=signal.bias_score,
            entry_signal=signal,
            vwap_confidence=vwap_state.confidence.value,
            position_size_mult=vwap_state.position_size_multiplier,
        )

    def _manage_position(
        self,
        bar_idx: int,
        timestamp: pd.Timestamp,
        bar: pd.Series,
        price: float,
        signal: GEXSignal,
        atr: float,
        vwap: float,
    ):
        """Manage an open position: check stops, targets, invalidation."""
        pos = self.position
        high = bar["high"]
        low = bar["low"]

        # Check max hold time
        bars_held = bar_idx - pos.entry_bar_idx
        if bars_held >= self.config.max_hold_bars:
            self._close_position(bar_idx, timestamp, price, ExitReason.MAX_HOLD_TIME, signal.bias_score)
            return

        # Check session close
        if self.config.session_close_bar and bar_idx >= self.config.session_close_bar:
            self._close_position(bar_idx, timestamp, price, ExitReason.SESSION_END, signal.bias_score)
            return

        # Check stop hit (using high/low for intrabar)
        if pos.direction == Direction.LONG:
            if low <= pos.stop.effective_stop:
                exit_price = pos.stop.effective_stop
                self._close_position(bar_idx, timestamp, exit_price, ExitReason.STOP_HIT, signal.bias_score)
                return
        elif pos.direction == Direction.SHORT:
            if high >= pos.stop.effective_stop:
                exit_price = pos.stop.effective_stop
                self._close_position(bar_idx, timestamp, exit_price, ExitReason.STOP_HIT, signal.bias_score)
                return

        # Check target reached
        if pos.direction == Direction.LONG:
            if high >= pos.target_price:
                self._close_position(bar_idx, timestamp, pos.target_price, ExitReason.TARGET_REACHED, signal.bias_score)
                return
        elif pos.direction == Direction.SHORT:
            if low <= pos.target_price:
                self._close_position(bar_idx, timestamp, pos.target_price, ExitReason.TARGET_REACHED, signal.bias_score)
                return

        # Check thesis invalidation (Layer 3)
        should_exit, reason = self.stop_mgr.should_exit_thesis_invalidation(
            current_signal=signal,
            trade_direction=pos.direction,
            entry_bias_score=pos.entry_bias_score,
        )
        if should_exit:
            self._close_position(bar_idx, timestamp, price, ExitReason.THESIS_INVALIDATED, signal.bias_score)
            return

        # Check signal reversal (optional: more aggressive exit)
        if signal.direction != Direction.FLAT and signal.direction != pos.direction:
            if signal.signal_strength > self.config.min_strength_threshold:
                self._close_position(bar_idx, timestamp, price, ExitReason.SIGNAL_REVERSAL, signal.bias_score)
                return

    def _close_position(
        self,
        bar_idx: int,
        timestamp: pd.Timestamp,
        exit_price: float,
        reason: ExitReason,
        exit_bias: float,
    ):
        """Close the current position and record the trade."""
        pos = self.position
        if pos is None:
            return

        if pos.direction == Direction.LONG:
            exit_price -= exit_price * self.config.slippage_pct
        else:
            exit_price += exit_price * self.config.slippage_pct

        if pos.direction == Direction.LONG:
            pnl = (exit_price - pos.entry_price) * pos.position_size_mult
        else:
            pnl = (pos.entry_price - exit_price) * pos.position_size_mult

        pnl -= self.config.commission_per_trade
        pnl_pct = pnl / pos.entry_price if pos.entry_price != 0 else 0

        trade = Trade(
            entry_time=pos.entry_time,
            exit_time=timestamp,
            direction=pos.direction,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            target_price=pos.target_price,
            stop_price=pos.stop.effective_stop,
            pnl=pnl,
            pnl_pct=pnl_pct,
            exit_reason=reason,
            hold_bars=bar_idx - pos.entry_bar_idx,
            entry_bias_score=pos.entry_bias_score,
            exit_bias_score=exit_bias,
            vwap_confidence=pos.vwap_confidence,
            position_size_mult=pos.position_size_mult,
        )

        self.trade_log.add(trade)
        self.position = None

    def _compute_atr(self, bars: pd.DataFrame) -> pd.Series:
        """Compute ATR from OHLCV bars."""
        high = bars["high"]
        low = bars["low"]
        close = bars["close"]

        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        atr = tr.rolling(window=self.config.atr_period, min_periods=1).mean()
        return atr


class WalkForwardEngine:
    """
    Walk-forward optimization framework.

    Splits data into rolling train/test windows to prevent overfitting.
    Parameters are optimized on the train window and evaluated on the test window.
    """

    def __init__(
        self,
        train_bars: int,
        test_bars: int,
        step_bars: int,
        param_grid: dict[str, list],
        optimization_metric: str = "profit_factor",
    ):
        """
        Parameters
        ----------
        train_bars : int
            Number of bars in each training window.
        test_bars : int
            Number of bars in each test window.
        step_bars : int
            How many bars to step forward each iteration.
        param_grid : dict
            Parameters to optimize. Keys are BacktestConfig field names,
            values are lists of candidates.
        optimization_metric : str
            Which metric to optimize on (from PerformanceMetrics fields).
        """
        self.train_bars = train_bars
        self.test_bars = test_bars
        self.step_bars = step_bars
        self.param_grid = param_grid
        self.optimization_metric = optimization_metric

    def run(
        self,
        bars: pd.DataFrame,
        base_config: BacktestConfig,
        gex_profiles: Optional[dict[pd.Timestamp, GEXProfile]] = None,
        option_data_provider: Optional[OptionDataProvider] = None,
    ) -> tuple[list[PerformanceMetrics], list[BacktestConfig]]:
        """
        Run walk-forward optimization.

        Returns
        -------
        tuple
            (list of out-of-sample metrics, list of best configs per window)
        """
        total_bars = len(bars)
        results = []
        best_configs = []

        start = 0
        while start + self.train_bars + self.test_bars <= total_bars:
            train_end = start + self.train_bars
            test_end = train_end + self.test_bars

            train_data = bars.iloc[start:train_end]
            test_data = bars.iloc[train_end:test_end]

            train_profiles = self._slice_profiles(
                gex_profiles, train_data.index
            ) if gex_profiles else None
            test_profiles = self._slice_profiles(
                gex_profiles, test_data.index
            ) if gex_profiles else None

            best_config = self._optimize_on_train(
                train_data, base_config, train_profiles, option_data_provider
            )
            best_configs.append(best_config)

            engine = BacktestEngine(best_config)
            oos_metrics = engine.run(
                test_data,
                option_data_provider=option_data_provider,
                gex_profiles=test_profiles,
                show_progress=False,
            )
            results.append(oos_metrics)

            start += self.step_bars

        return results, best_configs

    def _optimize_on_train(
        self,
        train_data: pd.DataFrame,
        base_config: BacktestConfig,
        profiles: Optional[dict],
        provider: Optional[OptionDataProvider],
    ) -> BacktestConfig:
        """Find best parameters on training data."""
        import itertools

        keys = list(self.param_grid.keys())
        values = list(self.param_grid.values())
        combinations = list(itertools.product(*values))

        best_metric = -np.inf
        best_config = base_config

        for combo in combinations:
            config = BacktestConfig(
                symbol=base_config.symbol,
                **{k: v for k, v in zip(keys, combo)
                   if k != "symbol"},
            )
            for k, v in zip(keys, combo):
                setattr(config, k, v)

            engine = BacktestEngine(config)
            metrics = engine.run(
                train_data,
                option_data_provider=provider,
                gex_profiles=profiles,
                show_progress=False,
            )

            metric_val = getattr(metrics, self.optimization_metric, 0)
            if isinstance(metric_val, float) and np.isinf(metric_val):
                metric_val = 0

            if metric_val > best_metric:
                best_metric = metric_val
                best_config = config

        return best_config

    def _slice_profiles(
        self,
        profiles: dict[pd.Timestamp, GEXProfile],
        index: pd.DatetimeIndex,
    ) -> dict[pd.Timestamp, GEXProfile]:
        """Get profiles within the given time range."""
        start = index[0]
        end = index[-1]
        return {
            ts: p for ts, p in profiles.items()
            if start <= ts <= end
        }
