"""
GEX Gravity Strategy — the complete orchestrator.

Combines GEX signal generation, VWAP confirmation, and three-layer
stop management into a single strategy interface suitable for both
live trading and backtesting.

The strategy is generic: it accepts any underlying's data through
a standardized interface and does not hardcode any ticker or market.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Dict, Any

import numpy as np
import pandas as pd

from gex_gravity.core import GEXProfile, OptionRecord, compute_gex_per_strike
from gex_gravity.signals import GEXGravitySignal, SignalResult, Direction
from gex_gravity.stops import StopManager, StopResult, StopReason
from gex_gravity.vwap import VWAP, VWAPConfirmation


class TradeAction(Enum):
    ENTER_LONG = "enter_long"
    ENTER_SHORT = "enter_short"
    EXIT = "exit"
    REVERSE_LONG = "reverse_long"
    REVERSE_SHORT = "reverse_short"
    HOLD = "hold"
    NO_TRADE = "no_trade"


@dataclass
class Position:
    direction: Direction
    entry_price: float
    entry_time: pd.Timestamp
    stop_price: float
    target_price: Optional[float]
    signal_at_entry: SignalResult
    size: float = 1.0


@dataclass
class TradeRecord:
    """Completed trade record for performance analysis."""

    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    direction: Direction
    entry_price: float
    exit_price: float
    stop_price: float
    target_price: Optional[float]
    pnl: float
    pnl_pct: float
    exit_reason: StopReason
    gex_bias_at_entry: float
    vwap_confirmation: VWAPConfirmation
    bars_held: int


@dataclass
class StrategyConfig:
    """All tunable parameters in one place for walk-forward optimization."""

    distance_decay_power: float = 1.5
    min_bias_threshold: float = 0.10
    max_distance_pct: float = 0.10
    structural_buffer_pct: float = 0.002
    min_atr_multiple: float = 1.5
    max_risk_pct: float = 0.03
    thesis_invalidation_threshold: float = 0.15
    gex_significance_pct: float = 0.20
    reversal_threshold: float = 0.15
    vwap_band_multiplier: float = 1.5
    vwap_reclaim_tolerance: float = 0.001
    vwap_rejection_mode: str = "reduce"  # "reduce", "reject", "ignore"
    position_size_on_conflict: float = 0.5
    min_dte: int = 0
    max_dte: int = 60
    min_oi: int = 10
    moneyness_range: tuple = (0.80, 1.20)
    atr_period: int = 14
    slippage_pct: float = 0.0005
    commission_per_trade: float = 0.0


class GEXGravityStrategy:
    """
    Main strategy class orchestrating signal → filter → stop → action.

    Designed to be called bar-by-bar from a backtester or live engine.
    All state is maintained internally and can be serialized.
    """

    def __init__(self, config: Optional[StrategyConfig] = None):
        self.config = config or StrategyConfig()
        self.position: Optional[Position] = None
        self.trades: List[TradeRecord] = []
        self._bar_count = 0
        self._bars_in_trade = 0

        self._vwap_calculator = VWAP(
            band_multiplier=self.config.vwap_band_multiplier,
        )

        self._atr: Optional[float] = None
        self._signal_engine: Optional[GEXGravitySignal] = None
        self._stop_manager: Optional[StopManager] = None

    def initialize_atr(self, bars: pd.DataFrame) -> float:
        """
        Compute ATR from historical bars before strategy starts.
        Must be called before processing any signals.
        """
        high = bars["high"].values
        low = bars["low"].values
        close = bars["close"].values

        tr = np.maximum(
            high[1:] - low[1:],
            np.maximum(
                np.abs(high[1:] - close[:-1]),
                np.abs(low[1:] - close[:-1]),
            ),
        )
        self._atr = float(np.mean(tr[-self.config.atr_period :]))

        self._signal_engine = GEXGravitySignal(
            atr=self._atr,
            distance_decay_power=self.config.distance_decay_power,
            min_bias_threshold=self.config.min_bias_threshold,
            max_distance_pct=self.config.max_distance_pct,
        )
        self._stop_manager = StopManager(
            atr=self._atr,
            structural_buffer_pct=self.config.structural_buffer_pct,
            min_atr_multiple=self.config.min_atr_multiple,
            max_risk_pct=self.config.max_risk_pct,
            thesis_invalidation_threshold=self.config.thesis_invalidation_threshold,
            gex_significance_pct=self.config.gex_significance_pct,
        )
        return self._atr

    def update_atr(self, bars: pd.DataFrame) -> float:
        """Recalculate ATR from latest bars (rolling update)."""
        return self.initialize_atr(bars)

    def on_bar(
        self,
        timestamp: pd.Timestamp,
        price: float,
        vwap: float,
        vwap_upper: float,
        vwap_lower: float,
        gex_profile: GEXProfile,
    ) -> TradeAction:
        """
        Process a single bar. Returns the action to take.

        This is the main entry point called by the backtester on each bar.
        All anti-leak guarantees depend on the caller providing only
        information genuinely available at *timestamp*.
        """
        if self._signal_engine is None or self._stop_manager is None:
            raise RuntimeError("Call initialize_atr() before on_bar()")

        self._bar_count += 1
        signal = self._signal_engine.compute(gex_profile)

        if self.position is not None:
            return self._manage_open_position(
                timestamp, price, vwap, vwap_upper, vwap_lower, signal, gex_profile
            )
        else:
            return self._evaluate_entry(
                timestamp, price, vwap, vwap_upper, vwap_lower, signal, gex_profile
            )

    def _evaluate_entry(
        self,
        timestamp: pd.Timestamp,
        price: float,
        vwap: float,
        vwap_upper: float,
        vwap_lower: float,
        signal: SignalResult,
        profile: GEXProfile,
    ) -> TradeAction:
        """Decide whether to enter a new position."""
        if signal.direction == Direction.FLAT:
            return TradeAction.NO_TRADE

        direction_int = signal.direction.value
        vwap_conf = self._vwap_calculator.confirm_direction(
            direction_int, price, vwap, vwap_upper, vwap_lower,
            reclaim_tolerance=self.config.vwap_reclaim_tolerance,
        )

        if vwap_conf == VWAPConfirmation.CONFLICTING:
            if self.config.vwap_rejection_mode == "reject":
                return TradeAction.NO_TRADE
            size = self.config.position_size_on_conflict
        else:
            size = 1.0

        stop = self._stop_manager.compute_stop(signal.direction, price, profile)

        self.position = Position(
            direction=signal.direction,
            entry_price=price,
            entry_time=timestamp,
            stop_price=stop,
            target_price=signal.target_strike,
            signal_at_entry=signal,
            size=size,
        )
        self._bars_in_trade = 0

        if signal.direction == Direction.LONG:
            return TradeAction.ENTER_LONG
        return TradeAction.ENTER_SHORT

    def _manage_open_position(
        self,
        timestamp: pd.Timestamp,
        price: float,
        vwap: float,
        vwap_upper: float,
        vwap_lower: float,
        signal: SignalResult,
        profile: GEXProfile,
    ) -> TradeAction:
        """Manage an existing position: check stops, target, reversal."""
        assert self.position is not None
        self._bars_in_trade += 1
        pos = self.position

        stop_result = self._stop_manager.check_stop(
            pos.direction, pos.entry_price, price, pos.stop_price, signal
        )
        if stop_result.triggered:
            self._close_position(timestamp, price, stop_result.reason)
            if stop_result.reason == StopReason.THESIS_INVALIDATION:
                if self._signal_engine.should_reverse(
                    pos.direction, signal, reversal_threshold=self.config.reversal_threshold
                ):
                    reverse_action = self._evaluate_entry(
                        timestamp, price, vwap, vwap_upper, vwap_lower, signal, profile
                    )
                    if reverse_action in (TradeAction.ENTER_LONG, TradeAction.ENTER_SHORT):
                        return (
                            TradeAction.REVERSE_LONG
                            if reverse_action == TradeAction.ENTER_LONG
                            else TradeAction.REVERSE_SHORT
                        )
            return TradeAction.EXIT

        if pos.target_price is not None:
            if pos.direction == Direction.LONG and price >= pos.target_price:
                self._close_position(timestamp, price, StopReason.TARGET_REACHED)
                reverse_signal = self._signal_engine.compute(profile)
                if self._signal_engine.should_reverse(
                    pos.direction, reverse_signal,
                    reversal_threshold=self.config.reversal_threshold,
                ):
                    reverse_action = self._evaluate_entry(
                        timestamp, price, vwap, vwap_upper, vwap_lower,
                        reverse_signal, profile,
                    )
                    if reverse_action == TradeAction.ENTER_SHORT:
                        return TradeAction.REVERSE_SHORT
                return TradeAction.EXIT

            if pos.direction == Direction.SHORT and price <= pos.target_price:
                self._close_position(timestamp, price, StopReason.TARGET_REACHED)
                reverse_signal = self._signal_engine.compute(profile)
                if self._signal_engine.should_reverse(
                    pos.direction, reverse_signal,
                    reversal_threshold=self.config.reversal_threshold,
                ):
                    reverse_action = self._evaluate_entry(
                        timestamp, price, vwap, vwap_upper, vwap_lower,
                        reverse_signal, profile,
                    )
                    if reverse_action == TradeAction.ENTER_LONG:
                        return TradeAction.REVERSE_LONG
                return TradeAction.EXIT

        if signal.target_strike is not None and signal.target_strike != pos.target_price:
            if signal.direction == pos.direction:
                pos.target_price = signal.target_strike

        return TradeAction.HOLD

    def _close_position(
        self, timestamp: pd.Timestamp, price: float, reason: StopReason
    ) -> None:
        """Record the closed trade and clear the position."""
        assert self.position is not None
        pos = self.position

        if pos.direction == Direction.LONG:
            raw_pnl = price - pos.entry_price
        else:
            raw_pnl = pos.entry_price - price

        slippage = pos.entry_price * self.config.slippage_pct * 2
        commission = self.config.commission_per_trade * 2
        pnl = (raw_pnl * pos.size) - slippage - commission
        pnl_pct = pnl / pos.entry_price if pos.entry_price > 0 else 0

        self.trades.append(
            TradeRecord(
                entry_time=pos.entry_time,
                exit_time=timestamp,
                direction=pos.direction,
                entry_price=pos.entry_price,
                exit_price=price,
                stop_price=pos.stop_price,
                target_price=pos.target_price,
                pnl=pnl,
                pnl_pct=pnl_pct,
                exit_reason=reason,
                gex_bias_at_entry=pos.signal_at_entry.gex_bias,
                vwap_confirmation=VWAPConfirmation.NEUTRAL,
                bars_held=self._bars_in_trade,
            )
        )
        self.position = None
        self._bars_in_trade = 0

    def get_performance_summary(self) -> Dict[str, Any]:
        """Compute key performance metrics from completed trades."""
        if not self.trades:
            return {"total_trades": 0}

        pnls = [t.pnl for t in self.trades]
        pnl_pcts = [t.pnl_pct for t in self.trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]

        gross_profit = sum(wins) if wins else 0
        gross_loss = abs(sum(losses)) if losses else 0

        cum_pnl = np.cumsum(pnls)
        running_max = np.maximum.accumulate(cum_pnl)
        drawdowns = running_max - cum_pnl
        max_drawdown = float(drawdowns.max()) if len(drawdowns) > 0 else 0

        long_trades = [t for t in self.trades if t.direction == Direction.LONG]
        short_trades = [t for t in self.trades if t.direction == Direction.SHORT]
        long_pnl = sum(t.pnl for t in long_trades)
        short_pnl = sum(t.pnl for t in short_trades)

        exit_reasons = {}
        for t in self.trades:
            r = t.exit_reason.value
            exit_reasons[r] = exit_reasons.get(r, 0) + 1

        avg_win = np.mean(wins) if wins else 0
        avg_loss = np.mean([abs(l) for l in losses]) if losses else 0

        return {
            "total_trades": len(self.trades),
            "winning_trades": len(wins),
            "losing_trades": len(losses),
            "win_rate": len(wins) / len(self.trades),
            "total_pnl": sum(pnls),
            "avg_pnl": np.mean(pnls),
            "avg_pnl_pct": np.mean(pnl_pcts),
            "profit_factor": gross_profit / gross_loss if gross_loss > 0 else float("inf"),
            "avg_win": float(avg_win),
            "avg_loss": float(avg_loss),
            "payoff_ratio": float(avg_win / avg_loss) if avg_loss > 0 else float("inf"),
            "expectancy": float(np.mean(pnls)),
            "max_drawdown": max_drawdown,
            "max_consecutive_wins": _max_consecutive(pnls, lambda x: x > 0),
            "max_consecutive_losses": _max_consecutive(pnls, lambda x: x <= 0),
            "long_trades": len(long_trades),
            "short_trades": len(short_trades),
            "long_pnl": long_pnl,
            "short_pnl": short_pnl,
            "avg_bars_held": np.mean([t.bars_held for t in self.trades]),
            "exit_reasons": exit_reasons,
        }


def _max_consecutive(values, condition) -> int:
    """Count maximum consecutive elements satisfying a condition."""
    max_count = 0
    current = 0
    for v in values:
        if condition(v):
            current += 1
            max_count = max(max_count, current)
        else:
            current = 0
    return max_count
