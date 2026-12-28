"""
Performance metrics for strategy evaluation.

Computes all standard quantitative strategy metrics plus
GEX-specific analytics.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional

from .trade import Trade, TradeLog, ExitReason
from ..core.signal import Direction


@dataclass
class PerformanceMetrics:
    """Complete strategy performance report."""
    # Core metrics
    total_trades: int
    win_rate: float
    profit_factor: float
    expectancy: float
    expectancy_per_trade: float

    # P&L
    total_pnl: float
    total_pnl_pct: float
    avg_win: float
    avg_loss: float
    largest_win: float
    largest_loss: float
    avg_win_pct: float
    avg_loss_pct: float

    # Risk
    max_drawdown: float
    max_drawdown_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float

    # Trade characteristics
    avg_hold_bars: float
    avg_winner_hold: float
    avg_loser_hold: float
    avg_rr_actual: float

    # Direction breakdown
    long_trades: int
    short_trades: int
    long_win_rate: float
    short_win_rate: float
    long_pnl: float
    short_pnl: float

    # Exit analysis
    target_exits: int
    stop_exits: int
    thesis_exits: int
    reversal_exits: int
    session_exits: int

    # GEX-specific
    avg_entry_bias: float
    avg_exit_bias: float
    avg_signal_strength_winners: float
    avg_signal_strength_losers: float

    # Quality
    consecutive_wins_max: int
    consecutive_losses_max: int
    pnl_per_bar: float


def compute_metrics(trade_log: TradeLog) -> PerformanceMetrics:
    """
    Compute full performance metrics from a trade log.
    """
    trades = trade_log.trades
    n = len(trades)

    if n == 0:
        return _empty_metrics()

    pnls = [t.pnl for t in trades]
    pnl_pcts = [t.pnl_pct for t in trades]
    winners = trade_log.winners
    losers = trade_log.losers

    win_rate = len(winners) / n if n > 0 else 0
    total_pnl = sum(pnls)
    total_pnl_pct = sum(pnl_pcts)

    gross_profit = sum(t.pnl for t in winners) if winners else 0
    gross_loss = abs(sum(t.pnl for t in losers)) if losers else 0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    avg_win = np.mean([t.pnl for t in winners]) if winners else 0
    avg_loss = np.mean([t.pnl for t in losers]) if losers else 0
    avg_win_pct = np.mean([t.pnl_pct for t in winners]) if winners else 0
    avg_loss_pct = np.mean([t.pnl_pct for t in losers]) if losers else 0

    expectancy = (win_rate * avg_win) + ((1 - win_rate) * avg_loss)
    expectancy_per_trade = total_pnl / n if n > 0 else 0

    largest_win = max(pnls) if pnls else 0
    largest_loss = min(pnls) if pnls else 0

    # Drawdown
    equity_curve = np.cumsum(pnls)
    peak = np.maximum.accumulate(equity_curve)
    drawdown = equity_curve - peak
    max_drawdown = abs(min(drawdown)) if len(drawdown) > 0 else 0

    equity_curve_pct = np.cumsum(pnl_pcts)
    peak_pct = np.maximum.accumulate(equity_curve_pct)
    drawdown_pct = equity_curve_pct - peak_pct
    max_drawdown_pct = abs(min(drawdown_pct)) if len(drawdown_pct) > 0 else 0

    # Ratios
    pnl_array = np.array(pnl_pcts)
    sharpe = _sharpe(pnl_array)
    sortino = _sortino(pnl_array)
    calmar = total_pnl_pct / max_drawdown_pct if max_drawdown_pct > 0 else float("inf")

    # Hold times
    hold_bars = [t.hold_bars for t in trades]
    avg_hold = np.mean(hold_bars)
    avg_winner_hold = np.mean([t.hold_bars for t in winners]) if winners else 0
    avg_loser_hold = np.mean([t.hold_bars for t in losers]) if losers else 0

    avg_rr = np.mean([t.risk_reward_actual for t in trades])

    # Direction
    longs = trade_log.longs
    shorts = trade_log.shorts
    long_winners = [t for t in longs if t.is_winner]
    short_winners = [t for t in shorts if t.is_winner]

    # Exits
    target_exits = len(trade_log.filter_by_exit_reason(ExitReason.TARGET_REACHED))
    stop_exits = len(trade_log.filter_by_exit_reason(ExitReason.STOP_HIT))
    thesis_exits = len(trade_log.filter_by_exit_reason(ExitReason.THESIS_INVALIDATED))
    reversal_exits = len(trade_log.filter_by_exit_reason(ExitReason.SIGNAL_REVERSAL))
    session_exits = len(trade_log.filter_by_exit_reason(ExitReason.SESSION_END))

    # GEX specific
    avg_entry_bias = np.mean([t.entry_bias_score for t in trades])
    avg_exit_bias = np.mean([t.exit_bias_score for t in trades])

    # Consecutive streaks
    max_consec_wins = _max_consecutive(trades, True)
    max_consec_losses = _max_consecutive(trades, False)

    total_bars = sum(hold_bars)
    pnl_per_bar = total_pnl / total_bars if total_bars > 0 else 0

    return PerformanceMetrics(
        total_trades=n,
        win_rate=win_rate,
        profit_factor=profit_factor,
        expectancy=expectancy,
        expectancy_per_trade=expectancy_per_trade,
        total_pnl=total_pnl,
        total_pnl_pct=total_pnl_pct,
        avg_win=avg_win,
        avg_loss=avg_loss,
        largest_win=largest_win,
        largest_loss=largest_loss,
        avg_win_pct=avg_win_pct,
        avg_loss_pct=avg_loss_pct,
        max_drawdown=max_drawdown,
        max_drawdown_pct=max_drawdown_pct,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        calmar_ratio=calmar,
        avg_hold_bars=avg_hold,
        avg_winner_hold=avg_winner_hold,
        avg_loser_hold=avg_loser_hold,
        avg_rr_actual=avg_rr,
        long_trades=len(longs),
        short_trades=len(shorts),
        long_win_rate=len(long_winners) / len(longs) if longs else 0,
        short_win_rate=len(short_winners) / len(shorts) if shorts else 0,
        long_pnl=sum(t.pnl for t in longs),
        short_pnl=sum(t.pnl for t in shorts),
        target_exits=target_exits,
        stop_exits=stop_exits,
        thesis_exits=thesis_exits,
        reversal_exits=reversal_exits,
        session_exits=session_exits,
        avg_entry_bias=avg_entry_bias,
        avg_exit_bias=avg_exit_bias,
        avg_signal_strength_winners=0.0,
        avg_signal_strength_losers=0.0,
        consecutive_wins_max=max_consec_wins,
        consecutive_losses_max=max_consec_losses,
        pnl_per_bar=pnl_per_bar,
    )


def _sharpe(returns: np.ndarray, risk_free: float = 0.0) -> float:
    """Annualized Sharpe (assumes per-trade returns)."""
    if len(returns) < 2:
        return 0.0
    excess = returns - risk_free
    std = np.std(excess, ddof=1)
    if std == 0:
        return 0.0
    return float(np.mean(excess) / std * np.sqrt(252))


def _sortino(returns: np.ndarray, risk_free: float = 0.0) -> float:
    """Sortino ratio (downside deviation only)."""
    if len(returns) < 2:
        return 0.0
    excess = returns - risk_free
    downside = excess[excess < 0]
    if len(downside) == 0:
        return float("inf")
    downside_std = np.std(downside, ddof=1)
    if downside_std == 0:
        return 0.0
    return float(np.mean(excess) / downside_std * np.sqrt(252))


def _max_consecutive(trades: list[Trade], winners: bool) -> int:
    """Find max consecutive winning or losing streak."""
    max_streak = 0
    current = 0
    for t in trades:
        if t.is_winner == winners:
            current += 1
            max_streak = max(max_streak, current)
        else:
            current = 0
    return max_streak


def _empty_metrics() -> PerformanceMetrics:
    return PerformanceMetrics(
        total_trades=0, win_rate=0, profit_factor=0, expectancy=0,
        expectancy_per_trade=0, total_pnl=0, total_pnl_pct=0,
        avg_win=0, avg_loss=0, largest_win=0, largest_loss=0,
        avg_win_pct=0, avg_loss_pct=0, max_drawdown=0, max_drawdown_pct=0,
        sharpe_ratio=0, sortino_ratio=0, calmar_ratio=0,
        avg_hold_bars=0, avg_winner_hold=0, avg_loser_hold=0, avg_rr_actual=0,
        long_trades=0, short_trades=0, long_win_rate=0, short_win_rate=0,
        long_pnl=0, short_pnl=0, target_exits=0, stop_exits=0,
        thesis_exits=0, reversal_exits=0, session_exits=0,
        avg_entry_bias=0, avg_exit_bias=0,
        avg_signal_strength_winners=0, avg_signal_strength_losers=0,
        consecutive_wins_max=0, consecutive_losses_max=0, pnl_per_bar=0,
    )
