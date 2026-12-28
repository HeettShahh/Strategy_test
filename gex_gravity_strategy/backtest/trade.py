"""
Trade management and logging for the backtest engine.
"""

import pandas as pd
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum

from ..core.signal import Direction


class ExitReason(Enum):
    TARGET_REACHED = "target_reached"
    STOP_HIT = "stop_hit"
    THESIS_INVALIDATED = "thesis_invalidated"
    SESSION_END = "session_end"
    SIGNAL_REVERSAL = "signal_reversal"
    MAX_HOLD_TIME = "max_hold_time"


@dataclass
class Trade:
    """A single completed trade."""
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    direction: Direction
    entry_price: float
    exit_price: float
    target_price: float
    stop_price: float
    pnl: float
    pnl_pct: float
    exit_reason: ExitReason
    hold_bars: int
    entry_bias_score: float
    exit_bias_score: float
    vwap_confidence: str
    position_size_mult: float

    @property
    def is_winner(self) -> bool:
        return self.pnl > 0

    @property
    def risk_reward_actual(self) -> float:
        risk = abs(self.entry_price - self.stop_price)
        if risk == 0:
            return 0.0
        return self.pnl / risk


@dataclass
class TradeLog:
    """Collection of all trades from a backtest run."""
    trades: list[Trade] = field(default_factory=list)

    def add(self, trade: Trade):
        self.trades.append(trade)

    @property
    def total_trades(self) -> int:
        return len(self.trades)

    @property
    def winners(self) -> list[Trade]:
        return [t for t in self.trades if t.is_winner]

    @property
    def losers(self) -> list[Trade]:
        return [t for t in self.trades if not t.is_winner]

    @property
    def longs(self) -> list[Trade]:
        return [t for t in self.trades if t.direction == Direction.LONG]

    @property
    def shorts(self) -> list[Trade]:
        return [t for t in self.trades if t.direction == Direction.SHORT]

    def to_dataframe(self) -> pd.DataFrame:
        if not self.trades:
            return pd.DataFrame()

        records = []
        for t in self.trades:
            records.append({
                "entry_time": t.entry_time,
                "exit_time": t.exit_time,
                "direction": t.direction.name,
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "target_price": t.target_price,
                "stop_price": t.stop_price,
                "pnl": t.pnl,
                "pnl_pct": t.pnl_pct,
                "exit_reason": t.exit_reason.value,
                "hold_bars": t.hold_bars,
                "entry_bias": t.entry_bias_score,
                "exit_bias": t.exit_bias_score,
                "vwap_confidence": t.vwap_confidence,
                "position_size_mult": t.position_size_mult,
            })

        return pd.DataFrame(records)

    def filter_by_exit_reason(self, reason: ExitReason) -> list[Trade]:
        return [t for t in self.trades if t.exit_reason == reason]
