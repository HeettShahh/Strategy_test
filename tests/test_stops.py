"""Tests for the three-layer stop loss system."""

import numpy as np
import pandas as pd
import pytest

from gex_gravity.core import GEXProfile
from gex_gravity.signals import Direction, SignalResult
from gex_gravity.stops import StopManager, StopReason


def _profile(spot, strikes, net_gex):
    return GEXProfile(
        spot=spot,
        timestamp=pd.Timestamp("2024-01-15"),
        strikes=np.array(strikes, dtype=float),
        net_gex=np.array(net_gex, dtype=float),
        abs_gex=np.abs(np.array(net_gex, dtype=float)),
        call_gex=np.maximum(np.array(net_gex, dtype=float), 0),
        put_gex=np.maximum(-np.array(net_gex, dtype=float), 0),
    )


def _signal(direction, gex_bias):
    return SignalResult(
        direction=direction,
        gex_bias=gex_bias,
        upper_score=0, lower_score=0,
        target_strike=None, target_gex=None,
        confidence=0.5, gamma_flip=None,
    )


class TestStopManager:
    def test_structural_stop_long(self):
        """Stop for longs should be below the nearest significant GEX level."""
        profile = _profile(
            spot=100.0,
            strikes=[85, 90, 95, 100, 105],
            net_gex=[1e6, 8e6, 1e6, 3e6, 10e6],
        )
        mgr = StopManager(atr=2.0, structural_buffer_pct=0.002, gex_significance_pct=0.20, max_risk_pct=0.15)
        stop = mgr.compute_stop(Direction.LONG, 100.0, profile)

        assert stop < 100.0
        assert stop < 90.0  # should be just below the $90 significant GEX level

    def test_structural_stop_short(self):
        """Stop for shorts should be above the nearest significant GEX level."""
        profile = _profile(
            spot=100.0,
            strikes=[95, 100, 105, 110, 115],
            net_gex=[10e6, 3e6, 1e6, 8e6, 1e6],
        )
        mgr = StopManager(atr=2.0, structural_buffer_pct=0.002, gex_significance_pct=0.20, max_risk_pct=0.15)
        stop = mgr.compute_stop(Direction.SHORT, 100.0, profile)

        assert stop > 100.0
        assert stop > 110.0  # should be just above the $110 significant GEX level

    def test_atr_safety_prevents_tight_stop(self):
        """When GEX levels are very close, ATR should enforce minimum distance."""
        profile = _profile(
            spot=100.0,
            strikes=[99.5, 100, 100.5],
            net_gex=[8e6, 3e6, 8e6],
        )
        mgr = StopManager(atr=3.0, min_atr_multiple=1.5, max_risk_pct=0.10)
        stop = mgr.compute_stop(Direction.LONG, 100.0, profile)

        min_distance = 3.0 * 1.5
        assert 100.0 - stop >= min_distance * 0.9  # allow small float tolerance

    def test_max_risk_cap(self):
        """Stop should never exceed max_risk_pct from entry."""
        profile = _profile(
            spot=100.0,
            strikes=[70, 100, 130],
            net_gex=[50e6, 3e6, 50e6],
        )
        mgr = StopManager(atr=2.0, max_risk_pct=0.03, min_atr_multiple=0.5)
        stop = mgr.compute_stop(Direction.LONG, 100.0, profile)

        assert stop >= 100.0 * (1 - 0.03)

    def test_thesis_invalidation(self):
        """When GEX bias flips against the trade, stop should trigger."""
        mgr = StopManager(atr=2.0, thesis_invalidation_threshold=0.15)

        bearish_signal = _signal(Direction.SHORT, -0.30)

        result = mgr.check_stop(
            Direction.LONG, 100.0, 99.0, 95.0, new_signal=bearish_signal
        )
        assert result.triggered
        assert result.reason == StopReason.THESIS_INVALIDATION

    def test_no_false_thesis_invalidation(self):
        """Mild bias shifts should NOT trigger thesis invalidation."""
        mgr = StopManager(atr=2.0, thesis_invalidation_threshold=0.15)

        mild_signal = _signal(Direction.SHORT, -0.05)

        result = mgr.check_stop(
            Direction.LONG, 100.0, 99.0, 95.0, new_signal=mild_signal
        )
        assert not result.triggered

    def test_price_hits_stop(self):
        """Price crossing the stop level should trigger."""
        mgr = StopManager(atr=2.0)

        result = mgr.check_stop(Direction.LONG, 100.0, 94.0, 95.0)
        assert result.triggered

    def test_price_above_stop_no_trigger(self):
        mgr = StopManager(atr=2.0)

        result = mgr.check_stop(Direction.LONG, 100.0, 98.0, 95.0)
        assert not result.triggered
