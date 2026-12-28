"""Tests for the GEX Gravity signal generator."""

import numpy as np
import pandas as pd
import pytest

from gex_gravity.core import GEXProfile
from gex_gravity.signals import GEXGravitySignal, Direction, SignalResult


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


class TestGEXGravitySignal:
    def test_strong_upward_bias(self):
        """When GEX is much heavier above spot, should signal LONG."""
        profile = _profile(
            spot=100.0,
            strikes=[95, 97.5, 100, 102.5, 105],
            net_gex=[1e6, 2e6, 3e6, 8e6, 10e6],
        )
        engine = GEXGravitySignal(atr=2.0, min_bias_threshold=0.05)
        signal = engine.compute(profile)

        assert signal.direction == Direction.LONG
        assert signal.gex_bias > 0
        assert signal.target_strike is not None
        assert signal.target_strike > 100.0

    def test_strong_downward_bias(self):
        """When GEX is much heavier below spot, should signal SHORT."""
        profile = _profile(
            spot=100.0,
            strikes=[95, 97.5, 100, 102.5, 105],
            net_gex=[10e6, 8e6, 3e6, 1e6, 0.5e6],
        )
        engine = GEXGravitySignal(atr=2.0, min_bias_threshold=0.05)
        signal = engine.compute(profile)

        assert signal.direction == Direction.SHORT
        assert signal.gex_bias < 0
        assert signal.target_strike is not None
        assert signal.target_strike < 100.0

    def test_balanced_returns_flat(self):
        """When GEX is roughly equal on both sides, return FLAT."""
        profile = _profile(
            spot=100.0,
            strikes=[95, 97.5, 100, 102.5, 105],
            net_gex=[5e6, 5e6, 3e6, 5e6, 5e6],
        )
        engine = GEXGravitySignal(atr=2.0, min_bias_threshold=0.15)
        signal = engine.compute(profile)

        assert signal.direction == Direction.FLAT
        assert signal.confidence == 0.0

    def test_distance_decay(self):
        """Nearby GEX levels should be weighted more than distant ones."""
        profile = _profile(
            spot=100.0,
            strikes=[90, 95, 100, 105, 110],
            net_gex=[20e6, 1e6, 0, 1e6, 20e6],
        )
        engine_sharp = GEXGravitySignal(atr=2.0, distance_decay_power=3.0)
        engine_flat = GEXGravitySignal(atr=2.0, distance_decay_power=0.5)

        signal_sharp = engine_sharp.compute(profile)
        signal_flat = engine_flat.compute(profile)

        assert abs(signal_sharp.gex_bias) < abs(signal_flat.gex_bias) or \
               signal_sharp.direction == Direction.FLAT

    def test_empty_profile(self):
        profile = _profile(spot=100.0, strikes=[], net_gex=[])
        engine = GEXGravitySignal(atr=2.0)
        signal = engine.compute(profile)
        assert signal.direction == Direction.FLAT

    def test_reversal_detection(self):
        """Should detect when bias flips against current position."""
        engine = GEXGravitySignal(atr=2.0, min_bias_threshold=0.05)

        bearish_profile = _profile(
            spot=100.0,
            strikes=[95, 97.5, 100, 102.5, 105],
            net_gex=[10e6, 8e6, 3e6, 1e6, 0.5e6],
        )
        signal = engine.compute(bearish_profile)

        assert engine.should_reverse(Direction.LONG, signal, reversal_threshold=0.15)
        assert not engine.should_reverse(Direction.SHORT, signal, reversal_threshold=0.15)

    def test_atr_must_be_positive(self):
        with pytest.raises(ValueError):
            GEXGravitySignal(atr=-1.0)
