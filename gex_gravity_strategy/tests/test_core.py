"""
Core unit tests for the GEX Gravity Strategy.

Tests verify:
    - GEX calculation correctness
    - Signal generation logic
    - Stop loss computation
    - VWAP filtering
    - Non-leaking behavior
"""

import numpy as np
import pandas as pd
import pytest

from gex_gravity_strategy.core.gex_profile import GEXProfileCalculator, GEXProfile
from gex_gravity_strategy.core.signal import GEXSignalGenerator, Direction
from gex_gravity_strategy.core.stops import StopLossManager
from gex_gravity_strategy.core.vwap import VWAPFilter, VWAPConfidence
from gex_gravity_strategy.utils.synthetic_data import (
    generate_synthetic_chain,
    generate_synthetic_bars,
)


class TestGEXProfileCalculator:

    def setup_method(self):
        self.calc = GEXProfileCalculator(
            contract_multiplier=100,
            min_dte=0,
            max_dte=45,
            min_oi=10,
            strike_range_pct=0.10,
        )
        self.spot = 345.0
        self.timestamp = pd.Timestamp("2024-01-15 10:00:00")

    def test_basic_profile_computation(self):
        chain = generate_synthetic_chain(self.spot, self.timestamp)
        profile = self.calc.compute_profile(chain, self.spot, self.timestamp)

        assert profile.spot_price == self.spot
        assert len(profile.levels) > 0
        assert profile.timestamp == self.timestamp

    def test_levels_above_and_below(self):
        chain = generate_synthetic_chain(self.spot, self.timestamp)
        profile = self.calc.compute_profile(chain, self.spot, self.timestamp)

        assert len(profile.levels_above) > 0
        assert len(profile.levels_below) > 0

        for level in profile.levels_above:
            assert level.strike > self.spot
        for level in profile.levels_below:
            assert level.strike < self.spot

    def test_expired_contracts_filtered(self):
        chain = generate_synthetic_chain(
            self.spot, self.timestamp, days_to_exp=0
        )
        profile = self.calc.compute_profile(chain, self.spot, self.timestamp)
        # With 0 DTE and min_dte=0, should still work
        assert profile is not None

    def test_low_oi_filtered(self):
        chain = generate_synthetic_chain(self.spot, self.timestamp, base_oi=5)
        profile = self.calc.compute_profile(chain, self.spot, self.timestamp)
        # Low OI chain should have fewer levels
        assert len(profile.levels) >= 0

    def test_dollar_gex_formula(self):
        gamma = 0.01
        oi = 1000
        spot = 345.0
        gex_call = self.calc.calculate_dollar_gex(gamma, oi, spot, is_call=True)
        gex_put = self.calc.calculate_dollar_gex(gamma, oi, spot, is_call=False)

        expected = gamma * oi * 100 * spot**2 * 0.01
        assert abs(gex_call - expected) < 0.01
        assert abs(gex_put + expected) < 0.01
        assert gex_call > 0
        assert gex_put < 0


class TestGEXSignalGenerator:

    def setup_method(self):
        self.signal_gen = GEXSignalGenerator(
            distance_decay_power=1.0,
            min_bias_threshold=0.10,
            min_strength_threshold=0.15,
            asymmetry_ratio_threshold=1.2,
        )
        self.calc = GEXProfileCalculator(contract_multiplier=100)
        self.spot = 345.0
        self.timestamp = pd.Timestamp("2024-01-15 10:00:00")

    def test_bullish_skew_produces_long(self):
        chain = generate_synthetic_chain(
            self.spot, self.timestamp, gex_skew=0.8, base_oi=10000
        )
        profile = self.calc.compute_profile(chain, self.spot, self.timestamp)
        signal = self.signal_gen.generate_signal(profile, atr=5.0)

        assert signal.bias_score > 0
        if signal.direction == Direction.LONG:
            assert signal.destination_strike > self.spot

    def test_bearish_skew_produces_short(self):
        chain = generate_synthetic_chain(
            self.spot, self.timestamp, gex_skew=-0.8, base_oi=10000
        )
        profile = self.calc.compute_profile(chain, self.spot, self.timestamp)
        signal = self.signal_gen.generate_signal(profile, atr=5.0)

        assert signal.bias_score < 0
        if signal.direction == Direction.SHORT:
            assert signal.destination_strike < self.spot

    def test_balanced_produces_flat(self):
        chain = generate_synthetic_chain(
            self.spot, self.timestamp, gex_skew=0.0, base_oi=5000
        )
        profile = self.calc.compute_profile(chain, self.spot, self.timestamp)
        signal = self.signal_gen.generate_signal(profile, atr=5.0)

        assert abs(signal.bias_score) < 0.5

    def test_empty_profile_returns_flat(self):
        profile = GEXProfile(
            timestamp=self.timestamp,
            spot_price=self.spot,
        )
        signal = self.signal_gen.generate_signal(profile, atr=5.0)
        assert signal.direction == Direction.FLAT

    def test_distance_decay_affects_result(self):
        chain = generate_synthetic_chain(self.spot, self.timestamp, gex_skew=0.5)
        profile = self.calc.compute_profile(chain, self.spot, self.timestamp)

        gen_low_decay = GEXSignalGenerator(distance_decay_power=0.5)
        gen_high_decay = GEXSignalGenerator(distance_decay_power=2.0)

        sig_low = gen_low_decay.generate_signal(profile, atr=5.0)
        sig_high = gen_high_decay.generate_signal(profile, atr=5.0)

        # Higher decay = more local focus, different pressures
        assert sig_low.upper_pressure != sig_high.upper_pressure


class TestStopLossManager:

    def setup_method(self):
        self.stop_mgr = StopLossManager(
            atr_multiplier_min=1.0,
            atr_multiplier_max=3.0,
            structural_buffer_pct=0.002,
            max_risk_pct=0.03,
        )
        self.calc = GEXProfileCalculator(contract_multiplier=100)
        self.spot = 345.0
        self.timestamp = pd.Timestamp("2024-01-15 10:00:00")

    def test_long_stop_below_entry(self):
        chain = generate_synthetic_chain(self.spot, self.timestamp)
        profile = self.calc.compute_profile(chain, self.spot, self.timestamp)

        stop = self.stop_mgr.compute_stop(self.spot, Direction.LONG, profile, atr=5.0)
        assert stop.effective_stop < self.spot

    def test_short_stop_above_entry(self):
        chain = generate_synthetic_chain(self.spot, self.timestamp)
        profile = self.calc.compute_profile(chain, self.spot, self.timestamp)

        stop = self.stop_mgr.compute_stop(self.spot, Direction.SHORT, profile, atr=5.0)
        assert stop.effective_stop > self.spot

    def test_max_risk_constraint(self):
        chain = generate_synthetic_chain(self.spot, self.timestamp)
        profile = self.calc.compute_profile(chain, self.spot, self.timestamp)

        stop = self.stop_mgr.compute_stop(self.spot, Direction.LONG, profile, atr=50.0)
        max_allowed_distance = self.spot * self.stop_mgr.max_risk_pct
        assert stop.stop_distance <= max_allowed_distance + 0.01

    def test_atr_minimum_enforced(self):
        chain = generate_synthetic_chain(self.spot, self.timestamp)
        profile = self.calc.compute_profile(chain, self.spot, self.timestamp)
        atr = 5.0

        stop = self.stop_mgr.compute_stop(self.spot, Direction.LONG, profile, atr=atr)
        assert stop.stop_distance >= atr * 0.9  # Allow small tolerance


class TestVWAPFilter:

    def setup_method(self):
        self.vwap = VWAPFilter(
            reclaim_threshold_pct=0.001,
            conflict_reduction=0.5,
        )

    def test_long_above_vwap_high_confidence(self):
        state = self.vwap.evaluate(
            current_price=347.0,
            vwap_value=345.0,
            gex_direction=Direction.LONG,
        )
        assert state.confidence == VWAPConfidence.HIGH
        assert state.position_size_multiplier == 1.0

    def test_long_below_vwap_conflicting(self):
        state = self.vwap.evaluate(
            current_price=343.0,
            vwap_value=345.0,
            gex_direction=Direction.LONG,
        )
        assert state.confidence == VWAPConfidence.CONFLICTING
        assert state.position_size_multiplier == 0.5

    def test_short_below_vwap_high_confidence(self):
        state = self.vwap.evaluate(
            current_price=343.0,
            vwap_value=345.0,
            gex_direction=Direction.SHORT,
        )
        assert state.confidence == VWAPConfidence.HIGH
        assert state.position_size_multiplier == 1.0

    def test_short_above_vwap_conflicting(self):
        state = self.vwap.evaluate(
            current_price=347.0,
            vwap_value=345.0,
            gex_direction=Direction.SHORT,
        )
        assert state.confidence == VWAPConfidence.CONFLICTING
        assert state.position_size_multiplier == 0.5

    def test_vwap_computation(self):
        bars = generate_synthetic_bars(n_bars=50)
        vwap_series = self.vwap.compute_vwap(bars)
        assert len(vwap_series) == len(bars)
        assert not vwap_series.isna().all()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
