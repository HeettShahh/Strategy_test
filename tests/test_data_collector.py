"""Tests for the data collector and Greeks calculator."""

import numpy as np
import pandas as pd
import pytest

from gex_gravity.data_collector import GreeksCalculator, DailySnapshotManager


class TestGreeksCalculator:
    def test_atm_call_gamma(self):
        """ATM call gamma should be positive and relatively large."""
        calc = GreeksCalculator(risk_free_rate=0.05)
        gamma = calc.compute_gamma(
            spot=100.0, strike=100.0, dte_years=30 / 365, iv=0.25
        )
        assert gamma > 0
        assert gamma < 1.0  # sanity bound

    def test_otm_gamma_smaller_than_atm(self):
        """OTM options should have smaller gamma than ATM."""
        calc = GreeksCalculator(risk_free_rate=0.05)
        atm_gamma = calc.compute_gamma(100.0, 100.0, 30 / 365, 0.25)
        otm_gamma = calc.compute_gamma(100.0, 120.0, 30 / 365, 0.25)
        assert otm_gamma < atm_gamma

    def test_call_delta_positive(self):
        calc = GreeksCalculator()
        delta = calc.compute_delta(100.0, 100.0, 30 / 365, 0.25, "call")
        assert delta > 0
        assert delta < 1.0

    def test_put_delta_negative(self):
        calc = GreeksCalculator()
        delta = calc.compute_delta(100.0, 100.0, 30 / 365, 0.25, "put")
        assert delta < 0
        assert delta > -1.0

    def test_gamma_same_for_call_put(self):
        """Black-Scholes gamma is identical for calls and puts at same strike."""
        calc = GreeksCalculator()
        call_gamma = calc.compute_gamma(100.0, 100.0, 30 / 365, 0.25, "call")
        put_gamma = calc.compute_gamma(100.0, 100.0, 30 / 365, 0.25, "put")
        assert abs(call_gamma - put_gamma) < 1e-10

    def test_zero_dte_returns_zero(self):
        calc = GreeksCalculator()
        gamma = calc.compute_gamma(100.0, 100.0, 0, 0.25)
        assert gamma == 0.0

    def test_zero_iv_returns_zero(self):
        calc = GreeksCalculator()
        gamma = calc.compute_gamma(100.0, 100.0, 30 / 365, 0)
        assert gamma == 0.0


class TestDailySnapshotManager:
    def test_save_and_load(self, tmp_path):
        manager = DailySnapshotManager(str(tmp_path / "data"))

        df = pd.DataFrame({
            "timestamp": [pd.Timestamp.now()],
            "strike": [100.0],
            "expiry_date": [pd.Timestamp("2024-02-15")],
            "option_type": ["call"],
            "gamma": [0.05],
            "open_interest": [5000],
            "contract_multiplier": [100],
        })

        manager.save_snapshot("TEST", df)

        loaded = manager.load_history("TEST")
        assert len(loaded) == 1
        assert loaded.iloc[0]["strike"] == 100.0

    def test_snapshot_dates(self, tmp_path):
        manager = DailySnapshotManager(str(tmp_path / "data"))

        df = pd.DataFrame({"strike": [100.0]})
        manager.save_snapshot("TEST", df)

        dates = manager.get_snapshot_dates("TEST")
        assert len(dates) == 1

    def test_empty_history(self, tmp_path):
        manager = DailySnapshotManager(str(tmp_path / "data"))
        loaded = manager.load_history("NONEXISTENT")
        assert loaded.empty
