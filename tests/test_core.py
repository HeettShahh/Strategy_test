"""Tests for the core GEX computation engine."""

import numpy as np
import pandas as pd
import pytest

from gex_gravity.core import GEXProfile, OptionRecord, compute_gex_per_strike


def _make_chain(strikes, spot, call_ois, put_ois, gamma=0.02):
    """Helper to build a simple option chain."""
    ts = pd.Timestamp("2024-01-15")
    expiry = pd.Timestamp("2024-01-29")
    records = []
    for i, k in enumerate(strikes):
        records.append(OptionRecord(
            strike=k, expiry_date=expiry, option_type="call",
            gamma=gamma, open_interest=call_ois[i],
        ))
        records.append(OptionRecord(
            strike=k, expiry_date=expiry, option_type="put",
            gamma=gamma, open_interest=put_ois[i],
        ))
    return records, ts


class TestComputeGEX:
    def test_basic_profile(self):
        strikes = [95, 97.5, 100, 102.5, 105]
        call_ois = [1000, 2000, 5000, 3000, 1000]
        put_ois = [500, 1000, 2000, 1500, 500]
        chain, ts = _make_chain(strikes, 100.0, call_ois, put_ois)

        profile = compute_gex_per_strike(chain, 100.0, ts)

        assert len(profile.strikes) == 5
        assert profile.spot == 100.0
        assert np.all(profile.call_gex >= 0)
        assert np.all(profile.put_gex >= 0)
        assert len(profile.net_gex) == len(profile.strikes)

    def test_dte_filter(self):
        ts = pd.Timestamp("2024-01-15")
        records = [
            OptionRecord(strike=100, expiry_date=pd.Timestamp("2024-01-16"),
                         option_type="call", gamma=0.02, open_interest=5000),
            OptionRecord(strike=100, expiry_date=pd.Timestamp("2024-06-15"),
                         option_type="call", gamma=0.02, open_interest=5000),
        ]

        profile = compute_gex_per_strike(records, 100.0, ts, max_dte=30)
        assert len(profile.strikes) == 1

    def test_oi_filter(self):
        ts = pd.Timestamp("2024-01-15")
        records = [
            OptionRecord(strike=100, expiry_date=pd.Timestamp("2024-01-29"),
                         option_type="call", gamma=0.02, open_interest=5),
            OptionRecord(strike=105, expiry_date=pd.Timestamp("2024-01-29"),
                         option_type="call", gamma=0.02, open_interest=500),
        ]

        profile = compute_gex_per_strike(records, 100.0, ts, min_oi=10)
        assert len(profile.strikes) == 1
        assert profile.strikes[0] == 105

    def test_moneyness_filter(self):
        ts = pd.Timestamp("2024-01-15")
        records = [
            OptionRecord(strike=50, expiry_date=pd.Timestamp("2024-01-29"),
                         option_type="call", gamma=0.02, open_interest=5000),
            OptionRecord(strike=100, expiry_date=pd.Timestamp("2024-01-29"),
                         option_type="call", gamma=0.02, open_interest=5000),
            OptionRecord(strike=150, expiry_date=pd.Timestamp("2024-01-29"),
                         option_type="call", gamma=0.02, open_interest=5000),
        ]

        profile = compute_gex_per_strike(
            records, 100.0, ts, moneyness_range=(0.80, 1.20)
        )
        assert len(profile.strikes) == 1
        assert profile.strikes[0] == 100

    def test_empty_chain(self):
        profile = compute_gex_per_strike([], 100.0, pd.Timestamp("2024-01-15"))
        assert len(profile.strikes) == 0
        assert profile.gamma_flip_level is None


class TestGEXProfile:
    def test_gamma_flip_level(self):
        profile = GEXProfile(
            spot=100.0,
            timestamp=pd.Timestamp("2024-01-15"),
            strikes=np.array([95, 97.5, 100, 102.5, 105]),
            net_gex=np.array([5e6, 3e6, -1e6, -4e6, -6e6]),
            abs_gex=np.array([5e6, 3e6, 1e6, 4e6, 6e6]),
            call_gex=np.array([5e6, 3e6, 0, 0, 0]),
            put_gex=np.array([0, 0, 1e6, 4e6, 6e6]),
        )
        flip = profile.gamma_flip_level
        assert flip is not None
        assert 97.5 < flip < 100.0

    def test_upper_lower_levels(self):
        profile = GEXProfile(
            spot=100.0,
            timestamp=pd.Timestamp("2024-01-15"),
            strikes=np.array([95, 97.5, 100, 102.5, 105]),
            net_gex=np.array([1e6, 2e6, 3e6, 4e6, 5e6]),
            abs_gex=np.array([1e6, 2e6, 3e6, 4e6, 5e6]),
            call_gex=np.array([1e6, 2e6, 3e6, 4e6, 5e6]),
            put_gex=np.array([0, 0, 0, 0, 0]),
        )
        upper = profile.upper_levels()
        lower = profile.lower_levels()
        assert len(upper) == 2  # 102.5, 105
        assert len(lower) == 2  # 95, 97.5
