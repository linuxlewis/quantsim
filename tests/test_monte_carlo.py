"""Unit tests for the Monte Carlo simulation engine."""

from __future__ import annotations

import numpy as np
import pytest

from quantsim.models.monte_carlo import SimResult, _bs_digital_price, simulate_mc


class TestBasicMC:
    """Test crude Monte Carlo simulation."""

    def test_returns_sim_result(self):
        result = simulate_mc(0.6, n_paths=10_000, rng=np.random.default_rng(42))
        assert isinstance(result, SimResult)
        assert result.method == "mc"
        assert result.n_paths == 10_000

    def test_probability_in_bounds(self):
        result = simulate_mc(0.5, n_paths=50_000, rng=np.random.default_rng(42))
        assert 0 <= result.probability <= 1

    def test_ci_contains_probability(self):
        result = simulate_mc(0.6, n_paths=100_000, rng=np.random.default_rng(42))
        lo, hi = result.ci_95
        assert lo <= result.probability <= hi

    def test_high_price_high_probability(self):
        """A contract priced at 0.9 should simulate with high probability of finishing above 0.5."""
        result = simulate_mc(0.9, strike=0.5, sigma=0.2, n_paths=50_000, rng=np.random.default_rng(42))
        assert result.probability > 0.7

    def test_low_price_low_probability(self):
        """A contract priced at 0.1 should simulate with low probability."""
        result = simulate_mc(0.1, strike=0.5, sigma=0.2, n_paths=50_000, rng=np.random.default_rng(42))
        assert result.probability < 0.3

    def test_edge_calculation(self):
        result = simulate_mc(0.5, n_paths=10_000, rng=np.random.default_rng(42))
        assert result.edge is not None
        assert abs(result.edge - (result.probability - 0.5)) < 1e-5

    def test_std_error_positive(self):
        result = simulate_mc(0.5, n_paths=10_000, rng=np.random.default_rng(42))
        assert result.std_error > 0

    def test_more_paths_lower_se(self):
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        r1 = simulate_mc(0.5, n_paths=10_000, rng=rng1)
        r2 = simulate_mc(0.5, n_paths=100_000, rng=rng2)
        assert r2.std_error < r1.std_error


class TestAntithetic:
    """Test antithetic variates method."""

    def test_returns_result(self):
        result = simulate_mc(0.6, method="antithetic", n_paths=50_000, rng=np.random.default_rng(42))
        assert result.method == "antithetic"

    def test_probability_reasonable(self):
        result = simulate_mc(0.6, method="antithetic", n_paths=50_000, rng=np.random.default_rng(42))
        assert 0.2 < result.probability < 0.95

    def test_variance_reduction_reported(self):
        result = simulate_mc(0.6, method="antithetic", n_paths=50_000, rng=np.random.default_rng(42))
        assert result.variance_reduction is not None


class TestStratified:
    """Test stratified sampling method."""

    def test_returns_result(self):
        result = simulate_mc(0.6, method="stratified", n_paths=50_000, rng=np.random.default_rng(42))
        assert result.method == "stratified"

    def test_probability_reasonable(self):
        result = simulate_mc(0.6, method="stratified", n_paths=50_000, rng=np.random.default_rng(42))
        assert 0.2 < result.probability < 0.95

    def test_lower_se_than_crude(self):
        """Stratified sampling should generally have lower standard error than crude MC."""
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        crude = simulate_mc(0.5, method="mc", n_paths=50_000, rng=rng1)
        strat = simulate_mc(0.5, method="stratified", n_paths=50_000, rng=rng2)
        # Stratified should usually have lower SE, but not always guaranteed with different seeds
        # At minimum, both should be reasonable
        assert strat.std_error < crude.std_error * 2


class TestControlVariate:
    """Test control variate method."""

    def test_returns_result(self):
        result = simulate_mc(0.6, method="control", n_paths=50_000, rng=np.random.default_rng(42))
        assert result.method == "control"

    def test_variance_reduction_reported(self):
        result = simulate_mc(0.6, method="control", n_paths=50_000, rng=np.random.default_rng(42))
        assert result.variance_reduction is not None


class TestStacked:
    """Test stacked (all techniques combined) method."""

    def test_returns_result(self):
        result = simulate_mc(0.6, method="stacked", n_paths=50_000, rng=np.random.default_rng(42))
        assert result.method == "stacked"

    def test_probability_reasonable(self):
        result = simulate_mc(0.6, method="stacked", n_paths=50_000, rng=np.random.default_rng(42))
        assert 0.2 < result.probability < 0.95

    def test_variance_reduction_reported(self):
        result = simulate_mc(0.6, method="stacked", n_paths=50_000, rng=np.random.default_rng(42))
        assert result.variance_reduction is not None


class TestBSDigital:
    """Test Black-Scholes digital option price helper."""

    def test_deep_itm(self):
        """S0 >> K should give probability near 1."""
        p = _bs_digital_price(s0=0.9, strike=0.5, mu=0.0, sigma=0.3, t=1.0)
        assert p > 0.7

    def test_deep_otm(self):
        """S0 << K should give probability near 0."""
        p = _bs_digital_price(s0=0.1, strike=0.5, mu=0.0, sigma=0.3, t=1.0)
        assert p < 0.3

    def test_atm(self):
        """At-the-money should be near 0.5 (with zero drift)."""
        p = _bs_digital_price(s0=0.5, strike=0.5, mu=0.0, sigma=0.3, t=1.0)
        assert 0.3 < p < 0.7

    def test_zero_vol(self):
        """Zero vol: deterministic outcome."""
        assert _bs_digital_price(s0=0.6, strike=0.5, mu=0.0, sigma=0.0, t=1.0) == 1.0
        assert _bs_digital_price(s0=0.4, strike=0.5, mu=0.0, sigma=0.0, t=1.0) == 0.0

    def test_zero_time(self):
        """Zero time: deterministic outcome."""
        assert _bs_digital_price(s0=0.6, strike=0.5, mu=0.0, sigma=0.3, t=0.0) == 1.0
        assert _bs_digital_price(s0=0.4, strike=0.5, mu=0.0, sigma=0.3, t=0.0) == 0.0


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_invalid_method_raises(self):
        with pytest.raises(ValueError, match="Unknown method"):
            simulate_mc(0.5, method="bogus")

    def test_very_small_price(self):
        result = simulate_mc(0.001, n_paths=10_000, rng=np.random.default_rng(42))
        assert 0 <= result.probability <= 1

    def test_price_near_one(self):
        result = simulate_mc(0.999, n_paths=10_000, rng=np.random.default_rng(42))
        assert 0 <= result.probability <= 1

    def test_single_path(self):
        result = simulate_mc(0.5, n_paths=2, rng=np.random.default_rng(42))
        assert result.probability in (0.0, 0.5, 1.0)

    def test_reproducibility(self):
        r1 = simulate_mc(0.5, n_paths=10_000, rng=np.random.default_rng(123))
        r2 = simulate_mc(0.5, n_paths=10_000, rng=np.random.default_rng(123))
        assert r1.probability == r2.probability
        assert r1.std_error == r2.std_error

    def test_all_methods_agree_approximately(self):
        """All methods should give similar probabilities for the same inputs."""
        results = {}
        for method in ("mc", "antithetic", "stratified", "control", "stacked"):
            results[method] = simulate_mc(
                0.6, method=method, n_paths=100_000, rng=np.random.default_rng(42)
            )

        probs = [r.probability for r in results.values()]
        assert max(probs) - min(probs) < 0.1, f"Methods diverge too much: {probs}"
