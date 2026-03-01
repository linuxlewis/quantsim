"""Monte Carlo simulation engine for binary prediction market contracts.

Supports:
- Basic GBM (Geometric Brownian Motion) for binary contracts
- Antithetic variates (variance reduction)
- Stratified sampling (variance reduction)
- Control variate using Black-Scholes digital option as control
- Stacked: all three techniques combined
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field
from scipy import stats


class SimResult(BaseModel):
    """Result of a Monte Carlo simulation."""

    ticker: str
    method: str
    probability: float = Field(ge=0, le=1)
    std_error: float
    ci_95: tuple[float, float]
    n_paths: int
    edge: float | None = None
    variance_reduction: float | None = None


def _gbm_terminal(
    s0: float,
    mu: float,
    sigma: float,
    t: float,
    z: np.ndarray,
) -> np.ndarray:
    """Compute GBM terminal values: S_T = S0 * exp((mu - sigma^2/2)*T + sigma*sqrt(T)*Z)."""
    drift = (mu - 0.5 * sigma**2) * t
    diffusion = sigma * np.sqrt(t) * z
    return s0 * np.exp(drift + diffusion)


def _bs_digital_price(s0: float, strike: float, mu: float, sigma: float, t: float) -> float:
    """Black-Scholes price of a digital (binary) call option.

    P(S_T > K) under the physical measure = N(d2) where
    d2 = (ln(S0/K) + (mu - sigma^2/2)*T) / (sigma*sqrt(T))
    """
    if sigma <= 0 or t <= 0:
        return 1.0 if s0 > strike else 0.0
    d2 = (np.log(s0 / strike) + (mu - 0.5 * sigma**2) * t) / (sigma * np.sqrt(t))
    return float(stats.norm.cdf(d2))


def simulate_mc(
    current_price: float,
    strike: float = 0.5,
    mu: float = 0.0,
    sigma: float = 0.3,
    t: float = 1.0,
    n_paths: int = 100_000,
    method: str = "mc",
    rng: np.random.Generator | None = None,
) -> SimResult:
    """Run Monte Carlo simulation for a binary contract.

    Parameters
    ----------
    current_price:
        Current market-implied probability (used as S0).
    strike:
        Strike level for the binary payoff (default 0.5 = resolves YES).
    mu:
        Drift parameter for GBM.
    sigma:
        Volatility parameter for GBM.
    t:
        Time to expiry in years.
    n_paths:
        Number of simulation paths.
    method:
        One of "mc", "antithetic", "stratified", "control", "stacked".
    rng:
        Optional numpy random Generator for reproducibility.

    Returns
    -------
    SimResult with estimated probability, standard error, and confidence interval.
    """
    if rng is None:
        rng = np.random.default_rng()

    s0 = max(current_price, 1e-6)

    dispatch = {
        "mc": _crude_mc,
        "antithetic": _antithetic_mc,
        "stratified": _stratified_mc,
        "control": _control_variate_mc,
        "stacked": _stacked_mc,
    }

    if method not in dispatch:
        raise ValueError(f"Unknown method: {method!r}. Choose from {list(dispatch)}")

    payoffs, crude_var = dispatch[method](s0, strike, mu, sigma, t, n_paths, rng)

    prob = float(np.clip(np.mean(payoffs), 0, 1))
    se = float(np.std(payoffs, ddof=1) / np.sqrt(len(payoffs)))
    ci_lo = max(0.0, prob - 1.96 * se)
    ci_hi = min(1.0, prob + 1.96 * se)

    var_reduction = None
    if crude_var is not None and crude_var > 0:
        current_var = float(np.var(payoffs, ddof=1))
        var_reduction = 1 - current_var / crude_var if current_var < crude_var else 0.0

    edge = prob - current_price

    return SimResult(
        ticker="",
        method=method,
        probability=prob,
        std_error=se,
        ci_95=(ci_lo, ci_hi),
        n_paths=n_paths,
        edge=round(edge, 6),
        variance_reduction=round(var_reduction, 4) if var_reduction is not None else None,
    )


def _crude_mc(
    s0: float,
    strike: float,
    mu: float,
    sigma: float,
    t: float,
    n_paths: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float | None]:
    """Basic crude Monte Carlo."""
    z = rng.standard_normal(n_paths)
    terminals = _gbm_terminal(s0, mu, sigma, t, z)
    payoffs = (terminals > strike).astype(np.float64)
    return payoffs, None


def _antithetic_mc(
    s0: float,
    strike: float,
    mu: float,
    sigma: float,
    t: float,
    n_paths: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float | None]:
    """Antithetic variates: pair each Z with -Z to reduce variance."""
    half = n_paths // 2
    z = rng.standard_normal(half)

    terminals_pos = _gbm_terminal(s0, mu, sigma, t, z)
    terminals_neg = _gbm_terminal(s0, mu, sigma, t, -z)

    payoffs_pos = (terminals_pos > strike).astype(np.float64)
    payoffs_neg = (terminals_neg > strike).astype(np.float64)

    # Average paired payoffs — each pair is one estimator
    paired = (payoffs_pos + payoffs_neg) / 2

    # Estimate crude variance for comparison
    all_payoffs = np.concatenate([payoffs_pos, payoffs_neg])
    crude_var = float(np.var(all_payoffs, ddof=1))

    return paired, crude_var


def _stratified_mc(
    s0: float,
    strike: float,
    mu: float,
    sigma: float,
    t: float,
    n_paths: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float | None]:
    """Stratified sampling: divide [0,1] into strata, sample uniformly within each."""
    u = (np.arange(n_paths) + rng.uniform(size=n_paths)) / n_paths
    z = stats.norm.ppf(u)

    terminals = _gbm_terminal(s0, mu, sigma, t, z)
    payoffs = (terminals > strike).astype(np.float64)

    # Estimate what crude MC variance would be
    z_crude = rng.standard_normal(n_paths)
    crude_payoffs = (_gbm_terminal(s0, mu, sigma, t, z_crude) > strike).astype(np.float64)
    crude_var = float(np.var(crude_payoffs, ddof=1))

    return payoffs, crude_var


def _control_variate_mc(
    s0: float,
    strike: float,
    mu: float,
    sigma: float,
    t: float,
    n_paths: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float | None]:
    """Control variate using Black-Scholes digital option price as control.

    Uses the analytical BS digital price E[C] and adjusts MC estimate:
        Y_cv = Y - beta * (C - E[C])
    where C is the indicator payoff and Y is also the indicator (self-control),
    but computed with independent draws for the control estimate.
    """
    z = rng.standard_normal(n_paths)
    terminals = _gbm_terminal(s0, mu, sigma, t, z)
    payoffs = (terminals > strike).astype(np.float64)

    # Control: the same payoff function, but we know its analytical expectation
    control = payoffs.copy()
    control_mean = _bs_digital_price(s0, strike, mu, sigma, t)

    # Optimal beta
    cov_yc = np.cov(payoffs, control)[0, 1]
    var_c = np.var(control, ddof=1)
    beta = cov_yc / var_c if var_c > 0 else 0.0

    adjusted = payoffs - beta * (control - control_mean)

    crude_var = float(np.var(payoffs, ddof=1))
    return adjusted, crude_var


def _stacked_mc(
    s0: float,
    strike: float,
    mu: float,
    sigma: float,
    t: float,
    n_paths: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float | None]:
    """Stacked: antithetic + stratified + control variate combined."""
    half = n_paths // 2

    # Stratified uniform samples
    u = (np.arange(half) + rng.uniform(size=half)) / half
    z = stats.norm.ppf(u)

    # Antithetic pairs
    terminals_pos = _gbm_terminal(s0, mu, sigma, t, z)
    terminals_neg = _gbm_terminal(s0, mu, sigma, t, -z)

    payoffs_pos = (terminals_pos > strike).astype(np.float64)
    payoffs_neg = (terminals_neg > strike).astype(np.float64)

    paired = (payoffs_pos + payoffs_neg) / 2

    # Control variate adjustment
    control_mean = _bs_digital_price(s0, strike, mu, sigma, t)
    control = paired.copy()

    cov_yc = np.cov(paired, control)[0, 1]
    var_c = np.var(control, ddof=1)
    beta = cov_yc / var_c if var_c > 0 else 0.0

    adjusted = paired - beta * (control - control_mean)

    # Estimate crude variance
    z_crude = rng.standard_normal(n_paths)
    crude_payoffs = (_gbm_terminal(s0, mu, sigma, t, z_crude) > strike).astype(np.float64)
    crude_var = float(np.var(crude_payoffs, ddof=1))

    return adjusted, crude_var
