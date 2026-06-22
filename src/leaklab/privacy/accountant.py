"""The privacy accountant: turn a noisy training run into a formal (epsilon, delta) guarantee.

This is the "provable privacy" half of LeakLab. DP-SGD adds calibrated noise on
every step; on its own that noise means nothing until you can say *how much*
privacy it buys. The accountant is the bookkeeping that answers that, in the
language of differential privacy: after T noisy steps, the whole training run
satisfies (epsilon, delta)-DP, where epsilon is the privacy budget (smaller is
more private) and delta is a small slack probability.

I implement this through Renyi Differential Privacy (RDP), which is the standard
modern way to account for DP-SGD because it composes by simple addition. The plan
is the textbook one:

  1. One DP-SGD step is a *subsampled Gaussian mechanism* (sample a minibatch with
     rate q, then add Gaussian noise with multiplier sigma). Compute its RDP at a
     range of orders.
  2. T steps compose: the total RDP at each order is just T times the per-step RDP.
  3. Convert the total RDP back to an (epsilon, delta) guarantee and report the best
     (smallest epsilon) order.

The per-step bound I use is the well-known upper bound for the subsampled Gaussian
mechanism (Wang, Balle & Kasiviswanathan, 2019) evaluated at integer orders. It is
a valid upper bound, so the epsilon it reports is conservative (never optimistic),
which is the safe direction for a privacy claim. A production accountant (for
example Opacus) uses fractional orders and a tighter numeric bound; the shape and
the meaning are identical, and this version is transparent enough to read top to
bottom. Everything is computed in log space so it stays numerically stable even at
high orders.

Nothing here touches data. It is pure arithmetic over (sigma, q, T, delta).
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

# Integer RDP orders we search over. Higher orders tighten the guarantee for small
# epsilon but can overflow the bound for very noisy mechanisms, so we keep a spread
# and let the conversion pick the best one.
DEFAULT_ORDERS: Tuple[int, ...] = tuple(range(2, 65))


def _log_binom(n: int, k: int) -> float:
    """log of the binomial coefficient C(n, k), via log-gamma so it never overflows."""
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _logsumexp(values: Sequence[float]) -> float:
    """Stable log(sum(exp(values))) so the binomial sum below cannot overflow."""
    arr = np.asarray(values, dtype=np.float64)
    m = float(arr.max())
    if not np.isfinite(m):
        return m
    return m + float(np.log(np.sum(np.exp(arr - m))))


def rdp_subsampled_gaussian_step(q: float, sigma: float, order: int) -> float:
    """RDP of ONE subsampled-Gaussian step at a single integer order.

    q is the per-step sampling rate (lot size / dataset size), sigma is the noise
    multiplier (noise std divided by the gradient clip norm), and ``order`` is the
    Renyi order alpha. Returns the per-step RDP epsilon at that order.

    This is the binomial upper bound:
        eps(alpha) <= (1 / (alpha - 1)) * log( sum_{l=0}^{alpha}
                         C(alpha, l) (1 - q)^{alpha - l} q^l exp( l(l-1) / (2 sigma^2) ) )
    The l = 0 and l = 1 terms contribute no exponential blow-up; the higher terms
    are what make a larger sampling rate cost more privacy.
    """
    if q == 0.0:
        return 0.0
    if q == 1.0:
        # No subsampling: the plain Gaussian mechanism, eps(alpha) = alpha / (2 sigma^2).
        return order / (2.0 * sigma * sigma)
    if sigma <= 0.0:
        return math.inf

    log_terms: List[float] = []
    for l in range(order + 1):
        log_coeff = (
            _log_binom(order, l)
            + l * math.log(q)
            + (order - l) * math.log1p(-q)
        )
        log_terms.append(log_coeff + (l * (l - 1)) / (2.0 * sigma * sigma))
    return _logsumexp(log_terms) / (order - 1)


def compute_rdp(q: float, sigma: float, steps: int, orders: Sequence[int]) -> np.ndarray:
    """Total RDP after ``steps`` subsampled-Gaussian steps, at each order.

    RDP composes by addition, so T identical steps is just T times the per-step
    value. Returns one RDP epsilon per order, aligned with ``orders``.
    """
    per_step = np.array([rdp_subsampled_gaussian_step(q, sigma, a) for a in orders], dtype=np.float64)
    return per_step * float(steps)


def rdp_to_epsilon(rdp: np.ndarray, orders: Sequence[int], delta: float) -> Tuple[float, int]:
    """Convert a curve of RDP values into a single (epsilon, delta) guarantee.

    For each order alpha we have eps(delta) <= rdp(alpha) + log(1/delta)/(alpha - 1),
    and we report the order that gives the smallest epsilon. This is the standard
    (slightly conservative) RDP-to-DP conversion.
    """
    orders_arr = np.asarray(orders, dtype=np.float64)
    eps = rdp + math.log(1.0 / delta) / (orders_arr - 1.0)
    best_idx = int(np.argmin(eps))
    return float(eps[best_idx]), int(orders_arr[best_idx])


def compute_epsilon(
    steps: int,
    sample_rate: float,
    noise_multiplier: float,
    delta: float,
    orders: Optional[Sequence[int]] = None,
) -> Tuple[float, int]:
    """The function you actually call: (steps, q, sigma, delta) -> (epsilon, best order).

    A noise_multiplier of 0 means no privacy, which is infinite epsilon. We return
    that explicitly so callers can label the "no privacy" run honestly rather than
    crashing.
    """
    if noise_multiplier <= 0.0:
        return math.inf, 0
    orders = list(orders) if orders is not None else list(DEFAULT_ORDERS)
    rdp = compute_rdp(sample_rate, noise_multiplier, steps, orders)
    return rdp_to_epsilon(rdp, orders, delta)


def find_noise_multiplier(
    target_epsilon: float,
    steps: int,
    sample_rate: float,
    delta: float,
    orders: Optional[Sequence[int]] = None,
    tolerance: float = 0.01,
    sigma_bounds: Tuple[float, float] = (0.3, 200.0),
) -> float:
    """Binary-search the noise multiplier that achieves a target epsilon.

    This is what lets the rest of LeakLab say "train this model at epsilon = 8" and
    have the trainer pick the right sigma. Epsilon is monotonically decreasing in
    sigma, so a bisection converges quickly. Raises if the target cannot be reached
    inside the search bounds.
    """
    lo, hi = sigma_bounds
    eps_hi, _ = compute_epsilon(steps, sample_rate, lo, delta, orders)  # small sigma -> large eps
    eps_lo, _ = compute_epsilon(steps, sample_rate, hi, delta, orders)  # large sigma -> small eps
    if eps_hi < target_epsilon:
        # Even the least noise already beats the target; return the floor.
        return lo
    if eps_lo > target_epsilon:
        raise ValueError(
            f"Cannot reach epsilon={target_epsilon} within sigma<= {hi}; "
            f"the budget is too strict for {steps} steps at sample rate {sample_rate}."
        )
    for _ in range(60):
        mid = math.sqrt(lo * hi)  # geometric midpoint: sigma spans orders of magnitude
        eps_mid, _ = compute_epsilon(steps, sample_rate, mid, delta, orders)
        if abs(eps_mid - target_epsilon) <= tolerance:
            return mid
        if eps_mid > target_epsilon:
            lo = mid  # need more noise
        else:
            hi = mid  # can afford less noise
    return math.sqrt(lo * hi)
