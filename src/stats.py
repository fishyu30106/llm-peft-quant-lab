"""Statistical tools for paired binary outcomes (e.g. per-example exact-match).

All functions are pure Python + NumPy; SciPy is optional and only used for the
Yates-corrected chi-square McNemar p-value. Implementations here are
deliberately self-contained so that ``tests/`` can validate them against SciPy
as an independent oracle.

Notation for a pair of models ``(A, B)`` evaluated on the same examples::

    a = both correct        b = A correct, B wrong ("A only")
    c = B correct, A wrong  d = both wrong
    n = a + b + c + d

The signed difference is ``delta = p_B - p_A = (c - b) / n``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "mcnemar_exact",
    "mcnemar_chi2",
    "paired_counts",
    "paired_diff_ci_wald",
    "paired_diff_ci_score",
    "tost",
    "BootstrapResampler",
    "norm_cdf",
    "norm_sf",
    "norm_ppf",
]


# ---------------------------------------------------------------------------
# Standard normal helpers (no SciPy dependency)
# ---------------------------------------------------------------------------
def norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def norm_ppf(p: float) -> float:
    """Inverse normal CDF (Acklam's rational approximation + one Newton step)."""
    if not 0.0 < p < 1.0:
        raise ValueError("norm_ppf requires 0 < p < 1")
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00)
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    elif p <= phigh:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    else:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    # One Halley refinement step brings the error down to ~1e-15.
    e = norm_cdf(x) - p
    u = e * math.sqrt(2 * math.pi) * math.exp(x * x / 2.0)
    return x - u / (1 + x * u / 2.0)


# ---------------------------------------------------------------------------
# 2x2 paired contingency table
# ---------------------------------------------------------------------------
def paired_counts(
    a_correct: Sequence[Optional[bool]], b_correct: Sequence[Optional[bool]]
) -> Dict[str, int]:
    """Build the paired 2x2 table from two aligned correctness vectors."""
    if len(a_correct) != len(b_correct):
        raise ValueError("a_correct and b_correct must have the same length")
    a = b = c = d = 0
    for x, y in zip(a_correct, b_correct):
        if x is None or y is None:
            continue
        if x and y:
            a += 1
        elif x:
            b += 1
        elif y:
            c += 1
        else:
            d += 1
    return {"both_correct": a, "a_only_correct": b, "b_only_correct": c, "both_wrong": d}


def mcnemar_exact(b_only: int, a_only: int) -> Optional[float]:
    """Two-sided exact McNemar test (exact binomial on discordant pairs).

    The null distribution of the number of ``a_only`` among ``n = a_only +
    b_only`` discordant pairs is Binomial(n, 0.5); the p-value is the
    probability of a split at least as imbalanced as the observed one. Returns
    ``None`` when there are no discordant pairs (the test is undefined).
    """
    n = b_only + a_only
    if n == 0:
        return None
    k = min(b_only, a_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def mcnemar_chi2(b_only: int, a_only: int) -> Optional[float]:
    """Yates-corrected chi-square McNemar p-value (asymptotic; needs SciPy)."""
    n = b_only + a_only
    if n == 0:
        return None
    try:
        from scipy.stats import chi2
    except ImportError:  # pragma: no cover - depends on environment
        return None
    statistic = (abs(b_only - a_only) - 1.0) ** 2 / n
    return float(chi2.sf(statistic, df=1))


# ---------------------------------------------------------------------------
# Confidence intervals for a paired difference of proportions
# ---------------------------------------------------------------------------
def _delta_hat(a: int, b: int, c: int, d: int) -> Tuple[float, int]:
    n = a + b + c + d
    if n <= 0:
        raise ValueError("empty contingency table")
    return (c - b) / n, n


def _wald_var(a: int, b: int, c: int, d: int) -> float:
    """Variance of the paired difference estimate (Tango 1998, eq. for V_delta)."""
    _, n = _delta_hat(a, b, c, d)
    return (b + c - (b - c) ** 2 / n) / (n * n)


def paired_diff_ci_wald(
    a: int, b: int, c: int, d: int, alpha: float = 0.05
) -> Dict[str, float]:
    """Normal-approximation CI for ``p_B - p_A`` using the paired variance."""
    est, _ = _delta_hat(a, b, c, d)
    se = math.sqrt(_wald_var(a, b, c, d))
    half = norm_ppf(1 - alpha / 2) * se
    return {"delta": est, "se": se, "lower": est - half, "upper": est + half,
            "alpha": alpha}


def _tango_e(delta: float, a: int, b: int, c: int, d: int) -> float:
    """Constrained MLE of ``p_A_only + p_B_only`` given ``p_B - p_A = delta``.

    Root of ``N e^2 - (n1 + (b - c) delta) e + (b - c) delta - (a + d) delta^2 = 0``
    that lies in ``(|delta|, 1)`` (Tango 1998, Statistics in Medicine 17:891-899).
    """
    n = a + b + c + d
    n1 = b + c
    bq = n1 + (b - c) * delta
    cq = (b - c) * delta - (a + d) * delta * delta
    disc = max(bq * bq - 4 * n * cq, 0.0)
    root = math.sqrt(disc)
    lo = abs(delta)
    for e in ((bq + root) / (2 * n), (bq - root) / (2 * n)):
        if lo < e < 1.0:
            return e
    # Degenerate boundary: clamp to the admissible interval.
    return min(max((bq + root) / (2 * n), lo + 1e-12), 1.0 - 1e-12)


def _score_z2(delta: float, a: int, b: int, c: int, d: int) -> float:
    """Squared score statistic for H0: p_B - p_A = delta (efficient score)."""
    n = a + b + c + d
    e = _tango_e(delta, a, b, c, d)
    var = n * (e - delta * delta)
    if var <= 0:
        return float("inf")
    num = b - c - n * delta
    return num * num / var


def _search_root(
    fn, start: float, bound: float, steps: int = 200
) -> float:
    """Find the first crossing of ``fn`` (negative at ``start``) toward ``bound``.

    Scans outward from ``start`` in geometric steps until ``fn > 0`` and then
    bisects the bracketing interval. If the crossing is not reached before
    ``bound``, ``bound`` itself is returned.
    """
    if fn(bound) <= 0:
        return bound
    prev = start
    span = bound - start
    for i in range(1, steps + 1):
        x = start + span * (i / steps) ** 2  # denser near start
        x = min(max(x, min(start, bound)), max(start, bound))
        if fn(x) > 0:
            lo, hi = prev, x
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if fn(mid) > 0:
                    hi = mid
                else:
                    lo = mid
            return 0.5 * (lo + hi)
        prev = x
    return bound


def paired_diff_ci_score(
    a: int, b: int, c: int, d: int, alpha: float = 0.05
) -> Dict[str, float]:
    """Tango's score CI for ``delta = p_B - p_A`` (difference of paired proportions).

    Tango's statistic is written for ``p_A - p_B``, i.e. it inverts
    ``(b - c - N delta')^2 / (N (e(delta') - delta'^2))`` with ``e`` the
    constrained MLE; the resulting interval is mirrored onto ``delta``.
    Recommended over the Wald interval for paired proportions (coverage stays
    close to nominal for moderate discordant counts).
    """
    n = a + b + c + d
    if n <= 0:
        raise ValueError("empty contingency table")
    est = (c - b) / n
    crit = norm_ppf(1 - alpha / 2) ** 2

    def g(delta_ab: float) -> float:  # delta_ab = p_A - p_B = -delta
        return _score_z2(delta_ab, a, b, c, d) - crit

    est_ab = -est
    lo_ab = _search_root(g, est_ab, -1.0 + 1e-9)
    hi_ab = _search_root(g, est_ab, 1.0 - 1e-9)
    return {"delta": est, "lower": -hi_ab, "upper": -lo_ab, "alpha": alpha}


def tost(
    a: int,
    b: int,
    c: int,
    d: int,
    margin: float,
    alpha: float = 0.05,
    method: str = "score",
) -> Dict[str, Any]:
    """Two one-sided tests for equivalence of ``p_B`` and ``p_A`` within ``(-margin, +margin)``.

    ``method="score"`` uses Tango's efficient score statistic; ``method="wald"``
    uses the paired normal approximation. Equivalence is declared when
    ``p_tost < alpha``, which is equivalent to the ``1 - 2*alpha`` CI being
    contained in ``(-margin, +margin)``.
    """
    if margin <= 0:
        raise ValueError("margin must be positive")
    if method not in ("score", "wald"):
        raise ValueError("method must be 'score' or 'wald'")
    est, n = _delta_hat(a, b, c, d)
    if method == "score":
        # The score statistic is written for delta' = p_A - p_B = -delta.
        def z_ab(delta_ab: float) -> float:
            e = _tango_e(delta_ab, a, b, c, d)
            sd = math.sqrt(max(n * (e - delta_ab * delta_ab), 1e-300))
            return (b - c - n * delta_ab) / sd

        # H0: delta = -margin  <=>  delta' = +margin ; H0: delta = +margin <=> delta' = -margin
        p_low, p_high = norm_cdf(z_ab(margin)), norm_sf(z_ab(-margin))
    else:
        se = math.sqrt(max(_wald_var(a, b, c, d), 1e-300))
        z_low, z_high = (est + margin) / se, (est - margin) / se
        p_low, p_high = norm_sf(z_low), norm_cdf(z_high)
    p_tost = max(p_low, p_high)
    return {
        "delta": est,
        "margin": margin,
        "alpha": alpha,
        "method": method,
        "p_lower": p_low,
        "p_upper": p_high,
        "p_tost": p_tost,
        "equivalent": bool(p_tost < alpha),
    }


# ---------------------------------------------------------------------------
# Nonparametric bootstrap over evaluation examples
# ---------------------------------------------------------------------------
class BootstrapResampler:
    """Percentile-bootstrap CIs with one fixed resample index matrix.

    A single ``(n_resamples, n)`` index matrix is drawn once from a seeded
    generator and reused for every statistic, so per-model means and paired
    deltas are computed on identical resamples and the whole analysis is
    reproducible for a given seed.
    """

    def __init__(self, n: int, n_resamples: int = 10000, seed: int = 42) -> None:
        if n <= 0:
            raise ValueError("n must be a positive integer")
        if n_resamples <= 0:
            raise ValueError("n_resamples must be a positive integer")
        self.n = int(n)
        self.n_resamples = int(n_resamples)
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        self.indices = rng.integers(0, self.n, size=(self.n_resamples, self.n), dtype=np.int32)

    def _resampled(self, values: Sequence[float]) -> np.ndarray:
        x = np.asarray(values, dtype=np.float64)
        if x.ndim != 1 or x.shape[0] != self.n:
            raise ValueError(f"expected a 1-D array of length {self.n}, got shape {x.shape}")
        out = np.empty(self.n_resamples, dtype=np.float64)
        rows = max(1, 2_000_000 // self.n)  # keep the gathered block small
        for start in range(0, self.n_resamples, rows):
            block = self.indices[start : start + rows]
            out[start : start + rows] = x[block].mean(axis=1)
        return out

    @staticmethod
    def percentile_ci(
        stats: np.ndarray, alpha: float = 0.05
    ) -> Tuple[float, float]:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        lo, hi = np.percentile(stats, [100.0 * alpha / 2, 100.0 * (1 - alpha / 2)])
        return float(lo), float(hi)

    def mean_ci(
        self, values: Sequence[float], alpha: float = 0.05
    ) -> Dict[str, float]:
        """CI for the mean of ``values`` (use 0/1 indicators for a proportion)."""
        stats = self._resampled(values)
        lo, hi = self.percentile_ci(stats, alpha)
        return {"mean": float(np.mean(values)), "lower": lo, "upper": hi, "alpha": alpha}

    def delta_ci(
        self, a: Sequence[float], b: Sequence[float], alpha: float = 0.05
    ) -> Dict[str, float]:
        """CI for ``mean(b) - mean(a)`` on identical resamples (paired)."""
        if len(a) != len(b):
            raise ValueError("a and b must have the same length")
        a_arr, b_arr = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        return self.mean_ci(b_arr - a_arr, alpha)
