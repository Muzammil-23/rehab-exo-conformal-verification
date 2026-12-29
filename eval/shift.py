"""RQ3 density ratios and weighted split conformal (Tibshirani et al., 2019).

The source is plant.patient.sample_batch(regime="full"). Both targets leave
all patient axes except k_s unchanged. The identical independent device-nuisance
distributions cancel analytically in p_target/p_cal. Integrating over the same
device law preserves P(y | x_patient) for a fixed controller and target.
"""

from bisect import bisect_left
from itertools import accumulate

import numpy as np

from eval.conformal import _confidence, _vector, conformal_quantile, diagnostics
from eval.datasets import PATIENT_BOUNDS, spasticity_strata, tag_patient_coords
from plant.params import PATIENT_AXES


def severe_spasticity_tertile(k_s):
    """shift_test ratio 3 I[k_s >= 0.9866666666666666] on the full GUM box.

    The target is uniform from the second dataset cutoff through 1.45 inclusive.
    """
    return 3.0 * (spasticity_strata(k_s) == "severe")


def smooth_severe_tilt(k_s, beta=3.0):
    """Return exp(beta*u)/Z for full-box normalized gain u in [0,1].

    Z = expm1(beta)/beta, or 1 at beta=0. Center the exponential at its
    maximum to avoid overflow. Reject slopes losing positive full-box support
    in float64. Negative beta tilts toward lower gains.
    """
    spasticity_strata(k_s)  # Validate against the source support.
    low, high = PATIENT_BOUNDS["k_s"]
    u = (np.asarray(k_s, dtype=float) - low) / (high - low)
    if not np.isfinite(beta):
        raise ValueError("beta must be finite")
    if beta == 0:
        return np.ones_like(u)
    b = abs(float(beta))
    peak = b / -np.expm1(-b)
    if np.log(peak) - b < np.log(np.nextafter(0.0, 1.0)):
        raise ValueError("beta too large for strictly positive full-box weights")
    offset = u - 1 if beta > 0 else -u
    return np.exp(np.log(peak) + b * offset)


def _weights(values, name, n=None):
    w = _vector(values, name, n)
    if np.any(w < 0):
        raise ValueError(f"{name} must be nonnegative")
    return w


def effective_sample_size(weights):
    """Kish ESS (sum w)^2 / sum(w^2), with zero for no supported rows."""
    w = _weights(weights, "weights")
    if not np.any(w):
        return 0.0
    scaled = w / w.max()
    return float(scaled.sum() ** 2 / (scaled @ scaled))


def weighted_conformal_quantile(scores, w_cal, w_test, alpha=0.05):
    """Weighted lower quantile with the query atom at +infinity.

    For W=sum(w_cal), target cumulative mass is (1-alpha)*(W+w_test).
    A zero query has no atom. With no positive calibration mass return +inf,
    including the undefined all-zero case. Negative or nonfinite weights and
    nonfinite scores are invalid. Accept one query or a vector of queries.

    Scale all binary64 masses to exact integers in a common power-of-two unit.
    Unlike floating prefix sums this retains even subnormal masses alongside
    maximal weights and resolves exact CDF equalities without a tolerance.
    Sort once, then binary search each query in the same prefix sums.
    """
    confidence = _confidence(alpha)
    s = _vector(scores, "scores")
    cal = _weights(w_cal, "w_cal", len(s))
    query = np.asarray(w_test, dtype=float)
    test = _weights(np.atleast_1d(query), "w_test")
    ratios = [float(x).as_integer_ratio() for x in np.concatenate((cal, test))]
    unit = max((den for _, den in ratios), default=1)
    masses = [num * (unit // den) for num, den in ratios]
    order = np.argsort(s)
    cumulative = list(accumulate(masses[i] for i in order))
    total = cumulative[-1] if cumulative else 0
    result = np.full(len(test), np.inf)
    if total:
        a, b = confidence.numerator, confidence.denominator
        for j, mass in enumerate(masses[len(s):]):
            threshold = ((total + mass) * a + b - 1) // b
            if threshold <= total:
                result[j] = s[order[bisect_left(cumulative, threshold)]]
    return float(result[0]) if query.ndim == 0 else result


def compare_shift(surrogate, cal_coords, cal_y, test_coords, test_y, *,
                  shift=severe_spasticity_tertile, alpha=0.05, full_box_test=False):
    """Compare pooled split and query-weighted intervals on the same target.

    shift maps a vector of k_s to likelihood ratios. Default evaluation assumes
    independent target draws (shift_test for the severe tertile). To estimate
    target metrics from the existing full-box test split, set full_box_test=True
    and use e.g. shift=smooth_severe_tilt. Those metrics are self-normalized
    importance estimates. Prediction always uses the actual query ratio.
    """
    def ratios(coords):
        tag_patient_coords(coords)
        gains = np.asarray(coords)[:, PATIENT_AXES.index("k_s")]
        return _weights(shift(gains), "density ratios", len(coords))

    w_cal, w_test = ratios(cal_coords), ratios(test_coords)
    if not full_box_test and np.any(w_test <= 0):
        raise ValueError("Target test rows must have positive target density")
    weights = w_test if full_box_test else None
    scores = surrogate.scores(cal_coords, cal_y)
    pooled = conformal_quantile(scores, alpha)
    weighted = weighted_conformal_quantile(scores, w_cal, w_test, alpha)

    def report(q):
        pred = surrogate.intervals(test_coords, q)
        return diagnostics(test_coords, test_y, pred, weights=weights)

    return {
        "ess": effective_sample_size(w_cal),
        "test_ess": effective_sample_size(w_test) if full_box_test else float(len(w_test)),
        "unweighted": report(pooled),
        "weighted": report(weighted),
    }
