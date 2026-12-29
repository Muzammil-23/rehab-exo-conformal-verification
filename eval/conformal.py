"""Split conformal intervals for one controller, target and spec level at a time.

Use patient_matrix() or patient_coords in PATIENT_AXES order. Supply either a
MarginResult from eval.spec_margin or the corresponding signed margin vector.
For worst-case targets, take each sub-margin's minimum across tasks first.
Use the same level and target reduction on all splits. Only fit_surrogate fits
estimators. Calibration and prediction never update them.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from eval.datasets import SPASTICITY_LABELS, tag_patient_coords
from eval.spec_margin import SPEC_LIMITS, MarginResult

CONFIDENCE_LEVELS = (0.80, 0.85, 0.90, 0.95, 0.99)
CALIBRATION_SIZES = (100, 250, 500, 1000)
_CONSTRAINTS = ("m_rom", "m_track", "m_int")


def _vector(values, name, n=None):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or (n is not None and len(a) != n) or not np.isfinite(a).all():
        raise ValueError(f"Expected finite {name} vector of length {n if n is not None else 'n'}")
    return a


def _target(y, n):
    return _vector(y.margin if isinstance(y, MarginResult) else y, "margin", n)


def _confidence(alpha):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    # Decimal input semantics avoid an extra order statistic at integer ranks.
    return 1 - Fraction(str(alpha))


def conformal_quantile(scores, alpha=0.05):
    """One-indexed ceil((n+1)(1-alpha)), with an extra point at +infinity."""
    values = _vector(scores, "scores")
    k = ceil((len(values) + 1) * _confidence(alpha))
    if k > len(values):
        return np.inf
    return float(np.partition(values, k - 1)[k - 1])


def classify_intervals(lower, upper):
    """A zero lower endpoint passes. A zero upper endpoint cannot certify failure."""
    lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if (lo.shape != hi.shape or np.any(~(lo <= hi))
            or np.any(np.isposinf(lo) | np.isneginf(hi))):
        raise ValueError("Invalid interval bounds")
    return np.where(lo >= 0, "certified_safe",
                    np.where(hi < 0, "certified_unsafe", "uncertain"))


@dataclass(frozen=True)
class Prediction:
    predictions: np.ndarray
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray

    @property
    def decision_labels(self):
        return classify_intervals(self.lower_bounds, self.upper_bounds)


@dataclass(frozen=True)
class Surrogate:
    """Fitted on surrogate_fit only. A missing scale model means unit scale."""
    level: str
    scaler: StandardScaler
    mean_model: RandomForestRegressor
    scale_model: RandomForestRegressor | None
    eps: float

    def _components(self, coords):
        tag_patient_coords(coords)
        features = self.scaler.transform(coords)
        mu = self.mean_model.predict(features)
        scale = np.ones_like(mu)
        if self.scale_model is not None:
            scale = np.maximum(self.scale_model.predict(features), self.eps)
        return mu, scale

    def scores(self, coords, y):
        """s_i = |y_i - mu(x_i)| / max(sigma(x_i), eps), or raw absolute error."""
        mu, scale = self._components(coords)
        return np.abs(_target(y, len(mu)) - mu) / scale

    def intervals(self, coords, q_hat):
        """Invert scalar or per-row nonnegative thresholds as mu +/- scale*q_hat."""
        mu, scale = self._components(coords)
        q = np.asarray(q_hat, dtype=float)
        if q.shape not in ((), mu.shape) or not np.all(q >= 0):
            raise ValueError("Expected a nonnegative scalar or one threshold per row")
        radius = scale * q
        return Prediction(mu, mu - radius, mu + radius)


def fit_surrogate(coords, y, *, level="nominal", score="homoscedastic", eps=1e-6, seed=0):
    """Pass only surrogate_fit. Level identifies labels already scored via spec_margin.

    For heteroscedastic scores, learn local absolute error from out-of-bag
    residuals within surrogate_fit. The scale floor keeps inversion well-defined.
    Both regressors see the same five standardized patient features only.
    """
    level = level.lower()
    if level not in SPEC_LIMITS or score not in ("homoscedastic", "heteroscedastic"):
        raise ValueError("Unknown specification level or score")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    tag_patient_coords(coords)
    target = _target(y, len(coords))
    adaptive = score == "heteroscedastic"
    if len(target) < 2:
        raise ValueError("Need at least two surrogate_fit patients")
    scaler = StandardScaler().fit(coords)
    features = scaler.transform(coords)
    mean = RandomForestRegressor(n_estimators=128, min_samples_leaf=2,
                                 oob_score=adaptive, random_state=seed).fit(features, target)
    scale = None
    if adaptive:
        errors = np.abs(target - mean.oob_prediction_)
        scale = RandomForestRegressor(n_estimators=96, min_samples_leaf=12,
                                      random_state=seed).fit(features, errors)
    return Surrogate(level, scaler, mean, scale, eps)


@dataclass(frozen=True)
class CalibratedModel:
    surrogate: Surrogate
    alpha: float
    q_hat: float | dict[str, float]

    def predict(self, coords):
        q = self.q_hat
        if isinstance(q, dict):
            groups = tag_patient_coords(coords)["spasticity_strata"]
            q = np.array([q[g] for g in groups])
        return self.surrogate.intervals(coords, q)


def _calibrated(surrogate, scores, groups, alpha):
    if groups is None:
        q = conformal_quantile(scores, alpha)
    else:
        q = {g: conformal_quantile(scores[groups == g], alpha) for g in SPASTICITY_LABELS}
    return CalibratedModel(surrogate, alpha, q)


def calibrate(surrogate, coords, y, *, alpha=0.05, mondrian=False):
    """Use calibration only. Each Mondrian group gets its own rank, even if empty."""
    scores = surrogate.scores(coords, y)
    groups = tag_patient_coords(coords)["spasticity_strata"] if mondrian else None
    return _calibrated(surrogate, scores, groups, alpha)


def calibration_sweep(surrogate, coords, y, *, mondrian=False, repeats=1, seed=0):
    """Yield (repeat, n_cal, confidence, model) with nested random prefixes.

    Each repetition shares one permutation across all sizes and confidences.
    Reuse the seed across controllers and levels for paired comparisons.
    """
    if repeats < 1 or len(coords) < max(CALIBRATION_SIZES):
        raise ValueError("Expected positive repeats and at least 1000 calibration rows")
    scores = surrogate.scores(coords, y)
    groups = tag_patient_coords(coords)["spasticity_strata"] if mondrian else None
    rng = np.random.default_rng(seed)
    for rep in range(repeats):
        order = rng.permutation(len(scores))
        for n in CALIBRATION_SIZES:
            idx = order[:n]
            subset = None if groups is None else groups[idx]
            for confidence in CONFIDENCE_LEVELS:
                alpha = float(1 - Fraction(str(confidence)))
                yield rep, n, confidence, _calibrated(surrogate, scores[idx], subset, alpha)


def _probabilities(n, weights):
    if not n:
        raise ValueError("Expected at least one evaluation row")
    if weights is None:
        return np.full(n, 1 / n)
    w = _vector(weights, "weights", n)
    if np.any(w < 0) or not np.any(w > 0):
        raise ValueError("Need nonnegative weights with positive total mass")
    scaled = w / w.max()
    return scaled / scaled.sum()


def constraint_breakdown(margins, *, weights=None):
    """Percentages among failures. Primary ties use ROM, tracking, interaction order.

    any_violation_pct counts each violated constraint, including overlaps.
    overlap_pct gives the percentage violating at least two constraints.
    Rates with no failure mass are undefined (None).
    """
    y = _vector(margins.margin, "margin")
    parts = np.column_stack([_vector(getattr(margins, k), k, len(y)) for k in _CONSTRAINTS])
    if not np.array_equal(parts.min(axis=1), y):
        raise ValueError("margin must be the minimum of the three sub-margins")
    fail = y < 0
    w = _probabilities(len(y), weights)[fail]
    primary = parts[fail].argmin(axis=1)
    violated = parts[fail] < 0

    def pct(mask):
        return float(100 * w[mask].sum() / w.sum()) if w.sum() else None

    return {
        "n_failures": int(fail.sum()),
        "primary_pct": {k: pct(primary == i) for i, k in enumerate(_CONSTRAINTS)},
        "any_violation_pct": {k: pct(violated[:, i]) for i, k in enumerate(_CONSTRAINTS)},
        "overlap_pct": pct(violated.sum(axis=1) > 1),
    }


def diagnostics(coords, y, prediction, *, weights=None):
    """Summarize a Prediction. Optional evaluation weights describe the target law.

    Undefined conditional rates and R2 for constant targets are None. False
    unsafe means y >= 0 despite an unsafe certificate. Widths include infinities.
    Pass a MarginResult for constraint attribution. Counts are raw row counts.
    """
    tags = tag_patient_coords(coords)
    n = len(coords)
    truth = _target(y, n)
    mu = _vector(prediction.predictions, "predictions", n)
    lo, hi = prediction.lower_bounds, prediction.upper_bounds
    labels = prediction.decision_labels
    if labels.shape != (n,):
        raise ValueError("Expected one interval per patient")
    safe, unsafe = labels == "certified_safe", labels == "certified_unsafe"
    covered = (lo <= truth) & (truth <= hi)
    failed = truth < 0
    w = _probabilities(n, weights)

    def rate(event, mask=None):
        if mask is None:
            return float(np.average(event, weights=w))
        return float(np.average(event[mask], weights=w[mask])) if w[mask].sum() else None

    def coverage_by(key, names):
        return {g: rate(covered, tags[key] == g) for g in names}

    mse = rate((mu - truth) ** 2)
    variance = rate((truth - rate(truth)) ** 2) if np.ptp(truth) else 0
    positive = w > 0
    width = (hi - lo)[positive]
    mass = w[positive]
    if np.all(mass == mass[0]):
        median = np.median(width)
    else:
        order = np.argsort(width)
        cumulative = np.cumsum(mass[order])
        median = width[order[np.searchsorted(cumulative, cumulative[-1] / 2)]]
    result = {
        "n": n, "r2": 1 - mse / variance if variance else None,
        "rmse": float(np.sqrt(mse)), "mae": rate(np.abs(mu - truth)),
        "coverage": rate(covered),
        "coverage_by_stratum": coverage_by("spasticity_strata", SPASTICITY_LABELS),
        "coverage_by_region": coverage_by("region_labels", ("ID", "OOD")),
        "false_cert_rate_given_certified": rate(failed, safe),
        "false_cert_rate_overall": rate(failed & safe),
        "false_unsafe_rate_given_unsafe": rate(~failed, unsafe),
        "false_unsafe_rate_overall": rate(~failed & unsafe),
        "certified_safe_fraction": rate(safe),
        "certified_unsafe_fraction": rate(unsafe),
        "uncertain_fraction": rate(labels == "uncertain"),
        "mean_interval_width": float(np.average(width, weights=mass)),
        "median_interval_width": float(median),
        "infinite_interval_pct": 100 * rate(np.isinf(hi - lo)),
    }
    if isinstance(y, MarginResult):
        result["constraint_breakdown"] = constraint_breakdown(y, weights=weights)
    return result


def evaluate_conformal_on_grid(model, grid_result):
    """Predict on the original 400 rows. The grid derives decisions from bounds."""
    from eval.grid_2d import attach_conformal_overlay

    if grid_result.level.lower() != model.surrogate.level:
        raise ValueError("Grid and surrogate specification levels differ")
    coords = grid_result.grid.coordinates
    pred = model.predict(coords)
    return attach_conformal_overlay(
        grid_result, pred.lower_bounds, pred.upper_bounds,
        tag_patient_coords(coords)["region_labels"],
        predictions=pred.predictions, coordinates=coords,
    )
