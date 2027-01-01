"""Synthetic patient-level tests. No controller rollouts or saved splits needed."""

import pickle

import numpy as np
import pytest
from scipy.integrate import quad

from eval import conformal as cp
from eval import shift
from eval.datasets import PATIENT_BOUNDS, SPASTICITY_CUTOFFS, tag_patient_coords
from eval.grid_2d import GridResult, build_grid
from eval.spec_margin import MarginResult, margins_from_metrics
from plant.patient import sample_batch


def population(n, seed):
    x = sample_batch(n, seed).patient_matrix()
    noise = np.random.default_rng(seed + 100).normal(size=n)
    return x, 0.065 + noise * np.where(x[:, 0] < 0.5, 0.005, 0.22)


@pytest.fixture(scope="module")
def models():
    x, y = population(1000, 1)
    return cp.fit_surrogate(x, y), cp.fit_surrogate(x, y, score="heteroscedastic")


def test_fit_isolated_from_calibration_and_test(models):
    fit_x, _ = population(1000, 1)
    cal_x, cal_y = population(150, 2)
    test_x, test_y = population(75, 3)
    for surrogate in models:
        assert np.allclose(surrogate.scaler.mean_, fit_x.mean(axis=0))
        assert surrogate.scaler.n_samples_seen_ == len(fit_x)
        assert surrogate.mean_model.n_features_in_ == 5
        before = pickle.dumps(surrogate)
        model = cp.calibrate(surrogate, cal_x, cal_y)
        pred = model.predict(test_x)
        cp.diagnostics(test_x, test_y, pred)
        cal_x[:] = cal_x[::-1]
        cal_y[:] += 100
        test_x[:] = test_x[::-1]
        test_y[:] -= 100
        assert pickle.dumps(surrogate) == before
        assert np.array_equal(model.predict(test_x).predictions, pred.predictions[::-1])
        assert cp.calibrate(surrogate, cal_x, cal_y).q_hat != model.q_hat
        with pytest.raises(ValueError):
            cp.fit_surrogate(np.column_stack((fit_x, fit_x[:, 0])), np.ones(len(fit_x)))


@pytest.mark.parametrize("level", ["Strict", "Nominal", "Lenient"])
def test_spec_levels(level):
    x, _ = population(50, 9)
    y = margins_from_metrics(0.55, 2.2, np.linspace(0, 0.1, 50), 1, 1, level)
    surrogate = cp.fit_surrogate(x, y, level=level)
    assert surrogate.level == level.lower()
    assert np.array_equal(surrogate.scores(x, y), surrogate.scores(x, y.margin))


def test_rank_and_partition():
    assert cp.conformal_quantile([], 0.1) == np.inf
    assert cp.conformal_quantile(np.arange(18)) == np.inf
    assert cp.conformal_quantile(np.arange(19)) == 18
    assert cp.conformal_quantile([4, 1, 1, 2], 0.4) == 2
    assert cp.conformal_quantile(np.arange(1, 100), 0.07) == 93
    assert cp.classify_intervals(
        [0, 0, 1, -1, -1, -1, -np.inf], [0, 1, 2, -0.1, 0, 1, np.inf]
    ).tolist() == [
        "certified_safe", "certified_safe", "certified_safe", "certified_unsafe",
        "uncertain", "uncertain", "uncertain",
    ]
    with pytest.raises(ValueError):
        cp.classify_intervals([0], [np.nan])


def test_adaptive_inversion_and_low_noise_uncertainty(models):
    raw, adaptive = models
    cal_x, cal_y = population(1000, 2)
    x, y = population(2000, 3)
    low = x[:, 0] < 0.4
    a = cp.calibrate(adaptive, cal_x, cal_y)
    pred = a.predict(x)
    baseline = cp.calibrate(raw, cal_x, cal_y).predict(x)
    scale = np.maximum(adaptive.scale_model.predict(adaptive.scaler.transform(x)), adaptive.eps)
    assert np.allclose(adaptive.scores(x, y), np.abs(y - pred.predictions) / scale)
    assert np.allclose(pred.upper_bounds - pred.lower_bounds, 2 * a.q_hat * scale)
    assert np.isfinite(pred.upper_bounds).all() and np.isfinite(pred.lower_bounds).all()
    assert 0.91 < cp.diagnostics(x, y, pred)["coverage"] < 0.99
    assert (pred.decision_labels[low] == "uncertain").mean() < (
        baseline.decision_labels[low] == "uncertain").mean()


@pytest.mark.parametrize("index", [0, 1])
def test_mondrian_counts_cutoffs_and_severe_equivalence(models, index):
    s = models[index]
    x, y = population(30, 4)
    x[:, 3] = np.repeat([0.06, *SPASTICITY_CUTOFFS], [2, 8, 20])
    scores = s.scores(x, y)
    m = cp.calibrate(s, x, y, alpha=0.2, mondrian=True)
    assert m.q_hat == {
        "low": np.inf,
        "moderate": np.sort(scores[2:10])[7],
        "severe": np.sort(scores[10:])[16],
    }
    w = shift.severe_spasticity_tertile(x[:, 3])
    assert w.tolist() == [0] * 10 + [3] * 20
    q = shift.weighted_conformal_quantile(scores, w, w[10:], 0.2)
    assert np.all(q == m.q_hat["severe"])
    assert np.array_equal(m.predict(x[10:]).lower_bounds, s.intervals(x[10:], q).lower_bounds)
    assert cp.calibrate(s, x[:10], y[:10], mondrian=True).q_hat["severe"] == np.inf


def test_sweep_nested_repeatable(models):
    s = models[0]
    x, y = population(1000, 2)
    rows = list(cp.calibration_sweep(s, x, y, repeats=2, seed=33))
    assert len(rows) == 40
    rng = np.random.default_rng(33)
    orders = [rng.permutation(len(x)) for _ in range(2)]
    scores = s.scores(x, y)
    for rep, n, confidence, model in rows:
        assert n in (100, 250, 500, 1000)
        assert confidence in (0.8, 0.85, 0.9, 0.95, 0.99)
        assert model.alpha == round(1 - confidence, 2)
        assert model.q_hat == cp.conformal_quantile(scores[orders[rep][:n]], model.alpha)


def test_constraint_breakdown():
    parts = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, -1], [-1, -2, -2], [0, 0, 0]])
    y = MarginResult(*parts.T, parts.min(axis=1))
    out = cp.constraint_breakdown(y)
    assert out["n_failures"] == 4
    assert out["primary_pct"] == {"m_rom": 25, "m_track": 50, "m_int": 25}
    assert out["any_violation_pct"] == {"m_rom": 50, "m_track": 50, "m_int": 50}
    assert out["overlap_pct"] == 25
    x, _ = population(5, 6)
    p = cp.Prediction(y.margin, y.margin, y.margin)
    assert cp.diagnostics(x, y, p)["constraint_breakdown"] == out


def test_metrics_denominators_subgroups_and_widths():
    x = np.tile([0.5, 1, 0.02, 0.7, 0.1], (5, 1))
    x[:, 3] = [0.06, 0.7, 0.7, 1.45, 1.45]
    y = np.array([-1, 0, 0, -1, 1])
    p = cp.Prediction(np.zeros(5), np.array([0, 0, -2, -2, -np.inf]),
                      np.array([1, 0, -1, -1, np.inf]))
    d = cp.diagnostics(x, y, p)
    assert d["coverage"] == pytest.approx(0.6)
    assert d["coverage_by_stratum"] == {"low": 0, "moderate": 0.5, "severe": 1}
    assert d["coverage_by_region"] == pytest.approx({"ID": 0.5, "OOD": 2/3})
    assert d["false_cert_rate_given_certified"] == d["false_unsafe_rate_given_unsafe"] == 0.5
    assert d["false_cert_rate_overall"] == d["false_unsafe_rate_overall"] == 0.2
    assert d["certified_safe_fraction"] == d["certified_unsafe_fraction"] == 0.4
    assert d["uncertain_fraction"] == 0.2
    assert d["mean_interval_width"] == np.inf and d["median_interval_width"] == 1
    assert d["infinite_interval_pct"] == 20
    assert d["rmse"] == pytest.approx(np.sqrt(0.6))
    assert d["mae"] == pytest.approx(0.6)
    assert d["r2"] == pytest.approx(1 - 0.6 / y.var())


def test_grid_overlay(models):
    m = cp.calibrate(models[1], *population(300, 2), mondrian=True)
    grid = build_grid(("u_anthro", "k_s"))
    result = GridResult(grid, "nominal", (), {}, {})
    overlay = cp.evaluate_conformal_on_grid(m, result).overlay
    assert result.overlay is None
    assert overlay.predictions.shape == (20, 20)
    direct = m.predict(grid.coordinates)
    for attr in ("predictions", "lower_bounds", "upper_bounds", "decision_labels"):
        assert np.array_equal(getattr(overlay, attr).ravel(), getattr(direct, attr))
    assert np.array_equal(overlay.region_labels.ravel(),
                          tag_patient_coords(grid.coordinates)["region_labels"])


@pytest.mark.parametrize("alpha", [0.2, 0.15, 0.1, 0.05, 0.01])
def test_unit_weight_equivalence(alpha):
    for n in (0, 4, 18, 19, 99, 100, 250, 500, 1000):
        scores = np.random.default_rng(n).normal(size=n)
        q = shift.weighted_conformal_quantile(scores, np.ones(n), 1, alpha)
        assert q == cp.conformal_quantile(scores, alpha)


def test_query_mass_and_stability():
    # Half of total mass 4, 6, 8, 9 requires ranks 2, 3, 4, infinity.
    q = shift.weighted_conformal_quantile([4, 3, 2, 1], [1]*4, [0, 2, 4, 5], 0.5)
    assert q.tolist() == [2, 3, 4, np.inf]
    f = shift.weighted_conformal_quantile
    assert f([0, 1], [0, 0], 0) == f([0, 1], [0, 0], 1) == np.inf
    assert f([0, 1], [0, 1], 1, 0.5) == 1
    big, tiny = np.finfo(float).max, np.nextafter(0.0, 1.0)
    assert f([1, 2], [big, tiny], big, 0.5) == 2
    assert f([1, 2], [big, big], big, 0.5) == 2
    assert shift.effective_sample_size([big, big, 0]) == 2
    assert shift.effective_sample_size([0, 0]) == 0
    assert shift.effective_sample_size([1, 2, 3]) == pytest.approx(36/14)
    for bad in (np.nan, np.inf, -1):
        with pytest.raises(ValueError):
            f([1], [bad], 1)
        with pytest.raises(ValueError):
            f([1], [1], bad)


@pytest.mark.parametrize("beta", [0, -2, 3, 30])
def test_tilt_normalization(beta):
    lo, hi = PATIENT_BOUNDS["k_s"]
    w = shift.smooth_severe_tilt(np.linspace(lo, hi, 21), beta)
    z = np.expm1(beta) / beta if beta else 1
    assert np.all(w > 0)
    assert np.allclose(w, np.exp(beta * np.linspace(0, 1, 21)) / z, atol=0, rtol=1e-12)
    integral = quad(lambda k: shift.smooth_severe_tilt(k, beta), lo, hi)[0]
    assert integral / (hi - lo) == pytest.approx(1, abs=1e-12)
    with pytest.raises(ValueError):
        shift.smooth_severe_tilt(lo - 0.01, beta)


def test_shift_comparison_support_and_importance_weighting(models):
    s = models[1]
    x, y = population(300, 2)
    t, z = population(300, 3)
    severe = t[:, 3] >= SPASTICITY_CUTOFFS[1]
    with pytest.raises(ValueError):
        shift.compare_shift(s, x, y, t, z)
    result = shift.compare_shift(s, x, y, t[severe], z[severe])
    assert result["ess"] == np.sum(x[:, 3] >= SPASTICITY_CUTOFFS[1])
    for key, mondrian in (("unweighted", False), ("weighted", True)):
        m = cp.calibrate(s, x, y, mondrian=mondrian)
        assert result[key] == cp.diagnostics(t[severe], z[severe], m.predict(t[severe]))
    smooth = shift.compare_shift(s, x, y, t, z, shift=shift.smooth_severe_tilt,
                                 full_box_test=True)
    assert 0 < smooth["test_ess"] < len(t)
    w = shift.smooth_severe_tilt(t[:, 3])
    pred = cp.calibrate(s, x, y).predict(t)
    expected = np.average((pred.lower_bounds <= z) & (z <= pred.upper_bounds), weights=w)
    assert smooth["unweighted"]["coverage"] == pytest.approx(expected)
