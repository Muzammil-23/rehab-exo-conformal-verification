"""B1 numerical checks. Only cached predictions and algebra are exercised."""
import csv
import json

import joblib
import numpy as np
import pytest
from sklearn.model_selection import KFold

from eval.spec_margin import margins_from_metrics
from scripts import reconstruct_strict_boundaries as b1


def read_rows(name):
    with (b1.OUTPUT / name).open(newline="", encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def test_strict_transform_matches_registered_metrics():
    # Each endpoint can set ROM. The ideal peak varies by patient.
    raw = (np.deg2rad([27.5, 35, 30]), np.deg2rad([110, 132.5, 138]),
           np.array([.012, .025, .042]), np.array([4., 5., 10.]), np.array([5., 4., 6.]))
    nominal = margins_from_metrics(*raw)
    strict = margins_from_metrics(*raw, level="strict")
    converted = b1.strict_components(*(getattr(nominal, name) for name in b1.COMPONENTS))
    np.testing.assert_allclose(converted, [getattr(strict, k) for k in b1.COMPONENTS], atol=1e-14, rtol=0)
    np.testing.assert_allclose(converted.min(0), strict.margin, atol=1e-14, rtol=0)


def test_edges_are_unique_and_exclude_zeros_and_diagonals():
    grid = np.array([[-1., 0., 3.], [2., -4., 5.]])
    assert set(b1.sign_edges(grid)) == {(0, (0, 0), (1, 0)), (1, (1, 0), (1, 1)),
                                        (1, (1, 1), (1, 2))}


cached = pytest.mark.skipif(not (b1.OUTPUT / "manifest.json").exists(),
                            reason="B1 integration checks require original local cache and B1 outputs")


@cached
@pytest.mark.parametrize("controller,seed,expected", [
    ("pid_gc", None, (355, 45, 128, 272, 227, 391, 18)),
    ("residual_sac", 3, (364, 36, 132, 268, 232, 385, 16)),
])
def test_saved_boundary_and_independent_quantile(controller, seed, expected):
    folder = b1.folder_for(controller, seed)
    summary = json.loads((b1.OUTPUT / "boundary_results.json").read_text())[controller]
    with np.load(b1.OUTPUT / f"{controller}_grid_0.npz") as a, np.load(folder / "grid_0.npz") as g:
        np.testing.assert_array_equal(a["coords"], g["coords"])
        components = np.stack([(110*g["m_rom"]-2.5)/105, 2*g["m_track"]-1, (1.5*g["m_int"]-.25)/1.25])
        for key, value in zip(b1.COMPONENTS, components):
            np.testing.assert_array_equal(a["strict_" + key], value)
        margin = components.min((0, 1))
        np.testing.assert_array_equal(a["strict_worst_case"], margin)
        np.testing.assert_array_equal(a["strict_margin"], components.min(0))
        np.testing.assert_array_equal(a["passed"], margin >= 0)
        np.testing.assert_array_equal(a["limiting_task"][margin < 0], "sine_04hz")
        np.testing.assert_array_equal(a["limiting_constraint"][margin < 0], "m_track")
        model = joblib.load(folder / "strict_heteroscedastic.joblib")

        def components_at(coords):
            z = model.scaler.transform(coords)
            return model.mean_model.predict(z), np.maximum(model.scale_model.predict(z), model.eps)

        with np.load(folder / "calibration.npz") as bank:
            mu, scale = components_at(bank["coords"])
            scores = abs(bank["strict_margin"].min(0) - mu) / scale
            q = np.sort(scores)[950]
        assert q == summary["q_hat"]
        mu, scale = components_at(g["coords"])
        lower = (mu - q * scale).reshape(20, 20)
        upper = (mu + q * scale).reshape(20, 20)
        np.testing.assert_array_equal(a["predictions"], mu.reshape(20, 20))
        np.testing.assert_array_equal(a["lower_bounds"], lower)
        np.testing.assert_array_equal(a["upper_bounds"], upper)
        np.testing.assert_array_equal(a["interval_width"], upper - lower)
        np.testing.assert_array_equal(a["covered"], (lower <= margin) & (margin <= upper))
        labels = np.where(lower >= 0, "certified_safe", np.where(upper < 0, "certified_unsafe", "uncertain"))
        np.testing.assert_array_equal(a["decision_labels"], labels)
        assert np.all(labels[margin < 0] == "uncertain")
        assert tuple(summary[k] for k in ("passes", "failures", "safe", "uncertain", "uncertain_pass",
                                          "fixed_device_covered", "crossings")) == expected
        assert summary["unsafe"] == summary["false_safe"] == summary["false_unsafe"] == 0
        assert summary["uncertain_fail"] == expected[1]
        assert summary["mean_width"] == np.mean(upper - lower)
        assert summary["median_width"] == np.median(upper - lower)
        assert summary["fixed_device_coverage"] == a["covered"].mean()
        edges = read_rows(f"{controller}_grid_0_edges.csv")
        assert len(edges) == expected[-1]
        for e in edges:
            i, j, k, l = (int(e[key]) for key in ("start_i", "start_j", "end_i", "end_j"))
            assert abs(k-i) + abs(l-j) == 1 and margin[i, j] * margin[k, l] < 0
            assert labels[i, j] == labels[k, l] == "uncertain"
            for prefix, index in (("start", (i, j)), ("end", (k, l))):
                assert float(e[prefix + "_margin"]) == margin[index]
                np.testing.assert_array_equal([float(e[prefix + "_" + axis]) for axis in a["patient_axes"]],
                                              g["coords"][20*index[0]+index[1]])


@cached
def test_complete_inventory_and_selection():
    rows = read_rows("grid_inventory.csv")
    assert len(rows) == 46 and sum(int(r["nodes"]) for r in rows) == 18400
    assert {r["source"] for r in rows} == {b1.relative(p) for p in b1.CACHE.glob("*/*/grid_*.npz")}
    assert sum(int(r["crossings"]) for r in rows) == len(read_rows("all_crossing_edges.csv"))
    residual = read_rows("residual_sac_sensitivity.csv")
    assert sorted((int(r["seed"]), int(r["grid"])) for r in residual) == [
        (s, i) for s in range(10) for i in (0, 1)]
    assert {int(r["seed"]) for r in residual if r["representative"] == "True"} == {3}
    assert all(int(r["failures"]) > 0 for r in residual if r["grid"] == "0")
    assert b1.representative(json.loads((b1.RUN / "methods.json").read_text()))[0] == 3


@cached
def test_frozen_folds_and_banks():
    config = json.loads((b1.OUTPUT / "benchmark_config.json").read_text())
    assert config["calibration"]["one_based_ranks"] == [951, 991]
    assert config["near_zero"]["threshold"] == .01
    folds = np.genfromtxt(b1.OUTPUT / "folds.csv", names=True, delimiter=",", dtype=int)
    np.testing.assert_array_equal(folds["fit_row"], np.arange(1000))
    for fold, (train, valid) in enumerate(KFold(5, shuffle=True, random_state=0).split(folds)):
        np.testing.assert_array_equal(np.where(folds["fold"] == fold)[0], valid)
        inner = folds[f"inner_excluding_{fold}"]
        np.testing.assert_array_equal(inner[valid], -1)
        for group, (_, ids) in enumerate(KFold(3, shuffle=True, random_state=0).split(train)):
            np.testing.assert_array_equal(np.where(inner == group)[0], train[ids])
    for name, checksum in config["split_sha256"].items():
        assert b1.digest(b1.SPLITS / f"{name}.npz") == checksum
    for entry in config["controllers"]:
        for name, checksum in entry["banks"].items():
            assert b1.digest(b1.ROOT / entry["directory"] / f"{name}.npz") == checksum


@cached
def test_artifact_integrity():
    meta = json.loads((b1.OUTPUT / "manifest.json").read_text())
    hashes = json.loads((b1.OUTPUT / "source_sha256.json").read_text())
    for path, checksum in hashes.items():
        assert b1.digest(b1.ROOT / path) == checksum, path
    for name, checksum in meta["outputs_sha256"].items():
        assert b1.digest(b1.OUTPUT / name) == checksum, name
