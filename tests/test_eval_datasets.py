"""Evaluation bank isolation, reproducibility, and patient strata."""

import hashlib
import json
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from eval.datasets import (
    CENTRAL_60_BOUNDS,
    DEFAULT_TUNE_BANK_PATH,
    PATIENT_BOUNDS,
    SPASTICITY_CUTOFFS,
    SPLIT_SEEDS,
    generate_splits,
    spasticity_strata,
    tag_patient_coords,
    verify_disjoint,
)
from plant.params import DEVICE_AXES, PATIENT_AXES
from plant.patient import BatchParams, sample_batch


def test_split_files_reproduce_and_are_pairwise_disjoint(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    manifest = generate_splits(first)
    assert manifest == json.loads((first / "manifest.json").read_text(encoding="utf-8"))
    assert manifest == generate_splits(second)
    assert set(manifest["splits"]) == {"tune_bank", *SPLIT_SEEDS}
    assert len({entry["sha256"] for entry in manifest["splits"].values()}) == 5
    assert len({entry["seed"] for entry in manifest["splits"].values()}) == 5
    assert manifest["spasticity_strata"]["cutoffs"] == list(SPASTICITY_CUTOFFS)

    patient_rows = {}
    full_rows = {}
    for name, entry in manifest["splits"].items():
        file = first / entry["file"]
        assert hashlib.sha256(file.read_bytes()).hexdigest() == entry["sha256"]
        with np.load(file, allow_pickle=False) as data:
            batch = BatchParams.from_dict(data)
            coords = batch.patient_matrix()
            patient_rows[name] = set(map(tuple, coords))
            full_rows[name] = set(zip(*batch.to_dict().values()))
            assert entry["seed"] == int(data["seed"])
            assert entry["regime"] == str(data["regime"])
            count = 200 if name == "tune_bank" else 1000
            assert count == entry["n_envs"] == len(patient_rows[name]) == len(full_rows[name])
            if name == "tune_bank":
                assert file.resolve() == DEFAULT_TUNE_BANK_PATH
                assert np.all(tag_patient_coords(coords)["region_labels"] == "ID")
                continue

            assert file.read_bytes() == (second / entry["file"]).read_bytes()
            np.testing.assert_array_equal(coords, data["patient_coords"])
            low, high = np.asarray([PATIENT_BOUNDS[axis] for axis in PATIENT_AXES]).T
            expected_distance = np.max(np.abs((coords - low) / (high - low) - 0.5), axis=1)
            np.testing.assert_array_equal(data["linf_distance"], expected_distance)
            np.testing.assert_array_equal(data["region_labels"], np.where(expected_distance <= 0.3, "ID", "OOD"))
            np.testing.assert_array_equal(data["spasticity_strata"], spasticity_strata(batch.k_s))
            if name == "shift_test":
                bounds = manifest["shift_distribution"]["k_s"]["bounds"]
                assert bounds == [SPASTICITY_CUTOFFS[1], PATIENT_BOUNDS["k_s"][1]]
                assert np.all((batch.k_s >= bounds[0]) & (batch.k_s <= bounds[1]))
                assert np.all(data["spasticity_strata"] == "severe")
                unshifted = sample_batch(count, entry["seed"], regime="full")
                for axis in (*PATIENT_AXES, *DEVICE_AXES):
                    if axis != "k_s":
                        attr = "T_d_steps" if axis == "T_d" else axis
                        np.testing.assert_array_equal(getattr(batch, attr), getattr(unshifted, attr))
            else:
                assert set(data["spasticity_strata"]) == {"low", "moderate", "severe"}
                assert set(data["region_labels"]) == {"ID", "OOD"}

    for left, right in combinations(manifest["splits"], 2):
        assert patient_rows[left].isdisjoint(patient_rows[right])
        assert full_rows[left].isdisjoint(full_rows[right])


def test_exact_overlap_ignores_device_draws():
    batch = sample_batch(4, seed=9)
    other_device = replace(batch, b=batch.b / 2)
    with pytest.raises(ValueError, match="Duplicate patient row in first and second"):
        verify_disjoint({"first": batch, "second": other_device})


def test_central_box_inclusive_boundary_on_every_axis():
    low, high = np.asarray([CENTRAL_60_BOUNDS[axis] for axis in PATIENT_AXES]).T
    middle = (low + high) / 2
    for axis in range(len(PATIENT_AXES)):
        coords = np.tile(middle, (4, 1))
        coords[:, axis] = (low[axis], high[axis], np.nextafter(low[axis], -np.inf),
                           np.nextafter(high[axis], np.inf))
        tags = tag_patient_coords(coords)
        np.testing.assert_array_equal(tags["region_labels"], ["ID", "ID", "OOD", "OOD"])
        np.testing.assert_array_equal(tags["linf_distance"] <= 0.3, [True, True, False, False])
        np.testing.assert_allclose(tags["linf_distance"], 0.3, rtol=0, atol=1e-15)


def test_spasticity_cutoffs_are_full_box_tertiles():
    low, high = PATIENT_BOUNDS["k_s"]
    one_third, two_thirds = SPASTICITY_CUTOFFS
    assert (one_third, two_thirds) == (0.5233333333333333, 0.9866666666666666)
    gains = [low, np.nextafter(one_third, -np.inf), one_third,
             np.nextafter(two_thirds, -np.inf), two_thirds, high]
    np.testing.assert_array_equal(spasticity_strata(gains),
                                  ["low", "low", "moderate", "moderate", "severe", "severe"])
    assert spasticity_strata(two_thirds).item() == "severe"
    with pytest.raises(ValueError, match="full GUM bounds"):
        spasticity_strata(np.nextafter(high, np.inf))
