"""RQ2 coordinate, harness integration, aggregation, and overlay checks."""

from dataclasses import fields

import numpy as np
import pytest

from controllers.base import Controller
from eval import harness
from eval.datasets import tag_patient_coords
from eval.grid_2d import (
    GRID_AXES,
    GridMargins,
    attach_conformal_overlay,
    build_grid,
    evaluate_grid,
)
from eval.harness import RolloutResult
from eval.spec_margin import MarginResult
from plant.params import DEVICE_AXES, GUM_TABLE, PATIENT_AXES
from plant.patient import from_patient_coords
from plant.trajectories import get_task_suite


class PDForGrid(Controller):
    def _on_reset(self):
        pass

    def act(self, obs):
        return 30 * (obs["q_ref"] - obs["q"]) + 4 * (obs["qd_ref"] - obs["qd"])


@pytest.mark.parametrize("axes", GRID_AXES)
def test_grid_bounds_order_and_fixed_nuisance_metadata(axes):
    grid = build_grid(axes)
    assert grid.shape == (20, 20)
    assert grid.coordinates.shape == (400, 5)
    for i, axis in enumerate(axes):
        bounds = (0.0, 1.0) if axis == "u_anthro" else (GUM_TABLE[axis].lower, GUM_TABLE[axis].upper)
        np.testing.assert_array_equal(grid.axis_values[i], np.linspace(*bounds, 20))
        assert grid.metadata["axis_bounds"][axis] == bounds
        expected = np.repeat(grid.axis_values[i], 20) if i == 0 else np.tile(grid.axis_values[i], 20)
        np.testing.assert_array_equal(grid.coordinates[:, PATIENT_AXES.index(axis)], expected)

    fixed_patient = grid.metadata["fixed_patient"]
    assert set(fixed_patient) == set(PATIENT_AXES) - set(axes)
    for axis, value in fixed_patient.items():
        assert value == (0.5 if axis == "u_anthro" else GUM_TABLE[axis].nominal)
        np.testing.assert_array_equal(grid.coordinates[:, PATIENT_AXES.index(axis)], value)

    params = from_patient_coords(grid.coordinates, nominal_device=True)
    fixed_device = grid.metadata["fixed_device"]
    assert set(fixed_device) == set(DEVICE_AXES)
    for axis, value in fixed_device.items():
        assert value == GUM_TABLE[axis].nominal
        attr = "T_d_steps" if axis == "T_d" else axis
        np.testing.assert_array_equal(getattr(params, attr), value)


def test_grid_margins_equal_real_harness_on_sampled_coordinates():
    grid = build_grid(("u_anthro", "k_s"))
    controller = PDForGrid("grid test PD")
    result = evaluate_grid(grid, controller, level="Strict")
    assert result.level == "strict"
    assert set(result.per_seed) == {None}
    metrics = result.per_seed[None]
    sample = [0, 137, 257, 399]
    direct = harness.evaluate_controller(
        controller, from_patient_coords(grid.coordinates[sample], nominal_device=True), level="strict",
    )
    assert result.task_names == tuple(direct) == tuple(get_task_suite())
    for name in ("m_rom", "m_track", "m_int", "margin"):
        actual = getattr(metrics, name)
        assert actual.shape == (4, 20, 20)
        expected = np.stack([getattr(direct[task].margins, name) for task in result.task_names])
        np.testing.assert_array_equal(actual.reshape(4, 400)[:, sample], expected)
    np.testing.assert_array_equal(metrics.worst_case, metrics.margin.min(axis=0))
    np.testing.assert_array_equal(result.aggregate["iqr"].worst_case, np.zeros(grid.shape))


@pytest.fixture
def seeded_result(monkeypatch):
    grid = build_grid(("k_p", "k_s"))
    seeds = {9: PDForGrid("9"), 2: PDForGrid("2"), 6: PDForGrid("6")}
    task_scores = {2: [-3, 1, 6, 5], 6: [2, -1, 3, 8], 9: [7, 2, -2, 4]}

    def evaluate(controller, params, level):
        np.testing.assert_array_equal(params.patient_matrix(), grid.coordinates)
        np.testing.assert_array_equal(params.T_d_steps, 3)
        assert level == "nominal"
        results = {}
        for task, score in zip(get_task_suite(), task_scores[int(controller.name)]):
            margin = score + np.arange(400) / 400
            results[task] = RolloutResult(task, MarginResult(margin, margin + 1, margin + 2, margin))
        return results

    monkeypatch.setattr(harness, "evaluate_controller", evaluate)
    return evaluate_grid(grid, seeds)


def test_cross_seed_statistics_preserve_task_and_worst_case_order(seeded_result):
    result = seeded_result
    assert list(result.per_seed) == [2, 6, 9]
    for field in fields(GridMargins):
        name = field.name
        arrays = np.stack([getattr(item, name) for item in result.per_seed.values()])
        q25, q75 = np.percentile(arrays, [25, 75], axis=0)
        expected = {"mean": arrays.mean(axis=0), "median": np.median(arrays, axis=0),
                    "min": arrays.min(axis=0), "iqr": q75 - q25}
        for statistic, values in expected.items():
            np.testing.assert_array_equal(getattr(result.aggregate[statistic], name), values)
    np.testing.assert_array_equal(result.aggregate["mean"].worst_case[0, 0], -2)
    assert result.aggregate["mean"].margin[:, 0, 0].min() > -2


def test_overlay_validates_grid_alignment_intervals_and_labels(seeded_result):
    grid = seeded_result.grid
    regions = tag_patient_coords(grid.coordinates)["region_labels"]
    lower = np.zeros(400)
    upper = np.ones(400)
    lower[:3] = [-2, -1, -np.inf]
    upper[:3] = [-1, 0, np.inf]
    predict = np.zeros(grid.shape)
    attached = attach_conformal_overlay(seeded_result, lower, upper.reshape(grid.shape), regions,
                                        predictions=predict, coordinates=grid.coordinates)
    assert seeded_result.overlay is None
    assert attached.per_seed is seeded_result.per_seed
    overlay = attached.overlay
    np.testing.assert_array_equal(overlay.decision_labels.ravel()[:4],
                                  ["certified_unsafe", "uncertain", "uncertain", "certified_safe"])
    np.testing.assert_array_equal(overlay.region_labels.ravel(), regions)
    np.testing.assert_array_equal(overlay.predictions, predict)
    np.testing.assert_array_equal(overlay.upper_bounds.ravel(), upper)
    lower[0] = 10
    assert overlay.lower_bounds[0, 0] == -2

    with pytest.raises(ValueError, match="ordered intervals"):
        attach_conformal_overlay(seeded_result, lower, upper, regions)
    with pytest.raises(ValueError, match="ordered intervals"):
        attach_conformal_overlay(seeded_result, np.full(400, np.nan), upper, regions)
    with pytest.raises(ValueError, match="shape"):
        attach_conformal_overlay(seeded_result, lower[:-1], upper, regions)
    with pytest.raises(ValueError, match="coordinates"):
        attach_conformal_overlay(seeded_result, np.zeros(400), np.ones(400), regions,
                                  coordinates=grid.coordinates[::-1])
    with pytest.raises(ValueError, match="ID/OOD"):
        attach_conformal_overlay(seeded_result, np.zeros(400), np.ones(400), np.full(400, "ID"))
    with pytest.raises(ValueError, match="predictions must be finite"):
        attach_conformal_overlay(seeded_result, np.zeros(400), np.ones(400), regions,
                                  predictions=np.full(400, np.nan))
