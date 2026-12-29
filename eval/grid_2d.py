"""RQ2 nominal-device grid coordinates, simulator margins, and plot overlays."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from numbers import Integral

import numpy as np

from controllers.base import Controller
from eval import harness
from eval.datasets import PATIENT_BOUNDS, tag_patient_coords
from eval.spec_margin import SPEC_LIMITS
from plant.params import DEVICE_AXES, PATIENT_AXES, get_nominal_dict
from plant.patient import from_patient_coords
from plant.trajectories import get_task_suite


GRID_AXES = (("u_anthro", "k_s"), ("k_p", "k_s"))
GRID_SIZE = 20


@dataclass(frozen=True)
class Grid2D:
    """Rows use PATIENT_AXES order, with the second varied axis changing fastest."""

    axes: tuple[str, str]
    axis_values: tuple[np.ndarray, np.ndarray]
    coordinates: np.ndarray
    metadata: dict

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.axis_values[0]), len(self.axis_values[1])


@dataclass(frozen=True)
class GridMargins:
    """Task arrays have shape (4, 20, 20). worst_case is the signed task minimum."""

    m_rom: np.ndarray
    m_track: np.ndarray
    m_int: np.ndarray
    margin: np.ndarray
    worst_case: np.ndarray


@dataclass(frozen=True)
class ConformalOverlay:
    """Every array uses the same (20, 20) layout as the grid's worst-case margin."""

    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    region_labels: np.ndarray
    decision_labels: np.ndarray
    predictions: np.ndarray | None


@dataclass(frozen=True)
class GridResult:
    grid: Grid2D
    level: str
    task_names: tuple[str, ...]
    per_seed: dict[int | None, GridMargins]
    aggregate: dict[str, GridMargins]
    overlay: ConformalOverlay | None = None


def build_grid(axes: tuple[str, str]) -> Grid2D:
    """Build an endpoint-inclusive 20x20 grid with nominal fixed axes and device."""
    if axes not in GRID_AXES:
        raise ValueError(f"Expected one of the RQ2 axis pairs {GRID_AXES}, got {axes!r}")

    nominal = get_nominal_dict()
    # The coupled anthropometric nominal is the midpoint of its latent range.
    nominal["u_anthro"] = 0.5
    axis_values = tuple(np.linspace(*PATIENT_BOUNDS[axis], GRID_SIZE) for axis in axes)
    first, second = np.meshgrid(*axis_values, indexing="ij")
    varied = {axes[0]: first.ravel(), axes[1]: second.ravel()}
    fixed_patient = {axis: nominal[axis] for axis in PATIENT_AXES if axis not in axes}
    coordinates = np.column_stack([
        varied[axis] if axis in varied else np.full(first.size, fixed_patient[axis])
        for axis in PATIENT_AXES
    ])
    metadata = {
        "axes": axes,
        "axis_bounds": {axis: PATIENT_BOUNDS[axis] for axis in axes},
        "shape": first.shape,
        "patient_axes": PATIENT_AXES,
        "coordinate_order": "C order with ij indexing (second varied axis fastest)",
        "fixed_patient": fixed_patient,
        "fixed_device": {axis: nominal[axis] for axis in DEVICE_AXES},
        "device_delay_unit": "ms (integer plant steps)",
    }
    return Grid2D(axes, axis_values, coordinates, metadata)


def evaluate_grid(
    grid: Grid2D,
    controllers: Controller | Mapping[int, Controller],
    level: str = "nominal",
) -> GridResult:
    """Score all four harness tasks, vectorized over the grid for each seed.

    A standalone controller is stored under None. For seeded runs, summaries
    across seeds use the per-seed task arrays and the per-seed worst-case arrays
    independently. IQR is the 75th percentile minus the 25th percentile.
    """
    level = level.lower()
    if level not in SPEC_LIMITS:
        raise ValueError(f"Unknown specification level: {level!r}")
    if isinstance(controllers, Controller):
        seeded = {None: controllers}
    elif isinstance(controllers, Mapping) and controllers:
        if any(not isinstance(seed, Integral) or isinstance(seed, bool) for seed in controllers):
            raise ValueError("Controller seed keys must be integers")
        if any(not isinstance(controller, Controller) for controller in controllers.values()):
            raise TypeError("Each seed must map to a Controller subclass instance")
        seeded = dict(sorted(controllers.items()))
    else:
        raise ValueError("Pass a controller or a nonempty mapping of seeds to controllers")

    params = from_patient_coords(grid.coordinates, nominal_device=True)
    task_names = tuple(get_task_suite())
    margin_names = ("m_rom", "m_track", "m_int", "margin")
    per_seed = {}
    for seed, controller in seeded.items():
        results = harness.evaluate_controller(controller, params, level=level)
        task_metrics = {
            name: np.stack([getattr(results[task].margins, name) for task in task_names])
            .reshape(len(task_names), *grid.shape)
            for name in margin_names
        }
        per_seed[seed] = GridMargins(**task_metrics, worst_case=task_metrics["margin"].min(axis=0))

    summary = {name: {} for name in ("mean", "median", "min", "iqr")}
    for field in fields(GridMargins):
        values = np.stack([getattr(result, field.name) for result in per_seed.values()])
        q25, q75 = np.percentile(values, [25, 75], axis=0)
        summary["mean"][field.name] = values.mean(axis=0)
        summary["median"][field.name] = np.median(values, axis=0)
        summary["min"][field.name] = values.min(axis=0)
        summary["iqr"][field.name] = q75 - q25
    aggregate = {name: GridMargins(**metrics) for name, metrics in summary.items()}
    return GridResult(grid, level, task_names, per_seed, aggregate)


def attach_conformal_overlay(
    grid_result: GridResult,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    region_labels: np.ndarray,
    *,
    predictions: np.ndarray | None = None,
    coordinates: np.ndarray | None = None,
) -> GridResult:
    """Attach external predictions and intervals in flat or 20x20 grid order.

    Coordinates, if supplied, must exactly match the ordered (400, 5) grid.
    Labels are certified_safe (lower >= 0), certified_unsafe (upper < 0), or
    uncertain. Unbounded intervals can represent an uninformative prediction.
    """
    grid = grid_result.grid
    if coordinates is not None and not np.array_equal(coordinates, grid.coordinates):
        raise ValueError("Overlay coordinates must exactly match the ordered grid coordinates")

    def as_grid(values: np.ndarray, name: str, dtype=None) -> np.ndarray:
        array = np.array(values, dtype=dtype, copy=True)
        if array.shape not in (grid.shape, (len(grid.coordinates),)):
            raise ValueError(f"{name} must have shape {grid.shape} or ({len(grid.coordinates)},)")
        return array.reshape(grid.shape)

    lower = as_grid(lower_bounds, "lower_bounds", np.float64)
    upper = as_grid(upper_bounds, "upper_bounds", np.float64)
    if (np.any(np.isnan(lower) | np.isnan(upper)) or np.any(lower > upper)
            or np.any(np.isposinf(lower) | np.isneginf(upper))):
        raise ValueError("Overlay requires ordered intervals with valid lower and upper bounds")
    regions = as_grid(region_labels, "region_labels")
    expected = tag_patient_coords(grid.coordinates)["region_labels"].reshape(grid.shape)
    if not np.array_equal(regions, expected):
        raise ValueError("region_labels must match the grid's ordered ID/OOD labels")
    predicted = None
    if predictions is not None:
        predicted = as_grid(predictions, "predictions", np.float64)
        if not np.all(np.isfinite(predicted)):
            raise ValueError("predictions must be finite")

    decisions = np.where(lower >= 0, "certified_safe", np.where(upper < 0, "certified_unsafe", "uncertain"))
    return replace(grid_result, overlay=ConformalOverlay(lower, upper, regions, decisions, predicted))
