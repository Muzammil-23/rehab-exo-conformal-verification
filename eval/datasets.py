"""Generate evaluation-only patient banks and their reproducibility manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from plant.params import DEVICE_AXES, GUM_TABLE, PATIENT_AXES, PATIENT_PARAMS
from plant.patient import BatchParams, sample_batch
from tuning.make_tune_bank import DEFAULT_PATH as DEFAULT_TUNE_BANK_PATH
from tuning.make_tune_bank import TUNE_BANK_SEED
from tuning.tune_classical import load_tune_bank


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "results" / "patient_splits"
SPLIT_SEEDS = {
    "surrogate_fit": 20261201,
    "calibration": 20261202,
    "test": 20261203,
    "shift_test": 20261204,
}
SPLIT_SIZE = 1000
PATIENT_BOUNDS = {
    axis: (0.0, 1.0) if axis == "u_anthro" else (GUM_TABLE[axis].lower, GUM_TABLE[axis].upper)
    for axis in PATIENT_AXES
}
CENTRAL_60_BOUNDS = {
    axis: (0.2, 0.8) if axis == "u_anthro" else GUM_TABLE[axis].central_60_range()
    for axis in PATIENT_AXES
}
CENTRAL_60_RADIUS = 0.3
_KS_LOWER, _KS_UPPER = PATIENT_BOUNDS["k_s"]
SPASTICITY_CUTOFFS = tuple(_KS_LOWER + (_KS_UPPER - _KS_LOWER) * i / 3 for i in (1, 2))
SPASTICITY_LABELS = ("low", "moderate", "severe")


def spasticity_strata(k_s: np.ndarray | float) -> np.ndarray:
    """Label the full-box k_s tertiles. Each cutoff belongs to the higher stratum."""
    gains = np.asarray(k_s, dtype=np.float64)
    if not np.all(np.isfinite(gains)) or np.any((gains < _KS_LOWER) | (gains > _KS_UPPER)):
        raise ValueError("k_s must be finite and inside its full GUM bounds")
    indices = np.searchsorted(SPASTICITY_CUTOFFS, gains, side="right")
    return np.asarray(np.asarray(SPASTICITY_LABELS)[indices])


def tag_patient_coords(coords: np.ndarray) -> dict[str, np.ndarray]:
    """Tag rows in PATIENT_AXES order by normalized distance, region, and severity."""
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != len(PATIENT_AXES):
        raise ValueError(f"Expected patient coordinates of shape (n, {len(PATIENT_AXES)})")
    low, high = np.asarray([PATIENT_BOUNDS[axis] for axis in PATIENT_AXES]).T
    if not np.all(np.isfinite(coords)) or np.any((coords < low) | (coords > high)):
        raise ValueError("Patient coordinates must be finite and inside the full box")
    central_low, central_high = np.asarray([CENTRAL_60_BOUNDS[axis] for axis in PATIENT_AXES]).T
    inside = np.all((central_low <= coords) & (coords <= central_high), axis=1)
    distance = np.max(np.abs((coords - low) / (high - low) - 0.5), axis=1)
    # Resolve roundoff at the inclusive central-box boundary in physical coordinates.
    distance = np.where(
        inside, np.minimum(distance, CENTRAL_60_RADIUS),
        np.maximum(distance, np.nextafter(CENTRAL_60_RADIUS, np.inf)),
    )
    return {
        "linf_distance": distance,
        "region_labels": np.where(inside, "ID", "OOD"),
        "spasticity_strata": spasticity_strata(coords[:, PATIENT_AXES.index("k_s")]),
    }


def verify_disjoint(batches: Mapping[str, BatchParams]) -> None:
    """Reject exact duplicate patient rows, even when device nuisance draws differ."""
    seen: dict[tuple[float, ...], str] = {}
    for name, params in batches.items():
        coords = params.patient_matrix()
        if not np.all(np.isfinite(coords)):
            raise ValueError(f"Nonfinite patient row in {name}")
        for row in coords:
            key = tuple(row)
            if key in seen:
                raise ValueError(f"Duplicate patient row in {seen[key]} and {name}")
            seen[key] = name


def generate_splits(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    tune_bank_path: str | Path = DEFAULT_TUNE_BANK_PATH,
) -> dict:
    """Write four NPZ files and manifest.json after checking all five banks.

    Each NPZ contains BatchParams fields, the ordered patient_coords matrix,
    annotation vectors, and seed/regime/count metadata. Paths in the manifest
    are relative to its directory where possible.
    """
    output_dir = Path(output_dir).resolve()
    tune_bank_path = Path(tune_bank_path).resolve()
    filenames = {name: f"{name}.npz" for name in SPLIT_SEEDS}
    if (output_dir.is_relative_to(DEFAULT_TUNE_BANK_PATH.parent.resolve())
            or tune_bank_path in {output_dir / name for name in (*filenames.values(), "manifest.json")}):
        raise ValueError("Evaluation split output must be separate from the frozen tune bank and logs")

    tune_bank = load_tune_bank(tune_bank_path)
    batches = {"tune_bank": tune_bank}
    for name, seed in SPLIT_SEEDS.items():
        rng = np.random.default_rng(seed)
        batch = sample_batch(SPLIT_SIZE, rng, regime="full")
        if name == "shift_test":
            # Preserve frozen sampling for every other axis and the device draws.
            batch = replace(batch, k_s=rng.uniform(SPASTICITY_CUTOFFS[1], _KS_UPPER, SPLIT_SIZE))
        batches[name] = batch
    verify_disjoint(batches)

    try:
        tune_filename = os.path.relpath(tune_bank_path, output_dir)
    except ValueError:  # Paths on different Windows drives.
        tune_filename = str(tune_bank_path)
    entries = {
        "tune_bank": {
            "file": Path(tune_filename).as_posix(), "seed": TUNE_BANK_SEED,
            "n_envs": tune_bank.n_envs, "regime": "central_60",
            "sha256": hashlib.sha256(tune_bank_path.read_bytes()).hexdigest(),
        },
    }
    archives = {}
    for name, seed in SPLIT_SEEDS.items():
        batch = batches[name]
        coords = batch.patient_matrix()
        regime = "severe_spasticity" if name == "shift_test" else "full"
        with BytesIO() as stream:
            np.savez_compressed(
                stream, **batch.to_dict(), patient_coords=coords, **tag_patient_coords(coords),
                seed=seed, regime=regime, n_envs=batch.n_envs,
            )
            archives[filenames[name]] = stream.getvalue()
        entries[name] = {
            "file": filenames[name], "seed": seed, "n_envs": batch.n_envs, "regime": regime,
            "sha256": hashlib.sha256(archives[filenames[name]]).hexdigest(),
        }
    if len({entry["sha256"] for entry in entries.values()}) != len(entries):
        raise ValueError("Evaluation and tune bank SHA-256 hashes must all be distinct")

    manifest = {
        "schema_version": 1,
        "rng": "numpy.random.default_rng (PCG64)",
        "numpy_version": np.__version__,
        "patient_axes": PATIENT_AXES,
        "parameter_bounds": {
            "patient_full": PATIENT_BOUNDS,
            "patient_central_60": CENTRAL_60_BOUNDS,
            "physical_patient_full": {
                name: (GUM_TABLE[name].lower, GUM_TABLE[name].upper) for name in PATIENT_PARAMS
            },
            "physical_patient_central_60": {
                name: GUM_TABLE[name].central_60_range() for name in PATIENT_PARAMS
            },
            "device_full": {name: (GUM_TABLE[name].lower, GUM_TABLE[name].upper) for name in DEVICE_AXES},
            "device_delay_steps": list(range(int(GUM_TABLE["T_d"].lower), int(GUM_TABLE["T_d"].upper) + 1)),
        },
        "central_60_linf_radius": CENTRAL_60_RADIUS,
        "spasticity_strata": {
            "axis": "k_s", "method": "full-box tertiles", "cutoffs": SPASTICITY_CUTOFFS,
            "labels": SPASTICITY_LABELS, "cutoff_inclusion": "higher stratum",
        },
        "shift_distribution": {
            "scenario": "severe_spasticity",
            "definition": "Documented RQ3 scenario using the upper k_s tertile of the full GUM box",
            "k_s": {"distribution": "uniform", "bounds": (SPASTICITY_CUTOFFS[1], _KS_UPPER)},
            "other_patient_axes": "independent full-box uniform draws with coupled anthropometrics",
            "device_axes": "unchanged full GUM distributions, including discrete uniform T_d",
            "rng_draw_order": "sample_batch(full) followed by an independent replacement draw for k_s",
        },
        "splits": entries,
    }
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as staging:
        stage = Path(staging)
        for filename, data in archives.items():
            (stage / filename).write_bytes(data)
        (stage / "manifest.json").write_text(manifest_text, encoding="utf-8", newline="\n")
        for filename in (*archives, "manifest.json"):
            (stage / filename).replace(output_dir / filename)
    return json.loads(manifest_text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--tune-bank", type=Path, default=DEFAULT_TUNE_BANK_PATH)
    args = parser.parse_args()
    generate_splits(args.output_dir, tune_bank_path=args.tune_bank)
    print(f"Wrote evaluation banks and manifest to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
