"""Dimensionless clinical margins from true plant samples (time, patient)."""

from dataclasses import dataclass

import numpy as np

from plant.dynamics import VectorizedElbowPlant
from plant.patient import BatchParams


@dataclass(frozen=True)
class SpecLimits:
    q_min: float
    q_max: float
    e_max: float
    gamma_tau: float


SPEC_LIMITS = {
    "nominal": SpecLimits(*np.deg2rad([25.0, 135.0]), 0.050, 1.50),
    "strict": SpecLimits(*np.deg2rad([27.5, 132.5]), 0.025, 1.25),
    "lenient": SpecLimits(*np.deg2rad([22.5, 137.5]), 0.075, 1.75),
}


@dataclass(frozen=True)
class MarginResult:
    """One entry per patient; nonnegative margin means all requirements pass."""

    m_rom: np.ndarray
    m_track: np.ndarray
    m_int: np.ndarray
    margin: np.ndarray

    @property
    def passed(self) -> np.ndarray:
        return self.margin >= 0.0


def margins_from_metrics(q_min, q_max, rms_error, peak_torque, ideal_peak,
                         level: str = "nominal") -> MarginResult:
    """Score per-patient sufficient statistics, shared by offline and streaming use.

    A zero ideal peak is undefined under the registered normalization and rejected.
    Nonfinite measurements are rejected rather than counted as passing rollouts.
    """
    try:
        limits = SPEC_LIMITS[level.lower()]
    except KeyError:
        raise ValueError(f"Unknown specification level: {level!r}") from None
    values = np.broadcast_arrays(*[np.asarray(x, dtype=np.float64) for x in
                                  (q_min, q_max, rms_error, peak_torque, ideal_peak)])
    if not all(np.all(np.isfinite(x)) for x in values):
        raise ValueError("Margin metrics must be finite")
    low, high, rms, peak, ideal = values
    if np.any(ideal <= 0):
        raise ValueError("Ideal torque peak must be positive")
    if np.any(low > high) or np.any(rms < 0) or np.any(peak < 0):
        raise ValueError("Invalid extrema, RMS error, or torque peak")
    m_rom = np.minimum(low - limits.q_min, limits.q_max - high) / (limits.q_max - limits.q_min)
    m_track = (limits.e_max - rms) / limits.e_max
    cap = limits.gamma_tau * ideal
    m_int = (cap - peak) / cap
    return MarginResult(m_rom, m_track, m_int, np.minimum.reduce([m_rom, m_track, m_int]))


def compute_spec_margin(q, q_ref, qd_ref, qdd_ref, tau_int, params: BatchParams,
                        level: str = "nominal") -> MarginResult:
    """Score histories on a common sample grid including initial and final states.

    q and tau_int have shape (n_samples, n_envs). Reference arrays may have
    that shape, or (n_samples,) for a reference shared by all patients.
    Only this evaluator sees patient parameters; ideal torque uses the frozen plant.
    """
    q = np.asarray(q, dtype=np.float64)
    tau_int = np.asarray(tau_int, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] == 0 or q.shape[1] != params.n_envs or tau_int.shape != q.shape:
        raise ValueError("q and tau_int must have shape (n_samples, n_envs)")
    refs = []
    for ref in (q_ref, qd_ref, qdd_ref):
        arr = np.asarray(ref, dtype=np.float64)
        if arr.shape == (q.shape[0],):
            arr = arr[:, None]
        refs.append(np.broadcast_to(arr, q.shape))
    if not all(np.all(np.isfinite(x)) for x in (q, tau_int, *refs)):
        raise ValueError("Rollout samples must be finite")
    ideal = VectorizedElbowPlant(params).ideal_inverse_dynamics_torque(*refs)
    return margins_from_metrics(
        q.min(axis=0), q.max(axis=0), np.sqrt(np.mean((q - refs[0]) ** 2, axis=0)),
        np.max(np.abs(tau_int), axis=0), np.max(np.abs(ideal), axis=0), level,
    )
