"""Abstract controller contract shared by classical, pure RL, and hybrid controllers.

Every controller in `controllers/` MUST subclass `Controller` and adhere strictly
to the observation dictionary contract defined in `spec/plant_spec.md` (Section 7):
  - Controllers run at 200 Hz (dt = 0.005 s) over vectorized batches of shape (n_envs,).
  - Controllers receive ONLY quantized joint angle `q`, finite-difference velocity `qd`,
    noise-free reference `(q_ref, qd_ref, qdd_ref)`, and simulation time `t`.
  - Controllers NEVER see hidden patient parameters, true velocity, or interaction torque.
  - Controllers output raw commanded torque `tau_cmd` of shape (n_envs,); saturation and
    command delay are applied exclusively by the simulation harness.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Mapping, TypedDict
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


class ObservationDict(TypedDict):
    """Exact observation dictionary passed at each 200 Hz control tick."""

    q: FloatArray        # Quantized elbow flexion angle [rad], shape (n_envs,)
    qd: FloatArray       # Finite-difference angular velocity [rad/s], shape (n_envs,)
    q_ref: FloatArray    # Reference angle [rad], shape (n_envs,)
    qd_ref: FloatArray   # Reference angular velocity [rad/s], shape (n_envs,)
    qdd_ref: FloatArray  # Reference angular acceleration [rad/s^2], shape (n_envs,)
    t: FloatArray        # Elapsed trial time [s], shape (n_envs,)


REQUIRED_OBS_KEYS = ("q", "qd", "q_ref", "qd_ref", "qdd_ref", "t")


class Controller(ABC):
    """Abstract base class for all classical, RL, and hybrid exoskeleton controllers."""

    def __init__(self, name: str, dt: float = 0.005) -> None:
        self.name = name
        self.dt = float(dt)
        self.n_envs: int = 0
        self.nominal_params: Dict[str, float] = {}

    def reset(self, n_envs: int, nominal_params: Mapping[str, float]) -> None:
        """Reset internal controller states (e.g., integrators, filters) for a new batch.

        Args:
            n_envs: Number of parallel environments/patients in the batch.
            nominal_params: Dictionary of nominal plant parameters from `get_nominal_dict()`.
        """
        if n_envs <= 0:
            raise ValueError(f"n_envs must be positive, got {n_envs}")
        self.n_envs = int(n_envs)
        self.nominal_params = dict(nominal_params)
        self._on_reset()

    @abstractmethod
    def _on_reset(self) -> None:
        """Allocate or zero internal batch arrays of length `self.n_envs`."""

    @abstractmethod
    def act(self, obs: ObservationDict) -> FloatArray:
        """Compute unsaturated actuator torque command `tau_cmd` [N*m] of shape (n_envs,)."""

    def validate_obs(self, obs: ObservationDict) -> None:
        """Optional helper for tests to verify observation keys and shapes."""
        for key in REQUIRED_OBS_KEYS:
            if key not in obs:
                raise KeyError(f"Missing required observation key: '{key}'")
            arr = np.asarray(obs[key])
            if arr.shape != (self.n_envs,):
                raise ValueError(
                    f"Observation '{key}' expected shape {(self.n_envs,)}, got {arr.shape}"
                )

    def get_config(self) -> Dict[str, Any]:
        """Return serializable controller parameters/hyperparameters for audit logging."""
        return {"name": self.name, "dt": self.dt}
