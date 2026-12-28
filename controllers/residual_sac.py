"""Deterministic SAC residuals added to a frozen, tuned PID+GC controller."""

from collections.abc import Mapping
import json
from pathlib import Path
from types import MappingProxyType

import numpy as np

from controllers.base import Controller
from controllers.pid_gc import PIDGC as PIDGCController
from controllers.sac_dr import SACDRController
from plant.params import CONTROL_DT
from rl.observations import POLICY_FEATURES, action_to_torque, encode_observation


DEFAULT_PID_PATH = Path(__file__).resolve().parents[1] / "tuning/logs/pid_gc_best.json"


def load_pid_params(path=DEFAULT_PID_PATH, *, params=None) -> dict:
    """Read flat, best_params, or classical audit gains schemas; never retune.

    Explicit params are a saved snapshot used to reproduce a tuned experiment.
    Missing gains fail rather than silently substituting untuned PID defaults.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8")) if params is None else dict(params)
    if not isinstance(data, Mapping):
        raise ValueError("PID configuration must be an object")
    data = data.get("best_params", data.get("gains", data))
    required = {"kp", "ki", "kd"}
    allowed = required | {"integral_limit", "inertia_feedforward", "dt", "name"}
    if not isinstance(data, Mapping) or not required <= set(data) or set(data) - allowed:
        raise ValueError("PID configuration must contain tuned kp, ki, kd and supported PID options")
    gains = {key: value for key, value in data.items() if key != "name"}
    if "inertia_feedforward" in gains and type(gains["inertia_feedforward"]) is not bool:
        raise ValueError("PID inertia_feedforward must be boolean")
    base = PIDGCController(**gains)
    if base.dt != CONTROL_DT:
        raise ValueError("Frozen PID must run at CONTROL_DT (0.005 s)")
    return {key: value for key, value in base.get_config().items() if key != "name"}


def residual_action_to_torque(action, n_envs: int, residual_scale: float) -> np.ndarray:
    """Bounded residual authority in N*m; reject invalid actions, never clip torque."""
    command = action_to_torque(action, n_envs, residual_scale)
    if np.any(np.abs(np.asarray(action, dtype=np.float64)) > 1.0):
        raise ValueError("Residual policy actions must be normalized to [-1, 1]")
    return command


class ResidualSACController(Controller):
    """The policy and frozen base see the same measured six-key observation.

    residual_scale is the positive residual authority in N*m, independent of
    actuator saturation. Reset only clears PID state; it never consumes an act
    call, so zero residual preserves the PID integral trajectory exactly.
    """

    def __init__(self, checkpoint: str | Path | None = None, *, model=None,
                 residual_scale: float | None = None, pid_path=DEFAULT_PID_PATH,
                 pid_params: Mapping | None = None, device: str = "cpu"):
        super().__init__("residual_sac", CONTROL_DT)
        # Reuse checkpoint loading and space validation without changing SAC-DR.
        adapter = SACDRController(checkpoint=checkpoint, model=model, device=device)
        self.model = adapter.model
        self.checkpoint = adapter.checkpoint
        saved = getattr(self.model, "residual_sac_config", {})
        if residual_scale is None:
            residual_scale = saved.get("residual_scale", 1.0)
        if pid_params is None and pid_path == DEFAULT_PID_PATH:
            pid_params = saved.get("pid_params")
        if not np.isfinite(residual_scale) or residual_scale <= 0:
            raise ValueError("residual_scale must be finite and positive")
        self.residual_scale = float(residual_scale)
        self.pid_params = MappingProxyType(load_pid_params(pid_path, params=pid_params))

    def _on_reset(self) -> None:
        self.base_controller = PIDGCController(**self.pid_params)
        self.base_controller.reset(self.n_envs, self.nominal_params)

    def act(self, obs: dict) -> np.ndarray:
        if self.n_envs <= 0:
            raise RuntimeError("Call reset() before act()")
        self.validate_obs(obs)
        features = encode_observation(obs)
        action, _ = self.model.predict(features, deterministic=True)
        residual = residual_action_to_torque(action, self.n_envs, self.residual_scale)
        command = self.base_controller.act(obs) + residual
        if not np.all(np.isfinite(command)):
            raise ValueError("Nonfinite raw torque command")
        return np.asarray(command, dtype=np.float64)

    def get_config(self) -> dict:
        return {**super().get_config(), "checkpoint": self.checkpoint,
                "residual_scale": self.residual_scale, "pid_params": dict(self.pid_params),
                "deterministic": True, "observation_features": list(POLICY_FEATURES)}
