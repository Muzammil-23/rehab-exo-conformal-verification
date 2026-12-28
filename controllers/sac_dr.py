"""Deterministic, vectorized SAC-DR inference under the frozen Controller API."""

from pathlib import Path

import numpy as np

from controllers.base import Controller
from plant.params import CONTROL_DT
from rl.observations import POLICY_FEATURES, action_to_torque, encode_observation


class SACDRController(Controller):
    """Load a SAC checkpoint, or wrap a live model for validation during training.

    Checkpoints must use the shared seven-feature encoding and normalized
    one-dimensional action space. No VecNormalize statistics are required.
    """

    def __init__(self, checkpoint: str | Path | None = None, *, model=None,
                 device: str = "cpu"):
        super().__init__(name="sac_dr", dt=CONTROL_DT)
        if (checkpoint is None) == (model is None):
            raise ValueError("Supply exactly one of checkpoint or model")
        self.checkpoint = str(checkpoint) if checkpoint is not None else None
        if checkpoint is not None:
            from stable_baselines3 import SAC

            model = SAC.load(str(checkpoint), device=device)
        if not callable(getattr(model, "predict", None)):
            raise TypeError("Model must implement predict(observation, deterministic=True)")
        if getattr(model.observation_space, "shape", None) != (len(POLICY_FEATURES),):
            raise ValueError("Checkpoint observation space does not match POLICY_FEATURES")
        action_space = model.action_space
        if (action_space.shape != (1,) or not np.all(action_space.low == -1.0)
                or not np.all(action_space.high == 1.0)):
            raise ValueError("Checkpoint must use normalized action space [-1, 1] of shape (1,)")
        self.model = model

    def reset(self, n_envs: int, nominal_params: dict) -> None:
        super().reset(n_envs, nominal_params)

    def _on_reset(self) -> None:
        self._tau_max = float(self.nominal_params["tau_max"])
        if not np.isfinite(self._tau_max) or self._tau_max <= 0:
            raise ValueError("Nominal tau_max must be finite and positive")

    def act(self, obs: dict) -> np.ndarray:
        if self.n_envs <= 0:
            raise RuntimeError("Call reset() before act()")
        self.validate_obs(obs)
        features = encode_observation(obs)
        action, _ = self.model.predict(features, deterministic=True)
        return action_to_torque(action, self.n_envs, self._tau_max)

    def get_config(self) -> dict:
        return {**super().get_config(), "checkpoint": self.checkpoint,
                "deterministic": True, "observation_features": list(POLICY_FEATURES)}
