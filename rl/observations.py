"""Stateless policy encoding shared by Gym training and controller inference.

No running normalization, patient/device metadata, or simulator state is used.
Feature order is part of the checkpoint contract.
"""

from collections.abc import Mapping

import numpy as np

from controllers.base import REQUIRED_OBS_KEYS


POLICY_FEATURES = ("q_error", "qd_error", "q_ref", "qd_ref", "qdd_ref",
                   "sin_q_ref", "t")


def encode_observation(obs: Mapping[str, np.ndarray]) -> np.ndarray:
    """Map exactly the six controller keys to float32 (n_envs, 7) features."""
    if set(obs) != set(REQUIRED_OBS_KEYS):
        raise ValueError("Policy input must contain exactly the six controller observation keys")
    values = {key: np.asarray(obs[key], dtype=np.float64) for key in REQUIRED_OBS_KEYS}
    shape = values["q"].shape
    if len(shape) != 1 or shape[0] == 0:
        raise ValueError("Controller observations must have shape (n_envs,)")
    if any(value.shape != shape or not np.all(np.isfinite(value)) for value in values.values()):
        raise ValueError("Controller observations must be finite arrays of matching shape")
    features = np.column_stack((
        values["q"] - values["q_ref"], values["qd"] - values["qd_ref"],
        values["q_ref"], values["qd_ref"], values["qdd_ref"],
        np.sin(values["q_ref"]), values["t"],
    )).astype(np.float32)
    if not np.all(np.isfinite(features)):
        raise ValueError("Policy features overflowed float32")
    return features


def action_to_torque(action: np.ndarray, n_envs: int, tau_max: float) -> np.ndarray:
    """Scale normalized policy actions to raw float64 torque; never saturate.

    The policy normally emits [-1, 1]. Saturation remains exclusively in the
    plant, including for out-of-range commands and future residual composition.
    """
    values = np.asarray(action, dtype=np.float64)
    if values.shape == (n_envs, 1):
        values = values[:, 0]
    if values.shape != (n_envs,) or not np.all(np.isfinite(values)):
        raise ValueError("Policy actions must be finite with shape (n_envs, 1) or (n_envs,)")
    if not np.isfinite(tau_max) or tau_max <= 0:
        raise ValueError("Nominal tau_max must be finite and positive")
    command = values * tau_max
    if not np.all(np.isfinite(command)):
        raise ValueError("Nonfinite raw torque command")
    return command
