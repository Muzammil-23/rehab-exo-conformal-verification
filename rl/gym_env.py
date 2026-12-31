"""Shared 200 Hz Gymnasium environment for pure and residual SAC.

Each Gym instance wraps one row of the vectorized plant. Evaluation continues
to batch all 200 patients in eval.harness. The frozen task suite determines
episode lengths; the finite task horizon is represented as a truncation.
"""

from dataclasses import asdict, dataclass
from collections.abc import Mapping
from types import MappingProxyType

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from controllers.base import Controller
from controllers.residual_sac import (DEFAULT_PID_PATH, PIDGCController, load_pid_params,
                                      residual_action_to_torque)
from eval.spec_margin import SPEC_LIMITS
from plant.dynamics import VectorizedElbowPlant
from plant.params import CONTROL_DT, SUBSTEPS_PER_TICK, get_nominal_dict
from plant.patient import sample_batch
from plant.trajectories import get_task_suite
from rl.observations import POLICY_FEATURES, action_to_torque, encode_observation


@dataclass(frozen=True)
class RewardWeights:
    """Nonnegative weights; tracking uses radians and radians/second.

    Action and action-change costs are squared fractions of nominal tau_max.
    Residual effort and smoothness use normalized residual actions (only in
    residual mode), independently of the total commanded torque costs.
    ROM cost is a squared hinge beginning barrier_width inside each ROM limit.
    """

    tracking: float = 10.0
    velocity: float = 0.25
    action: float = 0.01
    smoothness: float = 0.05
    rom: float = 5.0
    residual_effort: float = 0.01
    residual_smoothness: float = 0.05

    def __post_init__(self):
        if any(not np.isfinite(value) or value < 0 for value in asdict(self).values()):
            raise ValueError("Reward weights must be finite and nonnegative")


class ElbowExoEnv(gym.Env):
    """Fresh central_60 patient and uniform task draw at every reset.

    mode='pure' maps the policy action directly to nominal torque units.
    mode='residual' adds residual_scale * normalized action (N*m) to a frozen Controller's
    raw command. The base receives only the same six-key measured observation
    and nominal parameters. Neither mode clips torque before the plant.
    """

    metadata = {"render_modes": [], "render_fps": 200}

    def __init__(self, *, regime: str = "central_60", mode: str = "pure",
                 base_controller: Controller | None = None,
                 residual_scale: float = 1.0,
                 pid_path=DEFAULT_PID_PATH, pid_params: Mapping | None = None,
                 reward_weights: RewardWeights | Mapping[str, float] | None = None,
                 barrier_width: float = float(np.deg2rad(5.0))):
        super().__init__()
        if regime != "central_60":
            raise ValueError("RL training is restricted to regime='central_60'")
        if mode not in ("pure", "residual"):
            raise ValueError("mode must be 'pure' or 'residual'")
        if mode == "pure" and base_controller is not None:
            raise ValueError("A base_controller requires mode='residual'")
        if mode == "residual":
            if base_controller is not None and not isinstance(base_controller, Controller):
                raise TypeError("Residual mode requires a Controller base_controller")
            if base_controller is not None and not np.isclose(base_controller.dt, CONTROL_DT, rtol=0, atol=1e-12):
                raise ValueError("Base controller must run at CONTROL_DT (0.005 s)")
        if not np.isfinite(residual_scale) or residual_scale <= 0:
            raise ValueError("residual_scale must be finite and positive")
        limits = SPEC_LIMITS["nominal"]
        if not np.isfinite(barrier_width) or not 0 < barrier_width < (limits.q_max - limits.q_min) / 2:
            raise ValueError("barrier_width must be positive and smaller than half the ROM span")
        self.regime = regime
        self.mode = mode
        self.base_controller = base_controller
        self._pid_params = (MappingProxyType(load_pid_params(pid_path, params=pid_params))
                            if mode == "residual" and base_controller is None else None)
        self.residual_scale = float(residual_scale)
        self.reward_weights = (reward_weights if isinstance(reward_weights, RewardWeights)
                               else RewardWeights(**dict(reward_weights or {})))
        self.barrier_width = float(barrier_width)
        self.nominal_params = get_nominal_dict()
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf,
                                            shape=(len(POLICY_FEATURES),), dtype=np.float32)
        self._tasks = tuple(get_task_suite().values())
        self._plant = None
        self._obs = None
        self._needs_reset = True

    def controller_observation(self) -> dict[str, np.ndarray]:
        """Return independent copies of the public six-key observation only."""
        if self._obs is None:
            raise RuntimeError("Call reset() before requesting observations")
        return {key: value.copy() for key, value in self._obs.items()}

    def _set_observation(self, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        self._obs = {
            "q": q.copy(), "qd": qd.copy(),
            "q_ref": np.array([self._references[0][self._tick]], dtype=np.float64),
            "qd_ref": np.array([self._references[1][self._tick]], dtype=np.float64),
            "qdd_ref": np.array([self._references[2][self._tick]], dtype=np.float64),
            "t": np.array([self._tick * CONTROL_DT], dtype=np.float64),
        }
        return encode_observation(self._obs)[0]

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if options:
            raise ValueError("Reset options cannot override the patient or task distribution")
        params = sample_batch(1, seed=self.np_random, regime="central_60")
        self._task = self._tasks[int(self.np_random.integers(len(self._tasks)))]
        self._n_ticks = int(round(self._task.duration / CONTROL_DT))
        if self._n_ticks <= 0 or not np.isclose(
                self._n_ticks * CONTROL_DT, self._task.duration, rtol=0, atol=1e-12):
            raise ValueError("Task duration must be a positive multiple of CONTROL_DT")
        self._references = self._task.eval_fn(np.arange(self._n_ticks + 1) * CONTROL_DT)
        self._plant = VectorizedElbowPlant(params)
        q, qd = self._plant.reset(self._task.q_init, self._task.qd_init)
        qd.fill(0.0)
        self._tick = 0
        self._previous_command = 0.0
        self._previous_residual_action = 0.0
        if self._pid_params is not None:
            self.base_controller = PIDGCController(**self._pid_params)
        if self.base_controller is not None:
            self.base_controller.reset(1, dict(self.nominal_params))
        observation = self._set_observation(q, qd)
        self._needs_reset = False
        # No patient/device parameters or true-state diagnostics in info.
        return observation, {}

    def _reward(self, command: float, residual_action: float = 0.0) -> tuple[float, dict[str, float]]:
        q = float(self._obs["q"][0])
        limits = SPEC_LIMITS["nominal"]
        low = max((limits.q_min + self.barrier_width - q) / self.barrier_width, 0.0)
        high = max((q - limits.q_max + self.barrier_width) / self.barrier_width, 0.0)
        scale = self.nominal_params["tau_max"]
        costs = {
            "tracking": abs(q - float(self._obs["q_ref"][0])),
            "velocity": abs(float(self._obs["qd"][0] - self._obs["qd_ref"][0])),
            "action": (command / scale) ** 2,
            "smoothness": ((command - self._previous_command) / scale) ** 2,
            "rom": low ** 2 + high ** 2,
        }
        if self.mode == "residual":
            costs["residual_effort"] = residual_action ** 2
            costs["residual_smoothness"] = (residual_action - self._previous_residual_action) ** 2
        reward = -sum(getattr(self.reward_weights, key) * value for key, value in costs.items())
        if not np.isfinite(reward):
            raise FloatingPointError("Nonfinite measured-state reward")
        return float(reward), costs

    def step(self, action):
        if self._needs_reset:
            raise RuntimeError("Call reset() before step() and after episode truncation")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (1,):
            raise ValueError("Gym action must have shape (1,)")
        if self.mode == "residual":
            residual = residual_action_to_torque(action, 1, self.residual_scale)
            base = np.asarray(self.base_controller.act(self.controller_observation()), dtype=np.float64)
            if base.shape != (1,) or not np.all(np.isfinite(base)):
                raise ValueError("Base controller command must be finite with shape (1,)")
            command = base + residual
        else:
            command = action_to_torque(action, 1, self.nominal_params["tau_max"])
        if not np.all(np.isfinite(command)):
            raise ValueError("Nonfinite raw torque command")
        q, qd = self._plant.step_control_tick(
            command, substeps=SUBSTEPS_PER_TICK, control_dt=CONTROL_DT)
        self._tick += 1
        observation = self._set_observation(q, qd)
        reward, costs = self._reward(float(command[0]), float(action[0]))
        self._previous_command = float(command[0])
        self._previous_residual_action = float(action[0])
        truncated = self._tick >= self._n_ticks
        self._needs_reset = truncated
        return observation, reward, False, truncated, {"reward_costs": costs}
