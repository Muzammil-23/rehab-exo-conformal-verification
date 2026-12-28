"""PID with a causal nominal inverse-model disturbance observer."""

import numpy as np

from controllers.base import FloatArray, ObservationDict
from controllers.pid_gc import PIDGC


class DOBPID(PIDGC):
    """Estimate extra resistive load using only measured velocity and past commands.

    With nominal dynamics J*qdd + h(q,qd) = u - d, the load residual at tick k
    is u[k-1] - J*(qd[k]-qd[k-1])/dt - h(q[k-1],qd[k-1]).
    Q(z) is a first-order low-pass with pole a=exp(-2*pi*q_filter_hz*dt):
    d_hat[k] = a*d_hat[k-1] + (1-a)*residual[k]. Compensation adds d_hat.

    The first tick initializes history with a zero estimate. Delay, saturation,
    and encoder differentiation contribute model error; disturbance_limit bounds
    the estimate in N*m to prevent observer windup. Commands remain unconstrained.
    No measured actuator or interaction torque is used.
    """

    def __init__(self, kp: float = 40.0, ki: float = 5.0, kd: float = 4.0,
                 integral_limit: float = 0.5, inertia_feedforward: bool = True,
                 q_filter_hz: float = 5.0, disturbance_limit: float = 5.0,
                 dt: float = 0.005) -> None:
        super().__init__(kp, ki, kd, integral_limit, inertia_feedforward, dt)
        self.name = "dob_pid"
        for key, value in dict(q_filter_hz=q_filter_hz, disturbance_limit=disturbance_limit).items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")
            setattr(self, key, float(value))
        self._a = float(np.exp(-2 * np.pi * self.q_filter_hz * self.dt))

    def _on_reset(self) -> None:
        super()._on_reset()
        self.disturbance = np.zeros(self.n_envs, dtype=np.float64)
        self._previous_qd = np.zeros(self.n_envs, dtype=np.float64)
        self._previous_command = np.zeros(self.n_envs, dtype=np.float64)
        self._previous_load = np.zeros(self.n_envs, dtype=np.float64)
        self._initialized = False

    def _nominal_load(self, q: FloatArray, qd: FloatArray) -> FloatArray:
        p = self.nominal_params
        return ((p["b"] + p["b_p"]) * qd + p["tau_c"] * np.tanh(qd / p["eps_f"])
                + p["k_p"] * (q - p["q_0"]) + self._gravity * np.sin(q)
                - p["k_s"] * np.maximum(-qd - p["w_th"], 0.0))

    def act(self, obs: ObservationDict) -> FloatArray:
        if self._initialized:
            acceleration = (obs["qd"] - self._previous_qd) / self.dt
            residual = self._previous_command - self._inertia * acceleration - self._previous_load
            self.disturbance = np.clip(self._a * self.disturbance + (1 - self._a) * residual,
                                       -self.disturbance_limit, self.disturbance_limit)
        command = super().act(obs) + self.disturbance
        self._previous_qd = obs["qd"].copy()
        self._previous_load = self._nominal_load(obs["q"], obs["qd"])
        self._previous_command = command.copy()
        self._initialized = True
        return command

    def get_config(self) -> dict:
        return {**super().get_config(), "q_filter_hz": self.q_filter_hz,
                "disturbance_limit": self.disturbance_limit}
