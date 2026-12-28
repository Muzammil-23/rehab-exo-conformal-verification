"""PID with nominal gravity/stiffness compensation and bounded integral state."""

import numpy as np

from controllers.base import Controller, FloatArray, ObservationDict


class PIDGC(Controller):
    """All gains are shared scalars; controller state is independent per patient.

    integral_limit bounds the integrated position error in rad*s. This clamps
    integral windup without clipping the output torque (the plant owns saturation).
    Gravity and spring compensation use measured q, and optional acceleration
    feedforward uses the nominal combined inertia and exact qdd_ref.
    """

    def __init__(self, kp: float = 40.0, ki: float = 5.0, kd: float = 4.0,
                 integral_limit: float = 0.5, inertia_feedforward: bool = True,
                 dt: float = 0.005) -> None:
        super().__init__("pid_gc", dt)
        for key, value in dict(kp=kp, ki=ki, kd=kd, integral_limit=integral_limit).items():
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
            setattr(self, key, float(value))
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        self.inertia_feedforward = bool(inertia_feedforward)

    def _on_reset(self) -> None:
        self.integral = np.zeros(self.n_envs, dtype=np.float64)
        p = self.nominal_params
        self._inertia = p["J_exo"] + p["J_act"] + p["I_f"]
        self._gravity = (p["m_f"] * p["l_c"] + p["m_exo"] * p["l_exo"]) * p["g"]

    def act(self, obs: ObservationDict) -> FloatArray:
        error = obs["q_ref"] - obs["q"]
        self.integral = np.clip(self.integral + self.dt * error,
                                -self.integral_limit, self.integral_limit)
        command = (self.kp * error + self.ki * self.integral
                   + self.kd * (obs["qd_ref"] - obs["qd"])
                   + self._gravity * np.sin(obs["q"])
                   + self.nominal_params["k_p"] * (obs["q"] - self.nominal_params["q_0"]))
        if self.inertia_feedforward:
            command = command + self._inertia * obs["qdd_ref"]
        return np.asarray(command, dtype=np.float64)

    def get_config(self) -> dict:
        return {**super().get_config(), "kp": self.kp, "ki": self.ki, "kd": self.kd,
                "integral_limit": self.integral_limit,
                "inertia_feedforward": self.inertia_feedforward}
