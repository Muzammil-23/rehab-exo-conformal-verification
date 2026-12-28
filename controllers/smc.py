"""Vectorized sliding-mode control with a smooth torque boundary layer.

The nominal inverse model cancels measured damping, passive spring torque, and
gravity. The tanh term drives the sliding surface toward zero without a sign
discontinuity at the quantized encoder's resolution.
"""

import numpy as np

from controllers.base import Controller, FloatArray, ObservationDict


class SMC(Controller):
    """Boundary-layer sliding-mode controller with shared scalar gains.

    The plant applies actuator saturation and delay. This controller returns
    the unconstrained torque computed from the allowed observation fields.
    """

    def __init__(self, lam: float = 10.0, k_sw: float = 2.0,
                 phi: float = 0.1, inertia_feedforward: bool = True,
                 dt: float = 0.005) -> None:
        super().__init__("smc", dt)
        for key, value in {"lam": lam, "k_sw": k_sw, "phi": phi, "dt": dt}.items():
            if not np.isscalar(value) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")
            setattr(self, key, float(value))
        self.inertia_feedforward = bool(inertia_feedforward)

    def _on_reset(self) -> None:
        p = self.nominal_params
        self._inertia = p["J_exo"] + p["J_act"] + p["I_f"]
        self._gravity = (p["m_f"] * p["l_c"] + p["m_exo"] * p["l_exo"]) * p["g"]

    def act(self, obs: ObservationDict) -> FloatArray:
        q = obs["q"]
        qd = obs["qd"]
        e = q - obs["q_ref"]
        ed = qd - obs["qd_ref"]
        s = ed + self.lam * e
        p = self.nominal_params
        reference_acceleration = -self.lam * ed
        if self.inertia_feedforward:
            reference_acceleration = reference_acceleration + obs["qdd_ref"]
        tau_eq = (self._inertia * reference_acceleration
                  + (p["b"] + p["b_p"]) * qd
                  + p["k_p"] * (q - p["q_0"])
                  + self._gravity * np.sin(q))
        return np.asarray(tau_eq - self.k_sw * np.tanh(s / self.phi), dtype=np.float64)

    def get_config(self) -> dict:
        return {**super().get_config(), "lam": self.lam, "k_sw": self.k_sw,
                "phi": self.phi, "inertia_feedforward": self.inertia_feedforward}
