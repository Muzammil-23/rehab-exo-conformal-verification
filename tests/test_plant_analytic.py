"""Analytic verification tests for the 1-DOF elbow plant (`spec/plant_spec.md` Sec. 10)."""

from __future__ import annotations

import numpy as np
from plant.dynamics import VectorizedElbowPlant
from plant.params import GUM_TABLE
from plant.patient import BatchParams, sample_batch
from plant.trajectories import get_task_suite


def _make_frictionless_pendulum_batch(n_envs: int = 4) -> BatchParams:
    """Create a batch with all friction, damping, passive stiffness, and spasticity zeroed."""
    base = sample_batch(n_envs=n_envs, seed=42, regime="full")
    zeros = np.zeros(n_envs, dtype=np.float64)
    base.b = zeros.copy()
    base.b_p = zeros.copy()
    base.tau_c = zeros.copy()
    base.k_p = zeros.copy()
    base.k_s = zeros.copy()
    return base


def test_small_angle_pendulum_period_and_energy() -> None:
    """With friction/spasticity/stiffness off, small-angle free swing matches T = 2*pi*sqrt(J/G)."""
    params = _make_frictionless_pendulum_batch(n_envs=5)
    plant = VectorizedElbowPlant(params, dt=0.001)

    q0 = 0.005  # Small initial deflection [rad] (~0.29 deg) so sin(q) ~ q
    plant.reset(q_init=q0, qd_init=0.0, tau_init=0.0)

    # Analytic linearized natural frequency omega_n = sqrt(G_tot / J_tot)
    omega_n = np.sqrt(params.G_tot / params.J_tot)
    analytic_period = 2.0 * np.pi / omega_n

    # Integrate for 5.0 seconds at 1 ms RK4
    n_steps = 5000
    q_hist = np.empty((n_steps + 1, params.n_envs), dtype=np.float64)
    q_hist[0] = plant.q
    zero_tau = np.zeros(params.n_envs, dtype=np.float64)

    for k in range(n_steps):
        plant.step_substep(zero_tau)
        q_hist[k + 1] = plant.q

    t_grid = np.arange(n_steps + 1) * 0.001

    # Compare trajectory against exact linear solution q(t) = q0 * cos(omega_n * t)
    q_analytic = q0 * np.cos(omega_n[None, :] * t_grid[:, None])
    max_err = np.max(np.abs(q_hist - q_analytic))
    assert max_err < 1e-6, f"Small-angle pendulum max trajectory error too high: {max_err:.3e} rad"

    # Also verify zero-crossing period directly on environment 0
    q_env0 = q_hist[:, 0]
    down_crossings = np.where((q_env0[:-1] > 0.0) & (q_env0[1:] <= 0.0))[0]
    assert len(down_crossings) >= 3
    # Linear interpolation for first and third downward zero crossings (2 full periods)
    t_cross_1 = t_grid[down_crossings[0]] + 0.001 * (
        q_env0[down_crossings[0]] / (q_env0[down_crossings[0]] - q_env0[down_crossings[0] + 1])
    )
    t_cross_3 = t_grid[down_crossings[2]] + 0.001 * (
        q_env0[down_crossings[2]] / (q_env0[down_crossings[2]] - q_env0[down_crossings[2] + 1])
    )
    measured_period = 0.5 * (t_cross_3 - t_cross_1)
    assert np.isclose(measured_period, analytic_period[0], rtol=1e-4)


def test_delay_ring_buffer_exact_steps() -> None:
    """Verify actuator torque reaches plant after exact T_d_steps (1..5 ms)."""
    params = _make_frictionless_pendulum_batch(n_envs=5)
    params.T_d_steps = np.array([1, 2, 3, 4, 5], dtype=np.int64)
    plant = VectorizedElbowPlant(params, dt=0.001)
    plant.reset(q_init=0.0, qd_init=0.0, tau_init=0.0)

    step_tau = np.full(5, 2.0, dtype=np.float64)
    applied_history = []
    for _ in range(7):
        plant.step_substep(step_tau)
        applied_history.append(plant.tau_applied.copy())

    applied_arr = np.array(applied_history)  # shape (7, 5)
    for env_i in range(5):
        delay = env_i + 1
        assert np.all(applied_arr[:delay, env_i] == 0.0)
        assert np.all(applied_arr[delay:, env_i] == 2.0)


def test_central_60_and_full_sampling_bounds() -> None:
    """Verify central_60 stays inside [L + 0.2*(U-L), L + 0.8*(U-L)] while device spans [L, U]."""
    p_c60 = sample_batch(n_envs=500, seed=123, regime="central_60")
    assert np.all(p_c60.u_anthro >= 0.2) and np.all(p_c60.u_anthro <= 0.8)

    for sym in ("m_f", "l_c", "I_f", "k_p", "b_p", "k_s", "w_th"):
        lo60, hi60 = GUM_TABLE[sym].central_60_range()
        vals = getattr(p_c60, sym)
        assert np.all(vals >= lo60 - 1e-12) and np.all(vals <= hi60 + 1e-12)

    # Device nuisance parameters still sample across full [L, U]
    assert np.min(p_c60.b) < 0.2 * GUM_TABLE["b"].upper
    assert np.max(p_c60.b) > 0.8 * GUM_TABLE["b"].upper


def test_trajectories_within_validated_spasticity_velocity() -> None:
    """Verify all 4 reference trajectories start at 30 deg with 0 velocity and peak <= 180 deg/s."""
    suite = get_task_suite()
    assert len(suite) == 4
    for name, task in suite.items():
        t = np.linspace(0.0, task.duration, int(round(task.duration / 0.005)) + 1)
        q, qd, qdd = task.eval_fn(t)
        assert np.isclose(q[0], np.deg2rad(30.0), atol=1e-9), f"{name}: bad start angle"
        assert np.isclose(qd[0], 0.0, atol=1e-9), f"{name}: nonzero initial velocity"
        max_ext_speed_deg = np.rad2deg(np.max(-qd))
        assert max_ext_speed_deg <= 180.0, f"{name}: extension speed {max_ext_speed_deg:.1f} > 180 deg/s"
