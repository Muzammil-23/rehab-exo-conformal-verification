"""End-to-end controller information, timing, rollout, and tune-bank checks."""

import numpy as np
import pytest

from controllers.base import Controller, REQUIRED_OBS_KEYS
from controllers.pid_gc import PIDGC
from controllers.dob_pid import DOBPID
from controllers.smc import SMC
from eval.harness import evaluate_controller, run_rollout
from eval.spec_margin import compute_spec_margin
from plant.dynamics import VectorizedElbowPlant, quantize_angle
from plant.params import CONTROL_DT, GUM_TABLE, PATIENT_PARAMS, get_nominal_dict
from plant.patient import BatchParams, sample_batch
from plant.trajectories import TaskSpec, get_task_suite
from tuning.make_tune_bank import TUNE_BANK_SEED, make_tune_bank


class DummyPD(Controller):
    def __init__(self):
        super().__init__("dummy_pd")
        self.resets = 0

    def _on_reset(self):
        self.resets += 1
        self.observations = []

    def act(self, obs):
        assert tuple(obs) == REQUIRED_OBS_KEYS
        self.validate_obs(obs)
        assert all(x.dtype == np.float64 for x in obs.values())
        self.observations.append({k: v.copy() for k, v in obs.items()})
        return 30 * (obs["q_ref"] - obs["q"]) + 4 * (obs["qd_ref"] - obs["qd"])


def short_task():
    base = get_task_suite()["sine_04hz"]
    return TaskSpec("short", .025, base.q_init, base.qd_init, base.eval_fn)


def test_quantization_velocity_timing_and_scoring():
    p = sample_batch(4, seed=23, regime="central_60")
    controller = DummyPD()
    result = run_rollout(controller, p, short_task(), record=True)
    trace = result.trace
    assert controller.nominal_params == get_nominal_dict()
    assert len(controller.observations) == 5
    assert trace["q"].shape == (26, 4)
    np.testing.assert_allclose(trace["t"][[0, -1]], [0, .025])
    previous = None
    for k, obs in enumerate(controller.observations):
        measured = quantize_angle(trace["q"][5 * k], p.sigma_q)
        np.testing.assert_array_equal(obs["q"], measured)
        expected_qd = np.zeros(4) if previous is None else (measured - previous) / CONTROL_DT
        np.testing.assert_array_equal(obs["qd"], expected_qd)
        np.testing.assert_array_equal(obs["t"], np.full(4, k * CONTROL_DT))
        for key in ("q_ref", "qd_ref", "qdd_ref"):
            np.testing.assert_array_equal(obs[key], np.full(4, trace[key][5 * k]))
        previous = measured
    expected = compute_spec_margin(trace["q"], trace["q_ref"], trace["qd_ref"],
                                   trace["qdd_ref"], trace["tau_int"], p)
    for key in ("m_rom", "m_track", "m_int", "margin"):
        np.testing.assert_allclose(getattr(result.margins, key), getattr(expected, key), atol=1e-14)


def test_full_suite_resets_and_streaming_reproducibility():
    p = sample_batch(2, seed=4, regime="central_60")
    controller = DummyPD()
    results = evaluate_controller(controller, p)
    assert set(results) == set(get_task_suite())
    assert controller.resets == 4
    for name, result in results.items():
        assert result.task_name == name
        assert result.trace is None
        assert result.margins.margin.shape == (2,)
        assert np.all(np.isfinite(result.margins.margin))
    first = run_rollout(controller, p, short_task()).margins
    second = run_rollout(controller, p, short_task()).margins
    np.testing.assert_array_equal(first.margin, second.margin)


def test_raw_commands_and_exact_plant_delay(monkeypatch):
    class LargeCommand(DummyPD):
        def act(self, obs):
            super().act(obs)
            return np.full(self.n_envs, 1000.)

    p = sample_batch(5, seed=5, regime="central_60")
    p.T_d_steps = np.arange(1, 6)
    original = VectorizedElbowPlant.step_substep
    raw = []

    def capture(plant, command):
        raw.append(command.copy())
        return original(plant, command)

    monkeypatch.setattr(VectorizedElbowPlant, "step_substep", capture)
    result = run_rollout(LargeCommand(), p, short_task(), record=True)
    assert len(raw) == 25
    assert np.all(np.array(raw) == 1000)
    plant = VectorizedElbowPlant(p)
    plant.reset(short_task().q_init)
    for i in range(25):
        original(plant, np.full(5, 1000.))
        np.testing.assert_array_equal(result.trace["q"][i + 1], plant.q)
        np.testing.assert_array_equal(plant.tau_applied, np.where(i >= p.T_d_steps, p.tau_max, 0))


@pytest.mark.parametrize("bad", [np.zeros((2, 1)), np.array([np.nan, 0]), np.array(0.)])
def test_bad_controller_commands_rejected(bad):
    class BadController(DummyPD):
        def act(self, obs):
            return bad
    with pytest.raises(ValueError, match="command"):
        run_rollout(BadController(), sample_batch(2, 1, "central_60"), short_task())


def test_wrong_interface_or_control_rate_rejected():
    p = sample_batch(2, 1, "central_60")
    with pytest.raises(TypeError):
        run_rollout(object(), p, short_task())
    controller = DummyPD()
    controller.dt = .01
    with pytest.raises(ValueError, match="CONTROL_DT"):
        run_rollout(controller, p, short_task())


def test_bank_roundtrip_determinism_and_bounds(tmp_path):
    path = tmp_path / "logs" / "tune_bank.npz"
    first = make_tune_bank(path)
    with np.load(path, allow_pickle=False) as data:
        assert data["seed"] == TUNE_BANK_SEED
        assert data["regime"] == "central_60"
        assert data["n_envs"] == 200
        restored = BatchParams.from_dict(data)
    second = make_tune_bank(path)
    expected = sample_batch(200, TUNE_BANK_SEED, "central_60")
    for name, values in expected.to_dict().items():
        np.testing.assert_array_equal(values, first.to_dict()[name])
        np.testing.assert_array_equal(values, second.to_dict()[name])
        np.testing.assert_array_equal(values, restored.to_dict()[name])
    assert np.all((first.u_anthro >= .2) & (first.u_anthro <= .8))
    for name in PATIENT_PARAMS:
        low, high = GUM_TABLE[name].central_60_range()
        assert np.all((getattr(first, name) >= low) & (getattr(first, name) <= high))
    for name in ("J_exo", "J_act", "b", "tau_c", "m_exo", "l_exo"):
        spec = GUM_TABLE[name]
        values = getattr(first, name)
        assert np.min(values) < spec.lower + .2 * (spec.upper - spec.lower)
        assert np.max(values) > spec.lower + .8 * (spec.upper - spec.lower)
    assert set(first.T_d_steps) == {1, 2, 3, 4, 5}


def controller_observation(n=3):
    return {"q": np.linspace(.6, 1.5, n), "qd": np.linspace(-.5, .5, n),
            "q_ref": np.linspace(.7, 1.4, n), "qd_ref": np.zeros(n),
            "qdd_ref": np.linspace(-1., 1., n), "t": np.zeros(n)}


@pytest.mark.parametrize("cls", [PIDGC, DOBPID, SMC])
def test_classical_interface_reset_and_batch_independence(cls):
    c = cls()
    nominal = get_nominal_dict()
    c.reset(3, nominal)
    observations = []
    for k in range(8):
        obs = controller_observation()
        obs["qd"] += .03 * k
        obs["q"] += .01 * k
        obs["t"][:] = k * CONTROL_DT
        observations.append(obs)
    before = [{key: value.copy() for key, value in obs.items()} for obs in observations]
    commands = np.stack([c.act(obs) for obs in observations])
    assert commands.shape == (8, 3) and commands.dtype == np.float64
    assert np.all(np.isfinite(commands))
    for obs, saved in zip(observations, before):
        for key in REQUIRED_OBS_KEYS:
            np.testing.assert_array_equal(obs[key], saved[key])
    for i in range(3):
        c.reset(1, nominal)
        one = np.stack([c.act({k: v[i:i+1] for k, v in obs.items()}) for obs in observations])
        np.testing.assert_allclose(one[:, 0], commands[:, i], rtol=0, atol=1e-12)
    c.reset(3, nominal)
    repeated = np.stack([c.act(obs) for obs in observations])
    np.testing.assert_array_equal(repeated, commands)
    config = c.get_config()
    clone = cls(**{key: value for key, value in config.items() if key != "name"})
    clone.reset(3, nominal)
    np.testing.assert_array_equal(clone.act(observations[0]), commands[0])


def test_pid_feedforward_formula_and_optional_inertia():
    nominal = get_nominal_dict()
    obs = controller_observation()
    gravity = (nominal["m_f"] * nominal["l_c"] + nominal["m_exo"] * nominal["l_exo"]) * nominal["g"]
    inertia = nominal["J_exo"] + nominal["J_act"] + nominal["I_f"]
    for enabled in (False, True):
        c = PIDGC(kp=12, ki=2, kd=3, inertia_feedforward=enabled)
        c.reset(3, nominal)
        error = obs["q_ref"] - obs["q"]
        expected = (12 * error + 2 * CONTROL_DT * error + 3 * (obs["qd_ref"] - obs["qd"])
                    + gravity * np.sin(obs["q"]) + nominal["k_p"] * (obs["q"] - nominal["q_0"]))
        if enabled:
            expected += inertia * obs["qdd_ref"]
        np.testing.assert_allclose(c.act(obs), expected)


@pytest.mark.parametrize("cls", [PIDGC, DOBPID])
def test_integral_clamping_and_raw_output(cls):
    c = cls(kp=100, ki=10, kd=0, integral_limit=.01)
    nominal = get_nominal_dict()
    c.reset(3, nominal)
    obs = controller_observation()
    obs["q_ref"] = obs["q"] + np.array([10., -10., 0.])
    for _ in range(20):
        command = c.act(obs)
    np.testing.assert_allclose(c.integral, [.01, -.01, 0])
    assert command[0] > nominal["tau_max"] and command[1] < -nominal["tau_max"]
    obs["q_ref"] = obs["q"] + np.array([-10., 10., 0.])
    c.act(obs)
    np.testing.assert_allclose(c.integral, [-.01, .01, 0])
    if cls is DOBPID:
        assert np.all(np.abs(c.disturbance) <= c.disturbance_limit)


def test_dob_residual_sign_q_filter_and_startup():
    p = get_nominal_dict()
    c = DOBPID(kp=0, ki=0, kd=0, q_filter_hz=4., disturbance_limit=100.)
    base = PIDGC(kp=0, ki=0, kd=0)
    c.reset(3, p)
    base.reset(3, p)
    obs = controller_observation()
    first = c.act(obs)
    np.testing.assert_array_equal(first, base.act(obs))
    np.testing.assert_array_equal(c.disturbance, 0)
    inertia = p["J_exo"] + p["J_act"] + p["I_f"]
    gravity = (p["m_f"] * p["l_c"] + p["m_exo"] * p["l_exo"]) * p["g"]
    h = ((p["b"] + p["b_p"]) * obs["qd"] + p["tau_c"] * np.tanh(obs["qd"] / p["eps_f"])
         + p["k_p"] * (obs["q"] - p["q_0"]) + gravity * np.sin(obs["q"])
         - p["k_s"] * np.maximum(-obs["qd"] - p["w_th"], 0))
    load = np.array([1., -2., .5])
    # Measured acceleration consistent with a known extra resistive load.
    next_obs = {key: value.copy() for key, value in obs.items()}
    next_obs["qd"] += CONTROL_DT * (first - h - load) / inertia
    a = np.exp(-2 * np.pi * 4 * CONTROL_DT)
    second = c.act(next_obs)
    np.testing.assert_allclose(c.disturbance, (1 - a) * load, atol=1e-12)
    np.testing.assert_allclose(second, base.act(next_obs) + (1 - a) * load)


@pytest.mark.parametrize("cls", [PIDGC, DOBPID, SMC])
def test_classical_rollout_reset_determinism(cls):
    c = cls()
    p = sample_batch(3, seed=70, regime="central_60")
    first = run_rollout(c, p, short_task(), record=True)
    second = run_rollout(c, p, short_task(), record=True)
    np.testing.assert_array_equal(first.trace["q"], second.trace["q"])
    np.testing.assert_array_equal(first.margins.margin, second.margins.margin)


@pytest.mark.parametrize("cls,kwargs", [(PIDGC, {"ki": -1}), (PIDGC, {"kp": np.nan}),
    (PIDGC, {"integral_limit": -1}), (DOBPID, {"q_filter_hz": 0}),
    (DOBPID, {"disturbance_limit": np.inf}), (DOBPID, {"dt": 0}),
    (SMC, {"lam": 0}), (SMC, {"k_sw": -1}), (SMC, {"phi": np.nan}),
    (SMC, {"dt": np.inf})])
def test_classical_invalid_gains(cls, kwargs):
    with pytest.raises(ValueError):
        cls(**kwargs)


def test_smc_nominal_equivalent_torque_and_boundary_layer():
    p = get_nominal_dict()
    obs = controller_observation()
    inertia = p["J_exo"] + p["J_act"] + p["I_f"]
    gravity = (p["m_f"] * p["l_c"] + p["m_exo"] * p["l_exo"]) * p["g"]
    e = obs["q"] - obs["q_ref"]
    ed = obs["qd"] - obs["qd_ref"]
    s = ed + 8 * e
    for feedforward in (False, True):
        c = SMC(lam=8, k_sw=3, phi=.2, inertia_feedforward=feedforward)
        c.reset(3, p)
        expected = (inertia * (-8 * ed + (obs["qdd_ref"] if feedforward else 0))
                    + (p["b"] + p["b_p"]) * obs["qd"]
                    + p["k_p"] * (obs["q"] - p["q_0"])
                    + gravity * np.sin(obs["q"]) - 3 * np.tanh(s / .2))
        np.testing.assert_allclose(c.act(obs), expected)

    # At a fixed measured state, vary q_ref around s=0 and isolate switching.
    c = SMC(lam=8, k_sw=3, phi=.2)
    c.reset(3, p)
    base = {key: np.zeros(3) for key in REQUIRED_OBS_KEYS}
    base["q"][:] = p["q_0"]
    base["q_ref"] = base["q"] - np.array([-1e-6, 0., 1e-6]) / c.lam
    command = c.act(base)
    assert command[0] > command[1] > command[2]
    assert abs(command[0] - command[2]) < 1e-3
    assert command[0] - command[1] == pytest.approx(command[1] - command[2], abs=1e-12)


class RecordingSAC:
    """Inference-only double: tests never construct or train an SB3 learner."""

    def __init__(self):
        from gymnasium import spaces
        from rl.observations import POLICY_FEATURES

        self.observation_space = spaces.Box(-np.inf, np.inf,
                                            shape=(len(POLICY_FEATURES),), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.inputs = []
        self.deterministic_flags = []

    def predict(self, observation, deterministic=False):
        self.inputs.append(observation.copy())
        self.deterministic_flags.append(deterministic)
        return observation[:, :1].copy(), None


def test_rl_feature_contract_and_no_extra_keys():
    from rl.observations import encode_observation

    obs = controller_observation()
    saved = {key: value.copy() for key, value in obs.items()}
    expected = np.column_stack((obs["q"] - obs["q_ref"], obs["qd"] - obs["qd_ref"],
                                obs["q_ref"], obs["qd_ref"], obs["qdd_ref"],
                                np.sin(obs["q_ref"]), obs["t"])).astype(np.float32)
    features = encode_observation(obs)
    assert features.shape == (3, 7) and features.dtype == np.float32
    np.testing.assert_array_equal(features, expected)
    for key in REQUIRED_OBS_KEYS:
        np.testing.assert_array_equal(obs[key], saved[key])
    for hidden in (*PATIENT_PARAMS, "J_exo", "J_act", "b", "tau_c", "m_exo",
                   "l_exo", "T_d_steps", "tau_int", "true_q", "true_qd"):
        with pytest.raises(ValueError, match="exactly"):
            encode_observation({**obs, hidden: np.zeros(3)})
    with pytest.raises(ValueError):
        encode_observation({key: value for key, value in obs.items() if key != "t"})
    with pytest.raises(ValueError):
        encode_observation({**obs, "qd": np.array([np.nan, 0., 0.])})


def test_gym_reset_step_shapes_quantization_and_five_substeps(monkeypatch):
    from rl.gym_env import ElbowExoEnv
    from rl.observations import encode_observation

    env = ElbowExoEnv()
    initial, info = env.reset(seed=83)
    initial_obs = env.controller_observation()
    assert initial.shape == (7,) and initial.dtype == np.float32
    assert env.observation_space.contains(initial) and info == {}
    assert env.action_space.shape == (1,)
    assert env.action_space.contains(np.zeros(1, dtype=np.float32))
    assert tuple(initial_obs) == REQUIRED_OBS_KEYS
    np.testing.assert_array_equal(initial_obs["qd"], [0.])
    calls = []
    original = VectorizedElbowPlant.step_substep

    def capture(plant, command):
        calls.append(command.copy())
        original(plant, command)

    monkeypatch.setattr(VectorizedElbowPlant, "step_substep", capture)
    observation, reward, terminated, truncated, info = env.step(np.array([0.25], dtype=np.float32))
    assert len(calls) == 5
    np.testing.assert_array_equal(np.array(calls), np.full((5, 1), .25 * get_nominal_dict()["tau_max"]))
    measured = env.controller_observation()
    assert all(value.shape == (1,) and value.dtype == np.float64 for value in measured.values())
    sigma_q = 2.557e-4
    np.testing.assert_array_equal(measured["q"], np.round(env._plant.q / sigma_q) * sigma_q)
    np.testing.assert_array_equal(measured["qd"], (measured["q"] - initial_obs["q"]) / CONTROL_DT)
    np.testing.assert_allclose(env._plant.t, [CONTROL_DT], atol=1e-15, rtol=0)
    np.testing.assert_array_equal(measured["t"], [CONTROL_DT])
    np.testing.assert_array_equal(observation, encode_observation(measured)[0])
    assert env.observation_space.contains(observation)
    assert isinstance(reward, float) and np.isfinite(reward)
    assert terminated is False and truncated is False
    assert set(info) == {"reward_costs"}
    assert set(info["reward_costs"]) == {"tracking", "velocity", "action", "smoothness", "rom"}
    # Consumers cannot mutate the environment's cached controller observation.
    measured["q"][:] = 100
    np.testing.assert_array_equal(env.controller_observation()["q"], env._plant.q_meas)
    env.close()


def test_gym_seed_reproducibility_and_fresh_patient_sampling(monkeypatch):
    import rl.gym_env as gym_module

    regimes = []
    original = gym_module.sample_batch

    def capture(n_envs, seed, regime):
        regimes.append(regime)
        return original(n_envs, seed, regime)

    monkeypatch.setattr(gym_module, "sample_batch", capture)
    env = gym_module.ElbowExoEnv()
    initial, _ = env.reset(seed=101)
    first_params = env._plant.params.to_dict()
    first_task = env._task.name
    transition = env.step(np.array([.2]))
    repeated, _ = env.reset(seed=101)
    assert env._task.name == first_task
    np.testing.assert_array_equal(initial, repeated)
    for key, value in first_params.items():
        np.testing.assert_array_equal(value, env._plant.params.to_dict()[key])
    again = env.step(np.array([.2]))
    np.testing.assert_array_equal(transition[0], again[0])
    assert transition[1:] == again[1:]
    env.reset()
    assert not np.array_equal(first_params["u_anthro"], env._plant.params.u_anthro)
    assert regimes == ["central_60"] * 3


def test_gym_patient_bounds_full_device_support_and_task_coverage():
    from rl.gym_env import ElbowExoEnv

    env = ElbowExoEnv()
    draws = []
    tasks = set()
    for index in range(200):
        env.reset(seed=123 if index == 0 else None)
        draws.append(env._plant.params.to_dict())
        tasks.add(env._task.name)
    assert tasks == set(get_task_suite())
    values = {key: np.concatenate([draw[key] for draw in draws]) for key in draws[0]}
    assert np.all((values["u_anthro"] >= .2) & (values["u_anthro"] <= .8))
    for key in PATIENT_PARAMS:
        low, high = GUM_TABLE[key].central_60_range()
        assert np.all((values[key] >= low) & (values[key] <= high))
    for key in ("m_f", "l_c", "I_f"):
        spec = GUM_TABLE[key]
        expected = spec.lower + values["u_anthro"] * (spec.upper - spec.lower)
        np.testing.assert_array_equal(values[key], expected)
    for key in ("J_exo", "J_act", "b", "tau_c", "m_exo", "l_exo"):
        spec = GUM_TABLE[key]
        low, high = spec.central_60_range()
        assert np.all((values[key] >= spec.lower) & (values[key] <= spec.upper))
        assert values[key].min() < low and values[key].max() > high
    assert set(values["T_d_steps"]) == {1, 2, 3, 4, 5}
    np.testing.assert_array_equal(values["sigma_q"], np.full(200, 2.557e-4))


def test_gym_step_cannot_access_privileged_plant_state():
    from rl.gym_env import ElbowExoEnv
    from rl.observations import encode_observation

    env = ElbowExoEnv()
    env.reset(seed=24)
    before = env.controller_observation()
    measured_q = before["q"] + 3 * 2.557e-4
    measured_qd = (measured_q - before["q"]) / CONTROL_DT

    class MeasurementsOnly:
        def step_control_tick(self, command, substeps, control_dt):
            assert substeps == 5 and control_dt == CONTROL_DT
            return measured_q.copy(), measured_qd.copy()

        def __getattr__(self, key):
            raise AssertionError(f"Environment attempted to read hidden plant field: {key}")

    # Any attempt to read q, true qd, tau_int, or sampled params now fails.
    env._plant = MeasurementsOnly()
    observation, reward, _, _, info = env.step(np.array([0.]))
    public_obs = env.controller_observation()
    assert tuple(public_obs) == REQUIRED_OBS_KEYS
    np.testing.assert_array_equal(public_obs["q"], measured_q)
    np.testing.assert_array_equal(public_obs["qd"], measured_qd)
    np.testing.assert_array_equal(observation, encode_observation(public_obs)[0])
    assert np.isfinite(reward) and set(info) == {"reward_costs"}


def test_gym_task_horizon_truncation_and_reset_guard(monkeypatch):
    import rl.gym_env as gym_module

    monkeypatch.setattr(gym_module, "get_task_suite", lambda: {"short": short_task()})
    env = gym_module.ElbowExoEnv()
    with pytest.raises(RuntimeError, match="reset"):
        env.step(np.zeros(1))
    env.reset(seed=9)
    for tick in range(5):
        observation, reward, terminated, truncated, _ = env.step(np.zeros(1))
        assert terminated is False
        assert truncated is (tick == 4)
        assert np.isfinite(reward) and np.all(np.isfinite(observation))
    assert env.controller_observation()["t"][0] == .025
    with pytest.raises(RuntimeError, match="reset"):
        env.step(np.zeros(1))
    env.reset()
    assert env.step(np.zeros(1))[3] is False


def test_gym_residual_hook_gets_only_nominal_data_and_keeps_raw_torque(monkeypatch):
    from rl.gym_env import ElbowExoEnv

    class LargeBase(DummyPD):
        def act(self, obs):
            super().act(obs)
            return np.full(self.n_envs, 1000.)

    base = LargeBase()
    env = ElbowExoEnv(mode="residual", base_controller=base, residual_scale=.5)
    env.reset(seed=5)
    obs = env.controller_observation()
    calls = []
    original = VectorizedElbowPlant.step_substep

    def capture(plant, command):
        calls.append(command.copy())
        original(plant, command)

    monkeypatch.setattr(VectorizedElbowPlant, "step_substep", capture)
    env.step(np.array([1.]))
    expected = 1000. + .5  # residual_scale is an authority bound in N*m.
    np.testing.assert_array_equal(np.array(calls), np.full((5, 1), expected))
    assert base.nominal_params == get_nominal_dict()
    for key in REQUIRED_OBS_KEYS:
        np.testing.assert_array_equal(base.observations[0][key], obs[key])
    env.reset(seed=5)
    assert base.resets == 2


def test_gym_configurable_reward_and_soft_rom_barrier():
    from rl.gym_env import ElbowExoEnv
    from eval.spec_margin import SPEC_LIMITS

    weights = {"tracking": 2., "velocity": 3., "action": 4., "smoothness": 5., "rom": 6.}
    env = ElbowExoEnv(reward_weights=weights)
    env.reset(seed=0)
    _, reward, _, _, info = env.step(np.ones(1))
    costs = info["reward_costs"]
    assert costs["action"] == 1. and costs["smoothness"] == 1.
    assert reward == pytest.approx(-sum(weights[key] * value for key, value in costs.items()))
    assert env.step(np.ones(1))[4]["reward_costs"]["smoothness"] == 0.
    limits = SPEC_LIMITS["nominal"]
    for q, expected in ((.5 * (limits.q_min + limits.q_max), 0.),
                         (limits.q_min, 1.), (limits.q_max, 1.),
                         (limits.q_min - env.barrier_width, 4.)):
        env._obs["q"][:] = q
        assert env._reward(0.)[1]["rom"] == pytest.approx(expected)


@pytest.mark.parametrize("kwargs", [
    {"regime": "full"}, {"mode": "invalid"}, {"mode": "residual", "base_controller": object()},
    {"reward_weights": {"tracking": -1}}, {"barrier_width": 0},
    {"residual_scale": np.nan},
])
def test_gym_rejects_invalid_training_configuration(kwargs):
    from rl.gym_env import ElbowExoEnv

    with pytest.raises((ValueError, TypeError)):
        ElbowExoEnv(**kwargs)


def test_sac_dr_controller_contract_shared_features_and_raw_mapping():
    from controllers.sac_dr import SACDRController
    from rl.observations import encode_observation

    model = RecordingSAC()
    controller = SACDRController(model=model)
    assert isinstance(controller, Controller)
    obs = controller_observation()
    obs["q"] = obs["q_ref"] + np.array([-1., 0., 1.])
    with pytest.raises(RuntimeError, match="reset"):
        controller.act(obs)
    nominal = get_nominal_dict()
    controller.reset(3, nominal)
    command = controller.act(obs)
    assert command.shape == (3,) and command.dtype == np.float64
    np.testing.assert_array_equal(command, nominal["tau_max"] * np.array([-1., 0., 1.]))
    np.testing.assert_array_equal(model.inputs[-1], encode_observation(obs))
    assert model.deterministic_flags == [True]
    # Batched inference and individual inference must have identical encoding.
    for index in range(3):
        controller.reset(1, nominal)
        one = controller.act({key: value[index:index + 1] for key, value in obs.items()})
        np.testing.assert_array_equal(one, command[index:index + 1])
    controller.reset(3, nominal)
    np.testing.assert_array_equal(controller.act(obs), command)
    assert controller.nominal_params == nominal
    obs["q"] = obs["q_ref"] + 2.
    # No torque clipping is added by the Controller adapter.
    assert np.all(controller.act(obs) > nominal["tau_max"])
    with pytest.raises(ValueError, match="exactly"):
        controller.act({**obs, "tau_int": np.zeros(3)})
    with pytest.raises(ValueError):
        controller.reset(0, nominal)


def test_sac_dr_checkpoint_loading_is_deterministic(monkeypatch, tmp_path):
    from stable_baselines3 import SAC
    from controllers.sac_dr import SACDRController

    model = RecordingSAC()
    checkpoint = tmp_path / "model.zip"
    calls = []

    def load(path, device):
        calls.append((path, device))
        return model

    monkeypatch.setattr(SAC, "load", load)
    controller = SACDRController(checkpoint=checkpoint, device="cpu")
    assert calls == [(str(checkpoint), "cpu")]
    controller.reset(3, get_nominal_dict())
    first = controller.act(controller_observation())
    second = controller.act(controller_observation())
    np.testing.assert_array_equal(first, second)
    assert model.deterministic_flags == [True, True]
    assert controller.get_config()["checkpoint"] == str(checkpoint)


def test_sac_dr_rejects_incompatible_checkpoints_and_invalid_predictions():
    from gymnasium import spaces
    from controllers.sac_dr import SACDRController

    model = RecordingSAC()
    model.observation_space = spaces.Box(-np.inf, np.inf, shape=(8,), dtype=np.float32)
    with pytest.raises(ValueError, match="observation"):
        SACDRController(model=model)
    model = RecordingSAC()
    model.action_space = spaces.Box(-11.18, 11.18, shape=(1,), dtype=np.float32)
    with pytest.raises(ValueError, match="normalized"):
        SACDRController(model=model)
    for prediction in (np.zeros((3, 2)), np.full((3, 1), np.nan)):
        model = RecordingSAC()
        model.predict = lambda observation, deterministic, result=prediction: (result, None)
        controller = SACDRController(model=model)
        controller.reset(3, get_nominal_dict())
        with pytest.raises(ValueError, match="actions"):
            controller.act(controller_observation())


class FixedResidualSAC(RecordingSAC):
    """Deterministic inference double; no learner or training is constructed."""

    def __init__(self, action=0.0):
        super().__init__()
        self.action = action

    def predict(self, observation, deterministic=False):
        super().predict(observation, deterministic=deterministic)
        action = np.broadcast_to(np.asarray(self.action, dtype=np.float64),
                                 (len(observation),)).copy()
        return action[:, None], None


@pytest.mark.parametrize("n_envs", [1, 3, 257])
def test_residual_sac_contract_zero_action_exact_pid_equivalence(n_envs):
    from controllers.residual_sac import ResidualSACController, load_pid_params
    from rl.observations import encode_observation

    model = FixedResidualSAC()
    controller = ResidualSACController(model=model, residual_scale=2.5)
    assert isinstance(controller, Controller)
    assert ResidualSACController.__bases__ == (Controller,)
    assert controller.name == "residual_sac" and controller.dt == CONTROL_DT
    with pytest.raises(RuntimeError, match="reset"):
        controller.act(controller_observation(n_envs))
    base = PIDGC(**load_pid_params())
    first_run = []
    for repeat in range(2):
        controller.reset(n_envs, get_nominal_dict())
        base.reset(n_envs, get_nominal_dict())
        for tick in range(12):
            obs = controller_observation(n_envs)
            obs["q"] += tick * .01
            obs["t"][:] = tick * CONTROL_DT
            saved = {key: value.copy() for key, value in obs.items()}
            command = controller.act(obs)
            assert command.shape == (n_envs,) and command.dtype == np.float64
            np.testing.assert_array_equal(command, base.act(obs))
            np.testing.assert_array_equal(model.inputs[-1], encode_observation(obs))
            for key in REQUIRED_OBS_KEYS:
                np.testing.assert_array_equal(obs[key], saved[key])
            if repeat == 0:
                first_run.append(command)
            else:
                np.testing.assert_array_equal(command, first_run[tick])
    assert all(model.deterministic_flags)
    assert controller.nominal_params == get_nominal_dict()


@pytest.mark.parametrize("scale", [.125, 1., 5.])
def test_residual_sac_bounded_deviation_and_unsaturated_sum(scale):
    from controllers.residual_sac import ResidualSACController, load_pid_params

    actions = np.array([-1., .25, 1.])
    controller = ResidualSACController(model=FixedResidualSAC(actions), residual_scale=scale)
    base = PIDGC(**load_pid_params())
    controller.reset(3, get_nominal_dict())
    base.reset(3, get_nominal_dict())
    for tick in range(5):
        obs = controller_observation()
        obs["q_ref"][:] = 10.  # Deliberately require torque above actuator saturation.
        obs["t"][:] = tick * CONTROL_DT
        expected_base = base.act(obs)
        command = controller.act(obs)
        np.testing.assert_array_equal(command, expected_base + scale * actions)
        assert np.all(np.abs(command - expected_base) <= scale)
        assert np.all(command > get_nominal_dict()["tau_max"])


@pytest.mark.parametrize("wrapper", [None, "best_params", "gains"])
def test_residual_sac_pid_schema_and_frozen_gain_snapshot(tmp_path, wrapper):
    import json
    from controllers.residual_sac import ResidualSACController

    gains = {"kp": 27., "ki": 2., "kd": 3., "integral_limit": .2,
             "inertia_feedforward": False}
    path = tmp_path / "pid.json"
    path.write_text(json.dumps(gains if wrapper is None else {wrapper: gains}), encoding="utf-8")
    controller = ResidualSACController(model=FixedResidualSAC(), pid_path=path)
    # A later file change must not change the base within an experiment.
    path.write_text(json.dumps({**gains, "kp": 999.}), encoding="utf-8")
    with pytest.raises(TypeError):
        controller.pid_params["kp"] = 999.
    exported = controller.get_config()
    exported["pid_params"]["kp"] = 999.
    base = PIDGC(**gains)
    for _ in range(2):
        controller.reset(3, get_nominal_dict())
        base.reset(3, get_nominal_dict())
        np.testing.assert_array_equal(controller.act(controller_observation()),
                                      base.act(controller_observation()))
        assert controller.get_config()["pid_params"]["kp"] == 27.


def test_residual_sac_checkpoint_restores_authority_and_pid(monkeypatch, tmp_path):
    from stable_baselines3 import SAC
    from controllers.residual_sac import ResidualSACController, load_pid_params

    model = FixedResidualSAC(1.)
    gains = load_pid_params()
    model.residual_sac_config = {"residual_scale": 2.25, "pid_params": gains}
    calls = []

    def load(path, device):
        calls.append((path, device))
        return model

    monkeypatch.setattr(SAC, "load", load)
    path = tmp_path / "model.zip"
    controller = ResidualSACController(checkpoint=path)
    assert calls == [(str(path), "cpu")]
    assert controller.residual_scale == 2.25
    assert dict(controller.pid_params) == gains
    controller.reset(3, get_nominal_dict())
    base = PIDGC(**gains)
    base.reset(3, get_nominal_dict())
    np.testing.assert_array_equal(controller.act(controller_observation()),
                                  base.act(controller_observation()) + 2.25)


def test_residual_sac_rejects_invalid_actions_and_hidden_observations():
    from controllers.residual_sac import ResidualSACController

    for scale in (0., -1., np.nan, np.inf):
        with pytest.raises(ValueError, match="residual_scale"):
            ResidualSACController(model=FixedResidualSAC(), residual_scale=scale)
    controller = ResidualSACController(model=FixedResidualSAC())
    with pytest.raises(ValueError):
        controller.reset(0, get_nominal_dict())
    controller.reset(3, get_nominal_dict())
    with pytest.raises(ValueError, match="exactly"):
        controller.act({**controller_observation(), "tau_int": np.zeros(3)})
    for prediction in (np.ones((3, 2)), np.full((3, 1), np.nan),
                       np.full((3, 1), 1.01), np.full((3, 1), -1.01)):
        controller.model.predict = lambda obs, deterministic, result=prediction: (result, None)
        with pytest.raises(ValueError, match="actions"):
            controller.act(controller_observation())
    # Rejected policy output must not advance the frozen base integrator.
    np.testing.assert_array_equal(controller.base_controller.integral, np.zeros(3))


def test_gym_default_residual_base_matches_inference_and_regularizes_actions(monkeypatch):
    from controllers.residual_sac import ResidualSACController, load_pid_params
    from rl.gym_env import ElbowExoEnv

    env = ElbowExoEnv(mode="residual", residual_scale=2.)
    policy = FixedResidualSAC()
    controller = ResidualSACController(model=policy, residual_scale=2.)
    commands = []
    original = VectorizedElbowPlant.step_control_tick

    def capture(plant, command, **kwargs):
        commands.append(command.copy())
        return original(plant, command, **kwargs)

    monkeypatch.setattr(VectorizedElbowPlant, "step_control_tick", capture)
    first_commands = []
    previous_base = None
    for repeat in range(2):
        env.reset(seed=91)
        assert isinstance(env.base_controller, PIDGC)
        assert env.base_controller is not previous_base
        previous_base = env.base_controller
        assert env.base_controller.nominal_params == get_nominal_dict()
        assert env.base_controller.kp == load_pid_params()["kp"]
        controller.reset(1, get_nominal_dict())
        previous_action = 0.
        for action in (0., .5, .5, -1.):
            policy.action = action
            expected = controller.act(env.controller_observation())
            _, reward, _, _, info = env.step(np.array([action]))
            np.testing.assert_array_equal(commands[-1], expected)
            costs = info["reward_costs"]
            assert costs["residual_effort"] == action ** 2
            assert costs["residual_smoothness"] == (action - previous_action) ** 2
            assert reward == pytest.approx(-sum(
                getattr(env.reward_weights, key) * value for key, value in costs.items()))
            previous_action = action
            if repeat == 0:
                first_commands.append(commands[-1])
        if repeat == 1:
            np.testing.assert_array_equal(commands[-4:], first_commands)
    env.close()


def test_residual_config_roundtrip_and_sac_dr_defaults(tmp_path):
    import json
    from rl.sac_utils import (DEFAULT_CONFIG, config_path_for, load_config,
                              make_env, normalize_config)

    assert normalize_config() == DEFAULT_CONFIG
    config = normalize_config({"controller": "residual_sac", "residual_scale": 2.5,
                               "reward_weights": {"residual_effort": .2}})
    assert config_path_for("residual_sac").name == "residual_sac.json"
    path = tmp_path / "residual_sac.json"
    with pytest.raises(FileNotFoundError):
        load_config(path, controller="residual_sac")
    path.write_text(json.dumps(config), encoding="utf-8")
    restored = load_config(path, controller="residual_sac")
    assert restored == config
    env = make_env(restored)
    assert env.mode == "residual" and env.residual_scale == 2.5
    assert env.reward_weights.residual_effort == .2
    env.close()
    with pytest.raises(ValueError, match="controller"):
        load_config(path, controller="sac_dr")
