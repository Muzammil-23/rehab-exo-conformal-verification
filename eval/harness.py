"""Vectorized 200 Hz control with clinical scoring at every 1 ms plant sample."""

from dataclasses import dataclass

import numpy as np

from controllers.base import Controller
from eval.spec_margin import MarginResult, margins_from_metrics
from plant.dynamics import VectorizedElbowPlant, quantize_angle
from plant.params import CONTROL_DT, PLANT_DT, SUBSTEPS_PER_TICK, get_nominal_dict
from plant.patient import BatchParams
from plant.trajectories import TaskSpec, get_task_suite


@dataclass(frozen=True)
class RolloutResult:
    task_name: str
    margins: MarginResult
    # Optional true-state evaluator trace; never supplied to controllers.
    trace: dict[str, np.ndarray] | None = None


def run_rollout(controller: Controller, params: BatchParams, task: TaskSpec,
                level: str = "nominal", record: bool = False) -> RolloutResult:
    """Reset and run one task. Commands are raw, held for five plant substeps.

    Scoring includes t=0 and T_end on the 1 ms grid. By default only streaming
    statistics are retained, so memory usage scales with the patient batch size.
    record=True retains (n_plant_samples, n_envs) q and tau_int histories.
    """
    if not isinstance(controller, Controller):
        raise TypeError("controller must be a Controller subclass instance")
    if not np.isclose(controller.dt, CONTROL_DT, rtol=0, atol=1e-12):
        raise ValueError("Controller dt must equal CONTROL_DT (0.005 s)")
    n_ticks = int(round(task.duration / CONTROL_DT))
    if n_ticks <= 0 or not np.isclose(n_ticks * CONTROL_DT, task.duration, rtol=0, atol=1e-12):
        raise ValueError("Task duration must be a positive multiple of CONTROL_DT")
    plant = VectorizedElbowPlant(params)
    q_meas, qd_meas = plant.reset(task.q_init, task.qd_init)
    qd_meas.fill(0.0)
    controller.reset(params.n_envs, get_nominal_dict())
    times = np.arange(n_ticks * SUBSTEPS_PER_TICK + 1) * PLANT_DT
    refs = task.eval_fn(times)
    low, high = plant.q.copy(), plant.q.copy()
    error_sum = np.zeros(params.n_envs)
    peak = np.zeros(params.n_envs)
    ideal_peak = np.zeros(params.n_envs)
    trace = None
    if record:
        trace = {"t": times, "q_ref": refs[0].copy(),
                 "qd_ref": refs[1].copy(), "qdd_ref": refs[2].copy(),
                 "q": np.empty((len(times), params.n_envs)),
                 "tau_int": np.empty((len(times), params.n_envs))}

    def sample(i):
        nonlocal low, high, error_sum, peak, ideal_peak
        if not np.all(np.isfinite(plant.q)) or not np.all(np.isfinite(plant.tau_int)):
            raise ValueError(f"Nonfinite plant state at sample {i}")
        low = np.minimum(low, plant.q)
        high = np.maximum(high, plant.q)
        error_sum += (plant.q - refs[0][i]) ** 2
        peak = np.maximum(peak, np.abs(plant.tau_int))
        ideal = plant.ideal_inverse_dynamics_torque(*(ref[i] for ref in refs))
        ideal_peak = np.maximum(ideal_peak, np.abs(ideal))
        if trace is not None:
            trace["q"][i] = plant.q
            trace["tau_int"][i] = plant.tau_int

    sample(0)
    for tick in range(n_ticks):
        i = tick * SUBSTEPS_PER_TICK
        obs = {"q": q_meas.copy(), "qd": qd_meas.copy(),
               "q_ref": np.full(params.n_envs, refs[0][i]),
               "qd_ref": np.full(params.n_envs, refs[1][i]),
               "qdd_ref": np.full(params.n_envs, refs[2][i]),
               "t": np.full(params.n_envs, tick * CONTROL_DT)}
        command = np.asarray(controller.act(obs), dtype=np.float64)
        if command.shape != (params.n_envs,) or not np.all(np.isfinite(command)):
            raise ValueError("Controller command must be finite with shape (n_envs,)")
        for j in range(SUBSTEPS_PER_TICK):
            plant.step_substep(command)
            sample(i + j + 1)
        next_q = quantize_angle(plant.q, params.sigma_q)
        qd_meas = (next_q - q_meas) / CONTROL_DT
        q_meas = next_q
    margins = margins_from_metrics(low, high, np.sqrt(error_sum / len(times)),
                                   peak, ideal_peak, level)
    return RolloutResult(task.name, margins, trace)


def evaluate_controller(controller: Controller, params: BatchParams,
                        level: str = "nominal", record: bool = False) -> dict[str, RolloutResult]:
    """Run the frozen get_task_suite(), resetting controller and plant per task.

    The tuning objective is mean([r.margins.margin for r in results.values()]).
    No patients are sampled here: callers supply the bank appropriate to their split.
    """
    return {name: run_rollout(controller, params, task, level, record)
            for name, task in get_task_suite().items()}
