"""Shared SAC configuration, model construction, and clinical validation.

The only validation data path used by the pipeline is the common tune bank.
Population scoring remains in eval.harness; dense reward is never the objective.
"""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from controllers.sac_dr import SACDRController
from controllers.residual_sac import ResidualSACController, load_pid_params
from eval.harness import evaluate_controller
from rl.gym_env import ElbowExoEnv, RewardWeights
from rl.observations import POLICY_FEATURES
from tuning.tune_classical import summarize_results


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = ROOT / "rl" / "configs" / "sac_dr.json"
CONTROLLERS = ("sac_dr", "residual_sac")
DEFAULT_CONFIG = {
    "controller": "sac_dr",
    "regime": "central_60",
    "observation_features": list(POLICY_FEATURES),
    "reward_weights": {"tracking": 10.0, "velocity": 0.25, "action": 0.01,
                       "smoothness": 0.05, "rom": 5.0},
    "barrier_width": float(np.deg2rad(5.0)),
    "sac": {"learning_rate": 3e-4, "network_width": 256, "network_depth": 2,
            "batch_size": 256, "tau": 0.005, "gamma": 0.99,
            "target_entropy": -1.0, "ent_coef": "auto",
            "buffer_size": 100_000, "learning_starts": 1_000,
            "train_freq": 1, "gradient_steps": 1},
}
METRIC_FIELDS = ("mean_margin", "std_margin", "m_rom", "m_track", "m_int", "pass_rate")


def config_path_for(controller: str) -> Path:
    if controller not in CONTROLLERS:
        raise ValueError(f"Unsupported SAC controller: {controller}")
    return DEFAULT_CONFIG_PATH.with_name(f"{controller}.json")


def normalize_config(config: dict | None = None) -> dict:
    """Merge explicit partial overrides into defaults and reject contract changes."""
    result = deepcopy(DEFAULT_CONFIG)
    if config is not None and not isinstance(config, dict):
        raise ValueError("SAC configuration must be a JSON object")
    controller = (config or {}).get("controller", "sac_dr")
    if controller not in CONTROLLERS:
        raise ValueError(f"Unsupported SAC controller: {controller}")
    if controller == "residual_sac":
        result.update(controller=controller, residual_scale=1.0, pid_params=None)
        result["reward_weights"].update(residual_effort=0.01, residual_smoothness=0.05)
    if config is not None:
        unknown = set(config) - set(result) - {"provenance"}
        if unknown:
            raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
        for key, value in config.items():
            if key in ("sac", "reward_weights"):
                if not isinstance(value, dict) or set(value) - set(result[key]):
                    raise ValueError(f"Unknown or invalid {key} configuration")
                result[key].update(deepcopy(value))
            else:
                result[key] = deepcopy(value)
    if result["regime"] != "central_60":
        raise ValueError("Only central_60 training is supported")
    if controller == "residual_sac":
        result["pid_params"] = load_pid_params(params=result["pid_params"])
    if result["observation_features"] != list(POLICY_FEATURES):
        raise ValueError("Configuration changes the shared policy feature contract")
    RewardWeights(**result["reward_weights"])
    # Reuse environment validation for the ROM barrier and reward configuration.
    env = make_env(result)
    env.close()
    sac = result["sac"]
    for key in ("network_width", "network_depth", "batch_size", "buffer_size",
                "train_freq", "gradient_steps", "learning_starts"):
        value = sac[key]
        if type(value) is not int or value < (0 if key == "learning_starts" else 1):
            raise ValueError(f"Invalid integer SAC parameter: {key}")
    if sac["batch_size"] > sac["buffer_size"]:
        raise ValueError("batch_size cannot exceed buffer_size")
    if sac["train_freq"] != 1 or sac["gradient_steps"] != 1:
        raise ValueError("The SAC-DR pipeline uses one rollout step and one gradient step")
    for key in ("learning_rate", "tau", "gamma"):
        if not np.isfinite(sac[key]) or sac[key] <= 0:
            raise ValueError(f"SAC {key} must be finite and positive")
    if sac["tau"] > 1 or sac["gamma"] > 1:
        raise ValueError("SAC tau and gamma must be at most one")
    entropy = sac["ent_coef"]
    if isinstance(entropy, str):
        if entropy != "auto":
            if not entropy.startswith("auto_"):
                raise ValueError("ent_coef must be nonnegative, 'auto', or 'auto_<positive>'")
            initial = float(entropy[5:])
            if not np.isfinite(initial) or initial <= 0:
                raise ValueError("Automatic entropy initialization must be positive")
    elif not np.isfinite(entropy) or entropy < 0:
        raise ValueError("ent_coef must be finite and nonnegative")
    target = sac["target_entropy"]
    if target != "auto" and (not isinstance(target, (int, float)) or not np.isfinite(target)):
        raise ValueError("target_entropy must be a finite number or 'auto'")
    return result


def load_config(path: str | Path = DEFAULT_CONFIG_PATH, *, controller: str = "sac_dr") -> dict:
    """Use defaults only when absent; malformed existing configurations fail."""
    path = Path(path)
    config_path_for(controller)
    if controller == "residual_sac" and not path.exists():
        raise FileNotFoundError(f"Residual SAC requires a winning tuning configuration: {path}")
    config = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    result = normalize_config(config)
    if result["controller"] != controller:
        raise ValueError("Configuration controller does not match requested controller")
    return result


def make_env(config: dict) -> ElbowExoEnv:
    residual = config["controller"] == "residual_sac"
    kwargs = ({"residual_scale": config["residual_scale"], "pid_params": config["pid_params"]}
              if residual else {})
    return ElbowExoEnv(regime="central_60", mode="residual" if residual else "pure",
                       reward_weights=config["reward_weights"],
                       barrier_width=config["barrier_width"], **kwargs)


def build_model(env: ElbowExoEnv, config: dict, seed: int, device: str = "cpu"):
    """Create a fresh policy, optimizer, replay buffer, and seeded Gym instance."""
    from stable_baselines3 import SAC

    kwargs = deepcopy(config["sac"])
    width = kwargs.pop("network_width")
    depth = kwargs.pop("network_depth")
    model = SAC("MlpPolicy", env, seed=seed, device=device, verbose=0,
                policy_kwargs={"net_arch": [width] * depth}, **kwargs)
    if config["controller"] == "residual_sac":
        # SB3 persists custom attributes with the checkpoint for standalone inference.
        model.residual_sac_config = {key: deepcopy(config[key])
                                     for key in ("residual_scale", "pid_params")}
    return model


def evaluate_model(model, bank, config: dict | None = None) -> dict[str, float]:
    """Score 4 x 200 patient-task outcomes, with deterministic actions.

    std_margin is the population standard deviation of each patient's mean
    across the four tasks, matching the classical protocol. Pass rate counts
    individual patient-task margins >= 0. No training environment is reset.
    """
    was_training = model.policy.training
    try:
        if config is not None and config["controller"] == "residual_sac":
            controller = ResidualSACController(model=model, residual_scale=config["residual_scale"],
                                               pid_params=config["pid_params"])
        elif config is None and hasattr(model, "residual_sac_config"):
            controller = ResidualSACController(model=model)
        else:
            controller = SACDRController(model=model)
        stats = summarize_results(evaluate_controller(controller, bank))
    finally:
        model.policy.set_training_mode(was_training)
    return {"mean_margin": stats["objective"], "std_margin": stats["std_patient_margin"],
            "m_rom": stats["mean_m_rom"], "m_track": stats["mean_m_track"],
            "m_int": stats["mean_m_int"], "pass_rate": stats["pass_rate"]}
