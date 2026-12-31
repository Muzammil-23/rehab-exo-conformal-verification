"""Multi-seed SAC training: --controller sac_dr or residual_sac.

Defaults: 10 independent seeds, 300000 steps each, CPU execution, and clinical
validation every 10000 steps. SAC-DR can use built-in defaults; Residual SAC
requires its winning tuning configuration.
Seed directories are never reused, so checkpoints and curves cannot be mixed
across experiments. Use --output-dir for a new experiment destination.
"""

import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

from stable_baselines3.common.callbacks import BaseCallback

from rl.sac_utils import (CONTROLLERS, METRIC_FIELDS, ROOT, build_model, config_path_for,
                          evaluate_model, load_config, make_env)
from tuning.make_tune_bank import DEFAULT_PATH, TUNE_BANK_SEED
from tuning.tune_classical import load_tune_bank


DEFAULT_OUTPUT_DIR = ROOT / "rl" / "checkpoints" / "sac_dr"
CURVE_FIELDS = ("timesteps", *METRIC_FIELDS, "seed_index", "seed", "runtime_seconds")


class ClinicalMarginCallback(BaseCallback):
    """Log deterministic, vectorized validation independently of rollout reward.

    Evaluate at rollout starts, after the preceding gradient update, so a
    snapshot at a given timestep represents the trained policy at that step.
    Initial and final snapshots share a timestep grid across random seeds.
    Evaluation does not reset or step the training environment or replay buffer.
    """

    def __init__(self, bank, csv_file, *, eval_freq: int, seed_index: int, seed: int,
                 config: dict | None = None):
        super().__init__(verbose=0)
        if eval_freq <= 0:
            raise ValueError("eval_freq must be positive")
        self.bank = bank
        self.config = config
        self.csv_file = csv_file
        self.writer = csv.DictWriter(csv_file, fieldnames=CURVE_FIELDS)
        self.writer.writeheader()
        self.csv_file.flush()
        self.eval_freq = eval_freq
        self.seed_index = seed_index
        self.seed = seed
        self.last_snapshot = None
        self.started = perf_counter()

    def _snapshot(self):
        timesteps = int(self.model.num_timesteps)
        if self.last_snapshot == timesteps:
            return
        stats = evaluate_model(self.model, self.bank, self.config)
        self.writer.writerow({"timesteps": timesteps, **stats,
                              "seed_index": self.seed_index, "seed": self.seed,
                              "runtime_seconds": perf_counter() - self.started})
        self.csv_file.flush()
        os.fsync(self.csv_file.fileno())
        self.last_snapshot = timesteps

    def _on_training_start(self) -> None:
        self._snapshot()

    def _on_rollout_start(self) -> None:
        if (self.last_snapshot is None
                or self.model.num_timesteps - self.last_snapshot >= self.eval_freq):
            self._snapshot()

    def _on_step(self) -> bool:
        return True

    def _on_training_end(self) -> None:
        self._snapshot()


def train_seeds(controller: str = "sac_dr", *, seeds: int = 10, steps: int = 300_000,
                config_path: str | Path | None = None, seed: int = 0,
                eval_freq: int = 10_000, bank_path: str | Path = DEFAULT_PATH,
                output_dir: str | Path | None = None, device: str = "cpu",
                torch_threads: int = 1) -> list[Path]:
    """Train fresh models with RNG seeds seed + k; save seed_<k>/model.zip.

    Each seed gets a fresh environment, actor/critics, optimizers, replay buffer,
    and Python/NumPy/PyTorch RNG initialization through SB3. Only the common
    tuning bank is read for learning curves; no held-out split is accessed.
    The per-seed scalar curves can be aligned by timesteps for seed-level IQM
    and bootstrap confidence intervals. Validation does not select checkpoints:
    model.zip always contains the final policy after the requested step budget.
    """
    if controller not in CONTROLLERS:
        raise ValueError(f"Unsupported SAC controller: {controller}")
    if min(seeds, steps, eval_freq, torch_threads) <= 0:
        raise ValueError("seeds, steps, eval_freq, and torch_threads must be positive")
    if seed < 0 or seed + seeds - 1 >= 2**32:
        raise ValueError("All RNG seeds must fit uint32")
    config_path = Path(config_path) if config_path is not None else config_path_for(controller)
    output_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR.with_name(controller)
    config = load_config(config_path, controller=controller)
    bank = load_tune_bank(bank_path)
    bank_hash = hashlib.sha256(Path(bank_path).read_bytes()).hexdigest()
    run_dirs = [output_dir / f"seed_{k}" for k in range(seeds)]
    for path in run_dirs:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite seed run: {path}")
    import torch

    torch.set_num_threads(torch_threads)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = []
    for index, run_dir in enumerate(run_dirs):
        training_seed = seed + index
        run_dir.mkdir()  # Exclusive directory creation protects partial runs, too.
        metadata = {
            "controller": controller, "seed_index": index, "training_seed": training_seed,
            "environment_seed": training_seed, "python_seed": training_seed,
            "numpy_seed": training_seed, "torch_seed": training_seed,
            "steps": steps, "eval_freq": eval_freq, "device": device,
            "torch_threads": torch_threads, "config": config,
            "config_source": str(config_path.resolve()) if config_path.exists() else "built-in defaults",
            "bank_path": str(Path(bank_path).resolve()), "bank_seed": TUNE_BANK_SEED,
            "bank_sha256": bank_hash, "level": "nominal",
            "std_margin_definition": "std of 200 patient means across four tasks (ddof=0)",
            "pass_rate_definition": "fraction of 800 patient-task margins >= 0",
        }
        with (run_dir / "run.json").open("x", encoding="utf-8") as output:
            json.dump(metadata, output, indent=2, allow_nan=False)
        env = make_env(config)
        model = None
        try:
            model = build_model(env, config, training_seed, device)
            with (run_dir / "learning_curve.csv").open("x", newline="", encoding="utf-8") as output:
                callback = ClinicalMarginCallback(bank, output, eval_freq=eval_freq,
                                                  seed_index=index, seed=training_seed, config=config)
                model.learn(total_timesteps=steps, callback=callback)
            checkpoint = run_dir / "model.zip"
            model.save(str(checkpoint))
            checkpoints.append(checkpoint)
            print(f"{controller} seed_{index} (RNG seed {training_seed}): saved {checkpoint}")
        finally:
            env.close()
            # Drop references from the callback as well as the local model before
            # starting the next seed; optimizers/replay buffers are never reused.
            if model is not None:
                del model
            if "callback" in locals():
                del callback
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return checkpoints


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=CONTROLLERS, default="sac_dr")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--config", type=Path, help="Defaults to rl/configs/<controller>.json")
    parser.add_argument("--seed", type=int, default=0, help="First RNG seed; seed k uses this + k")
    parser.add_argument("--eval-freq", type=int, default=10_000)
    parser.add_argument("--bank", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--output-dir", type=Path, help="Defaults to rl/checkpoints/<controller>")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    args = parser.parse_args()
    train_seeds(args.controller, seeds=args.seeds, steps=args.steps, config_path=args.config,
                seed=args.seed, eval_freq=args.eval_freq, bank_path=args.bank,
                output_dir=args.output_dir, device=args.device, torch_threads=args.torch_threads)


if __name__ == "__main__":
    main()
