"""Exercise trusted final Stable-Baselines3 checkpoints with fixed synthetic inputs."""
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC
import torch

ROOT = Path(__file__).resolve().parents[1]


def main():
    torch.set_num_threads(1)
    obs = np.zeros((2, 7), dtype=np.float32)
    for family in ('sac_dr', 'residual_sac'):
        for seed in range(10):
            folder = ROOT / 'rl/checkpoints' / family / f'seed_{seed}'
            run = json.loads((folder / 'run.json').read_bytes())
            model = SAC.load(str(folder / 'model.zip'), device='cpu')
            if model.num_timesteps != run['steps'] or model.observation_space.shape != (7,):
                raise ValueError(f'Model metadata mismatch in {folder}')
            first = model.predict(obs, deterministic=True)[0]
            second = model.predict(obs, deterministic=True)[0]
            np.testing.assert_array_equal(first, second)
            if first.shape != (2, 1) or not np.isfinite(first).all():
                raise ValueError(f'Invalid action for {folder}')
    print('Loaded and probed all 20 policies on CPU')


if __name__ == '__main__':
    main()
