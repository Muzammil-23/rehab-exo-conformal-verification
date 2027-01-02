"""Check the restored experiment without deserializing estimators or fitting models."""
import csv
import json
from hashlib import file_digest
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
BANK = ROOT / 'tuning/logs/tune_bank.npz'
B1 = RESULTS / 'strict_extension'


def read(path):
    return json.loads(path.read_bytes())


def check(path, expected):
    with path.open('rb') as f:
        if file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError(f'Invalid digest for {path}')


def require(condition, item):
    if not condition:
        raise ValueError(f'Unexpected data in {item}')


def main():
    splits = RESULTS / 'patient_splits'
    for meta in read(splits / 'manifest.json')['splits'].values():
        check(splits / meta['file'], meta['sha256'])
    for log in (ROOT / 'tuning/logs').glob('*_optuna.json'):
        run = read(log)
        check(BANK, run['bank_sha256'])
        require(len(run['trials']) == 100, log)
    envelopes = RESULTS / 'envelopes_full'
    shifts = RESULTS / 'shifts_full'
    env = read(envelopes / 'manifest.json')
    shift = read(shifts / 'manifest.json')
    require(env['run_id'] == shift['envelope_run_id'] == '52425723ea80', envelopes)
    require(shift['run_id'] == 'c1f04b70c5f3', shifts)
    for meta in [env, shift]:
        require(meta['complete'] and not meta['smoke'], meta['run_id'])
        for path, expected in meta['hashes'].items():
            check(ROOT / path, expected)
    policies = 0
    for controller, seeds in env['seeds'].items():
        for seed in seeds:
            if seed is not None:
                folder = ROOT / 'rl/checkpoints' / controller / f'seed_{seed}'
                run = read(folder / 'run.json')
                check(BANK, run['bank_sha256'])
                require(run['config'] == read(ROOT / 'rl/configs' / f'{controller}.json'), folder)
                require(run['training_seed'] == seed and run['steps'] == 300000, folder)
                with ZipFile(folder / 'model.zip') as z:
                    require('policy.pth' in z.namelist() and z.testzip() is None, folder)
                policies += 1
            label = 'classical' if seed is None else f'seed_{seed}'
            for root, meta in [(envelopes, env), (shifts, shift)]:
                folder = root / 'cache' / meta['run_id'] / controller / label
                require((folder / 'results.json').is_file(), folder)
                expected = 12 if root == envelopes else 2
                require(len(list(folder.glob('*.npz'))) + len(list(folder.glob('*.joblib'))) == expected - 1, folder)
    require(policies == 20, 'policy count')
    for folder in [B1, B1 / 'b2', B1 / 'b3']:
        meta = read(folder / 'manifest.json')
        require(meta.get('source_run', meta.get('run_id')) == env['run_id'], folder)
        for name, digest in meta['outputs_sha256'].items():
            check(folder / name, digest)
        for field in ('source_chain', 'b1_inputs_sha256'):
            for name, digest in meta.get(field, {}).items():
                check(ROOT / name, digest)
    for file in [B1 / 'source_sha256.json', B1 / 'b3/preservation_sha256.json']:
        for name, digest in read(file).items():
            check(ROOT / name, digest)
    for path in ('test_metrics.csv', 'boundary_metrics.csv'):
        with (B1 / 'b2' / path).open(newline='') as stream:
            for row in csv.DictReader(stream):
                require(sum(int(row[k]) for k in ['safe', 'uncertain', 'unsafe']) == int(row['n']), path)
    print('Verified both runs, 20 policies, 23 paired cache directories and B1/B2/B3')


if __name__ == '__main__':
    main()
