"""Replay figures and strict tables in a new work tree using archived inputs."""
import argparse
import filecmp
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def replay(work):
    work.mkdir(parents=True, exist_ok=False)
    def ignored(folder, entries):
        if Path(folder) == ROOT / 'results/strict_extension/b3':
            return [entry for entry in entries if not entry.endswith('.py')]
        return shutil.ignore_patterns('__pycache__', '*.png', '*.pdf', '*.eps', '*.zip', '*.log')(folder, entries)

    for folder in ('scripts', 'eval', 'plant', 'controllers', 'tests', 'spec', 'rl', 'tuning', 'results'):
        shutil.copytree(ROOT / folder, work / folder,
                        ignore=ignored
                        if folder == 'results' else shutil.ignore_patterns('__pycache__'))

    def run(*args):
        print('Running', *args, flush=True)
        subprocess.run([sys.executable, '-B', *args], cwd=work, check=True)

    run('-m', 'scripts.make_figures', '--envelopes-dir', 'results/envelopes_full',
        '--shifts-dir', 'results/shifts_full', '--output-dir', 'scratch/figures')
    for ext in ['csv', 'tex']:
        name = 'summary_metrics.' + ext
        if not filecmp.cmp(work / 'scratch/figures/tables' / name,
                           ROOT / 'results/figures_full/tables' / name, shallow=False):
            raise ValueError(f'Table mismatch in {name}')
    for path in sorted((work / 'scripts').glob('fig*.py')):
        run('-m', 'scripts.' + path.stem)
    run('-m', 'scripts.make_fig8_pass_vs_certified')
    for path in sorted((work / 'results/figures_detailed').glob('fig*.py')):
        run(path.relative_to(work).as_posix())
    # B1 reads stored task metrics and performs inference with the saved forest.
    run('-c', 'from pathlib import Path; from scripts import reconstruct_strict_boundaries as b; '
        'p=Path("scratch/b1"); p.mkdir(); b.build(p)')
    for file in (work / 'scratch/b1').iterdir():
        expected = ROOT / 'results/strict_extension' / file.name
        if not filecmp.cmp(expected, file, shallow=False):
            raise ValueError(f'B1 output mismatch in {file.name}')
    b3 = Path('results/strict_extension/b3')
    for script in ['reproduce.py', 'tables.py', 'report.py']:
        run((b3 / script).as_posix())
    for pattern in ('*.csv', '*.tex', '*.md'):
        for file in (ROOT / b3).glob(pattern):
            if not filecmp.cmp(file, work / b3 / file.name, shallow=False):
                raise ValueError(f'B3 output mismatch in {file.name}')
    print('Summary and strict tables match the archive')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='New working directory')
    dest = parser.parse_args().destination.resolve()
    if dest.is_relative_to(ROOT) and dest.relative_to(ROOT).parts[:1] != ('scratch',):
        parser.error('Use scratch/<new-name> or a new directory outside the repository')
    replay(dest)
