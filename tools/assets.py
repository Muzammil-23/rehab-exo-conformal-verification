"""Verify a trusted archive offline and restore only inventoried files."""
import argparse
import csv
from hashlib import file_digest
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def verify(stream, row):
    if file_digest(stream, 'sha256').hexdigest() != row['sha256']:
        raise ValueError(f"SHA-256 mismatch for {row['path']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--restore', type=Path, metavar='ZIP')
    parser.add_argument('--source-only', action='store_true')
    args = parser.parse_args()
    with (ROOT / 'inventory.csv').open(encoding='utf8', newline='') as f:
        rows = {row['path']: row for row in csv.DictReader(f)}
    members = {p for p, row in rows.items() if row['storage'] == 'archive'}
    if args.restore:
        expected = (ROOT / 'experiments.sha256').read_text().split()[0]
        with args.restore.open('rb') as f:
            if file_digest(f, 'sha256').hexdigest() != expected:
                raise ValueError("Unexpected archive digest")
        with ZipFile(args.restore) as z:
            if sorted(z.namelist()) != sorted(members):
                raise ValueError("Unexpected archive members")
            for p in sorted(members):
                dest = ROOT / p
                if not dest.resolve().is_relative_to(ROOT) or dest.is_symlink():
                    raise ValueError(f"Unsafe destination {p}")
                if dest.exists():
                    with dest.open('rb') as f:
                        verify(f, rows[p])
                if z.getinfo(p).file_size != int(rows[p]['bytes']):
                    raise ValueError(f"Unexpected size for {p}")
            for p in sorted(members):
                dest = ROOT / p
                if dest.exists():
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.open(p) as source, dest.open('xb') as out:
                    while block := source.read(1024 * 1024):
                        out.write(block)
    checked = 0
    for p, row in rows.items():
        if args.source_only and p in members:
            continue
        with (ROOT / p).open('rb') as f:
            verify(f, row)
        checked += 1
    print(f'Verified {checked} files')


if __name__ == '__main__':
    main()
