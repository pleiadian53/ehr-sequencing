"""
Download a public dataset and convert it into the harness's canonical tables, once.

Files go to the shared data lake (``$DATA_LAKE_ROOT``, else ``~/work/data``): the published files under
``clinical/<name>/raw`` and the canonical tables under ``clinical/<name>/canonical``. Both steps skip work already
done, so a run can be repeated after an interruption.

Usage:
    python examples/methodology/prepare_data.py physionet_challenge_2012
    python examples/methodology/prepare_data.py physionet_challenge_2019 --workers 32
    python examples/methodology/prepare_data.py ckd_sim --source output/ckd_sim/at_risk_20k --name ckd_sim_at_risk_20k
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from harness import datasets
from harness.paths import canonical_dir, raw_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', choices=sorted(datasets.REGISTRY))
    parser.add_argument('--name', help='folder name in the data lake (default: the dataset name)')
    parser.add_argument('--source', type=Path, help='for generated datasets: the folder to convert')
    parser.add_argument('--root', type=Path, help='data lake root (default: $DATA_LAKE_ROOT or ~/work/data)')
    parser.add_argument('--workers', type=int, default=8, help='parallel downloads and parsing processes')
    parser.add_argument('--skip-download', action='store_true')
    parser.add_argument('--force', action='store_true', help='rebuild the canonical tables even if present')
    args = parser.parse_args()

    module = datasets.get(args.dataset)
    name = args.name or args.dataset
    raw = args.source if args.source is not None else raw_dir(name, root=args.root)
    out = canonical_dir(name, root=args.root)

    if args.source is None and not args.skip_download:
        start = time.time()
        print(f'downloading {args.dataset} into {raw}', flush=True)
        fetched = module.download(raw, workers=max(args.workers, 4) * 4)
        print(f'  {fetched:,} files fetched in {time.time() - start:.0f} s', flush=True)

    if (out / 'manifest.json').exists() and not args.force:
        print(f'canonical tables already in {out} (use --force to rebuild)')
        return
    start = time.time()
    print(f'preparing canonical tables in {out}', flush=True)
    manifest = module.prepare(raw, out, workers=args.workers)
    print(f'  {manifest.n_subjects:,} subjects, {manifest.n_events:,} events, {manifest.n_codes} codes '
          f'in {time.time() - start:.0f} s')


if __name__ == '__main__':
    main()
