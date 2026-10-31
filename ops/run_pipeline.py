#!/usr/bin/env python3
"""Run one ehr-sequencing command on a remote GPU pod (SkyPilot + RunPod).

Everything after a literal ``--`` is the command to run (from the repo root).

Modes:
  (default)     DRY RUN -- print the generated SkyPilot YAML + cost. No cloud
                calls, no SkyPilot needed.
  --execute     Launch on a pod, rsync output/ back, tear the pod down.
  --local-only  Run the same command on THIS machine (no pod) -- smoke-test first.

Teardown: a fresh pod is torn down after the job unless --no-teardown. When
reusing a warm pod with --cluster, it is KEPT unless --teardown is passed.

Usage:
    # 1. Smoke-test locally (MPS/CPU), same command line
    python ops/run_pipeline.py --local-only -- \\
        python examples/survival_analysis/benchmark_hierarchical_vs_flat.py \\
        --data-scale smoke --epochs 2 --output-dir output/bench_smoke

    # 2. Inspect what would launch (default: dry run)
    python ops/run_pipeline.py -- \\
        python examples/survival_analysis/benchmark_hierarchical_vs_flat.py \\
        --data-scale local --output-dir output/bench_local

    # 3. Launch for real; results land in ./output/bench_local/
    python ops/run_pipeline.py --execute -- \\
        python examples/survival_analysis/benchmark_hierarchical_vs_flat.py \\
        --data-scale local --output-dir output/bench_local

    # Reuse a warm pod (from ops/provision_cluster.py); it stays up afterwards
    python ops/run_pipeline.py --execute --cluster ehrseq-workspace -- <cmd>
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

# Make `from ops.gpu_runner import ...` work for `python ops/run_pipeline.py`
# from any cwd (and win over any other installed top-level `ops` package).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from ops.gpu_runner import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    GPU_SPECS,
    InfraConfig,
    build_skypilot_config,
    launch,
    print_dry_run,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _split_argv(argv: list[str]) -> tuple[list[str], list[str]]:
    """Split on the first ``--`` into (runner args, task argv)."""
    if "--" not in argv:
        return argv, []
    i = argv.index("--")
    return argv[:i], argv[i + 1:]


def _parse_args(runner_argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run an ehr-sequencing command on a remote GPU pod (dry-run by default).",
        usage="%(prog)s [options] -- <command ...>",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="launch for real (default: dry run)")
    mode.add_argument("--local-only", action="store_true",
                      help="run the command on this machine instead (no pod, no SkyPilot)")

    p.add_argument("--gpu", choices=list(GPU_SPECS), default=None,
                   help="GPU type (default: from gpu_config.yaml)")
    p.add_argument("--cloud", default=None, help="SkyPilot cloud (default: runpod)")
    vol = p.add_mutually_exclusive_group()
    vol.add_argument("--use-volume", dest="use_volume", action="store_true", default=None,
                     help="mount the network volume (default: from config)")
    vol.add_argument("--no-volume", dest="use_volume", action="store_false",
                     help="don't mount the volume (any datacenter; outputs only on the pod)")
    p.add_argument("--data-path", default=None,
                   help="staged dataset to link as data/<data-path> (default: none)")
    p.add_argument("--extra-setup", default=None,
                   help='extra setup shell, e.g. "pip install gensim"')

    p.add_argument("--cluster", default=None,
                   help="cluster name to (re)use; default: a fresh one named after the job")
    td = p.add_mutually_exclusive_group()
    td.add_argument("--teardown", dest="teardown", action="store_true", default=None,
                    help="tear the pod down after the job (default for fresh pods)")
    td.add_argument("--no-teardown", dest="teardown", action="store_false",
                    help="keep the pod alive afterwards (default with --cluster)")

    p.add_argument("--job-name", default=None, help="default: ehrseq-<script-name>")
    p.add_argument("--output-dir", default=None,
                   help="local dir that receives the pod's output/ (default: ./output)")
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    return p.parse_args(runner_argv)


def _run_local(task_argv: list[str]) -> None:
    """Exec the task argv directly here (no shell; caller's quoting preserved)."""
    logger.info("running locally (no pod): %s", " ".join(task_argv))
    sys.exit(subprocess.run(task_argv, cwd=_PROJECT_ROOT).returncode)


def main() -> None:
    runner_argv, task_argv = _split_argv(sys.argv[1:])
    args = _parse_args(runner_argv)
    if not task_argv:
        sys.exit("error: give the command to run after '--', e.g.\n"
                 "  python ops/run_pipeline.py -- python examples/survival_analysis/"
                 "benchmark_hierarchical_vs_flat.py --data-scale local")

    if args.local_only:
        _run_local(task_argv)

    infra = InfraConfig.from_yaml(args.config)
    infra.apply_overrides(gpu=args.gpu, cloud=args.cloud, use_volume=args.use_volume,
                          data_path=args.data_path, extra_setup=args.extra_setup)

    # Joined verbatim into the pod's bash script (as in the sibling repos), so
    # quoted shell syntax works: -- 'python a.py && python b.py'
    run_command = " ".join(task_argv)
    config = build_skypilot_config(infra, run_command, job_name=args.job_name)
    output_local = Path(args.output_dir) if args.output_dir else None

    if not args.execute:
        print_dry_run(config, infra, output_local)
        return

    # Never tear down a pre-existing workspace by surprise.
    teardown = args.teardown if args.teardown is not None else args.cluster is None
    try:
        launch(config, infra, output_local=output_local, cluster=args.cluster, teardown=teardown)
    except RuntimeError as e:
        sys.exit(f"[ehrseq-ops] {e}")


if __name__ == "__main__":
    main()
