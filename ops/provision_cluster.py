#!/usr/bin/env python3
"""Provision a long-lived GPU workspace pod for ehr-sequencing (and manage it).

Unlike ops/run_pipeline.py (one job, fetch, tear down), this brings a pod up with
the repo synced to ~/sky_workdir and ehrsequencing installed, then LEAVES IT
RUNNING so you can SSH in or send many jobs to it without re-provisioning.

NOTE: unlike the sibling repos, the default is a DRY RUN (plan + YAML, no cloud
calls). Billing starts only with --execute, the same as ops/run_pipeline.py.

Usage:
    python ops/provision_cluster.py                    # preview, no cloud calls
    python ops/provision_cluster.py --execute          # rtx4000ada (from config)
    python ops/provision_cluster.py --execute --gpu a40 --name ehrseq-a40

    ssh ehrseq-workspace                               # repo at ~/sky_workdir
    python ops/run_pipeline.py --execute --cluster ehrseq-workspace -- <cmd>

    python ops/provision_cluster.py --status
    python ops/provision_cluster.py --down             # tears down ehrseq-workspace
    python ops/provision_cluster.py --down ehrseq-a40
    python ops/provision_cluster.py --down-all
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from ops.gpu_runner import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    GPU_SPECS,
    WORKSPACE_NAME,
    InfraConfig,
    down,
    down_all,
    keepalive_config,
    list_clusters,
    print_dry_run,
    provision,
    status,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Provision / manage a long-lived ehr-sequencing GPU pod.")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--status", action="store_true", help="show clusters (sky status)")
    action.add_argument("--down", nargs="?", const=WORKSPACE_NAME, metavar="NAME",
                        help=f"tear down a cluster (default: {WORKSPACE_NAME})")
    action.add_argument("--down-all", action="store_true", help="tear down ALL clusters")
    action.add_argument("--execute", action="store_true",
                        help="provision for real (billing starts); default is a dry run")
    action.add_argument("--dry-run", action="store_true",
                        help="print the plan + YAML without launching (the default)")

    p.add_argument("--name", default=WORKSPACE_NAME, help=f"cluster name (default: {WORKSPACE_NAME})")
    p.add_argument("--gpu", choices=list(GPU_SPECS), default=None,
                   help="GPU type (default: from gpu_config.yaml)")
    vol = p.add_mutually_exclusive_group()
    vol.add_argument("--use-volume", dest="use_volume", action="store_true", default=None)
    vol.add_argument("--no-volume", dest="use_volume", action="store_false")
    p.add_argument("--data-path", default=None,
                   help="staged dataset to link as data/<data-path> (default: none)")
    p.add_argument("--extra-setup", default=None, help='e.g. "pip install jupyterlab ipykernel"')
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("-y", "--yes", action="store_true",
                   help="don't ask before provisioning when other clusters are already up")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    try:
        if args.status:
            return status()
        if args.down_all:
            return down_all()
        if args.down:
            return down(args.down)

        infra = InfraConfig.from_yaml(args.config)
        infra.apply_overrides(gpu=args.gpu, use_volume=args.use_volume,
                              data_path=args.data_path, extra_setup=args.extra_setup)
        config = keepalive_config(infra, args.name)

        if not args.execute:
            print_dry_run(config, infra)
            print(f"Add --execute to provision '{args.name}' for real "
                  f"(~${infra.spec.usd_per_hr:.2f}/hr until `--down`).")
            return

        up = [(n, st) for n, st in list_clusters() if st in ("UP", "INIT")]
        if any(n == args.name for n, _ in up):
            print(f"'{args.name}' is already up -- ssh {args.name}  (re-running setup on it)")
        elif up and not args.yes:
            print("Already running: " + ", ".join(f"{n} ({st})" for n, st in up))
            if input(f"Provision another cluster '{args.name}'? [y/N] ").strip().lower() != "y":
                return
        provision(config, args.name)
    except (RuntimeError, subprocess.CalledProcessError) as e:
        sys.exit(f"[ehrseq-ops] {e}")


if __name__ == "__main__":
    main()
