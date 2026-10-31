#!/usr/bin/env python3
"""Stage local datasets / checkpoints to a running pod's network volume.

OPTIONAL for most ehr-sequencing work: the survival benchmarks generate their
synthetic cohorts on the fly, so nothing needs staging. Use this when a job
needs real data (e.g. Synthea exports under data/) or a pretrained checkpoint.

Each path is rsynced to the volume under the project namespace, mirroring its
repo-relative layout, and symlinked into the pod's ~/sky_workdir so scripts find
it at the same relative path as locally:

    local:   data/synthea/v1/
    volume:  /runpod-volume/ehr-sequencing/data/synthea/v1/   (persists across pods)
    link:    ~/sky_workdir/data/synthea/v1 -> volume path

Usage:
    python ops/stage_data.py --dry-run data/synthea/v1      # preview (no cluster needed)
    python ops/stage_data.py data/synthea/v1                # auto-detects the single UP cluster
    python ops/stage_data.py --cluster ehrseq-workspace data/synthea/v1 checkpoints/best_model.pt

Later launches link a staged dataset automatically with --data-path synthea/v1
(or data_path in gpu_config.yaml).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from ops.gpu_runner import DEFAULT_CONFIG_PATH, InfraConfig, list_clusters  # noqa: E402


def _run(cmd: list[str]) -> None:
    print(f"[ehrseq-ops] $ {' '.join(cmd)}", flush=True)
    rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        sys.exit(f"[ehrseq-ops] command failed (exit {rc})")


def _resolve_cluster(explicit: str | None) -> str:
    if explicit:
        return explicit
    up = [n for n, st in list_clusters() if st == "UP"]
    if len(up) == 1:
        print(f"[ehrseq-ops] auto-detected cluster: {up[0]}")
        return up[0]
    if not up:
        sys.exit("[ehrseq-ops] no running cluster. Provision one first:\n"
                 "    python ops/provision_cluster.py --execute")
    sys.exit(f"[ehrseq-ops] several clusters are up ({', '.join(up)}); pass --cluster NAME")


def _rel_to_repo(path: Path) -> str:
    """Repo-relative POSIX path; paths outside the repo land under data/<name>."""
    try:
        return path.resolve().relative_to(_PROJECT_ROOT).as_posix()
    except ValueError:
        return f"data/{path.resolve().name}"


def _size_mb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / 1e6
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def stage_path(cluster: str, local: Path, remote_root: str, dry_run: bool) -> None:
    rel = _rel_to_repo(local)
    dest = f"{remote_root}/{rel}"
    link = f"~/sky_workdir/{rel}"
    print(f"\n  source : {local.resolve()}")
    print(f"  volume : {cluster}:{dest}")
    print(f"  link   : {link} -> {dest}")
    print(f"  size   : {_size_mb(local):,.1f} MB")
    if dry_run:
        print("  [dry-run] not transferring.")
        return

    parent = str(Path(dest).parent)
    _run(["ssh", cluster, f"mkdir -p '{parent}'"])
    # -L: copy symlink targets; --no-owner/--no-group: RunPod volumes refuse chown.
    src = str(local.resolve()) + ("/" if local.is_dir() else "")
    _run(["rsync", "-Pavz", "-L", "--no-owner", "--no-group", src, f"{cluster}:{dest}"])
    # Replace any real dir stub left by workdir sync (ln -sfn would nest inside it).
    _run(["ssh", cluster,
          f"mkdir -p $(dirname {link}) && "
          f"{{ [ -d {link} ] && [ ! -L {link} ] && rm -rf {link} || true; }} && "
          f"ln -sfn '{dest}' {link}"])
    print("  staged.")


def main() -> None:
    p = argparse.ArgumentParser(description="Stage local paths to a running pod's network volume.")
    p.add_argument("paths", nargs="+", type=Path, help="local files/dirs, e.g. data/synthea/v1")
    p.add_argument("--cluster", default=None, help="target cluster (default: the single UP one)")
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--dry-run", action="store_true", help="show what would transfer; no cluster needed")
    args = p.parse_args()

    missing = [str(x) for x in args.paths if not x.exists()]
    if missing:
        sys.exit("[ehrseq-ops] not found: " + ", ".join(missing))

    infra = InfraConfig.from_yaml(args.config)
    if not infra.use_volume:
        print("[ehrseq-ops] note: use_volume is false in the config; staged files still go to "
              f"{infra.remote_root} but only persist if that volume is mounted.")
    cluster = args.cluster or ("<cluster>" if args.dry_run else _resolve_cluster(None))

    print("=" * 64)
    print(f"staging {len(args.paths)} path(s) -> {cluster}:{infra.remote_root}")
    print("=" * 64)
    for path in args.paths:
        stage_path(cluster, path, infra.remote_root, args.dry_run)
    print("\n" + "=" * 64)
    print("dry run complete -- remove --dry-run to transfer." if args.dry_run
          else f"done. verify: ssh {cluster} 'ls {infra.remote_root}'")
    print("=" * 64)


if __name__ == "__main__":
    main()
