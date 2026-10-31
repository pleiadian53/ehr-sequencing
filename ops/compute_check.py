#!/usr/bin/env python3
"""Compute check -- what hardware am I on, and do I need a pod?

Reports device (CUDA / Apple MPS / CPU), VRAM, RAM, CPU cores and free disk.
Run it locally before paying for a GPU, or on a fresh pod to confirm you got
the GPU you asked for. No torch import needed (uses nvidia-smi / sysctl).

Usage:
    python ops/compute_check.py
    python ops/compute_check.py --path output/ --json

Programmatic::

    from ops.compute_check import detect_hardware
    if detect_hardware().device != "cuda": ...
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class ComputeReport:
    device: str          # "cuda" | "mps" | "cpu"
    device_name: str
    vram_gb: float       # 0.0 for MPS (unified memory) / CPU
    n_gpus: int
    cpu_count: int
    ram_gb: float
    disk_free_gb: float
    platform: str


def _cuda() -> tuple[str, float, int]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        ).stdout.strip().splitlines()
        name, mib = out[0].split(",", 1)
        return name.strip(), float(mib) / 1024, len(out)
    except (FileNotFoundError, subprocess.CalledProcessError, IndexError, ValueError):
        return "", 0.0, 0


def _sysctl(key: str) -> str:
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return ""


def _ram_gb() -> float:
    if platform.system() == "Darwin":
        mem = _sysctl("hw.memsize")
        if mem.isdigit():
            return int(mem) / 1024**3
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1024**2
    except OSError:
        pass
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    except (ValueError, OSError):
        return 0.0


def detect_hardware(path: str = ".") -> ComputeReport:
    check = Path(path) if Path(path).exists() else Path(".")
    common = dict(cpu_count=os.cpu_count() or 0, ram_gb=_ram_gb(),
                  disk_free_gb=shutil.disk_usage(check).free / 1024**3,
                  platform=platform.platform())
    name, vram, n = _cuda()
    if name:
        return ComputeReport("cuda", name, vram, n, **common)
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return ComputeReport("mps", _sysctl("machdep.cpu.brand_string") or "Apple Silicon",
                             0.0, 1, **common)
    return ComputeReport("cpu", platform.processor() or "unknown CPU", 0.0, 0, **common)


def print_report(r: ComputeReport) -> None:
    bar = "=" * 64
    print(bar)
    print("[ehrseq-ops] compute check")
    print(bar)
    print(f"  platform  : {r.platform}")
    print(f"  device    : {r.device_name} ({r.device})")
    if r.vram_gb:
        print(f"  vram      : {r.vram_gb:.1f} GB x{r.n_gpus}")
    print(f"  cpu cores : {r.cpu_count}")
    print(f"  ram       : {r.ram_gb:.1f} GB")
    print(f"  disk free : {r.disk_free_gb:.1f} GB")
    print(bar)
    if r.device == "cuda":
        print("  CUDA GPU present -- train here.")
    else:
        print("  No CUDA GPU. Synthetic --data-scale smoke/local (200-2K patients, small")
        print("  models) is fine here; for --data-scale pod (20K+) or medium/large")
        print("  models, run on a pod:")
        print("    python ops/run_pipeline.py --execute -- <cmd>")
        print("    python ops/provision_cluster.py --dry-run")
    print(bar)


def main() -> None:
    p = argparse.ArgumentParser(description="Detect local/pod compute (GPU/MPS/CPU, RAM, disk).")
    p.add_argument("--path", default=".", help="where to measure free disk (default: cwd)")
    p.add_argument("--json", action="store_true", help="emit JSON instead of a report")
    args = p.parse_args()
    report = detect_hardware(args.path)
    if args.json:
        print(json.dumps(asdict(report), indent=2))
    else:
        print_report(report)


if __name__ == "__main__":
    main()
