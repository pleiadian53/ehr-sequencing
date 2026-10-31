"""Remote-GPU spine for ehr-sequencing: config -> SkyPilot YAML -> launch -> fetch.

SkyPilot orchestrates; RunPod is the provider (``cloud: runpod`` in
``ops/configs/gpu_config.yaml``). Nothing here calls the RunPod API directly and
nothing here imports ``ehrsequencing`` -- this is infrastructure, decoupled from
the library. The ``sky`` CLI is only needed for live launches; dry-runs (YAML
generation + cost estimate) work with just ``pyyaml``.

Path conventions (all repo-relative, identical locally and on the pod):

* ``output/``  -- jobs write results here. On the pod it is a symlink into the
  network volume (``/runpod-volume/ehr-sequencing/output``), so results survive
  teardown; :func:`launch` rsyncs it back into the local ``output/``.
* ``data/<data_path>`` -- optional. Most ehr-sequencing workloads generate
  synthetic cohorts on the fly, so ``data_path`` is empty by default and nothing
  is linked. Set it when a job needs a staged dataset (see ``ops/stage_data.py``).

Python usage::

    from ops.gpu_runner import InfraConfig, build_skypilot_config, print_dry_run

    infra = InfraConfig.from_yaml()                      # ops/configs/gpu_config.yaml
    infra.apply_overrides(gpu="a40")
    cfg = build_skypilot_config(infra, "python examples/survival_analysis/"
                                       "benchmark_hierarchical_vs_flat.py --data-scale local")
    print_dry_run(cfg, infra)

CLI usage: ``ops/run_pipeline.py`` (one job) and ``ops/provision_cluster.py``
(long-lived workspace pod). Ported from agentic-spliceai/ops and cf-ensemble/ops.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = Path(__file__).resolve().parent / "configs"
DEFAULT_CONFIG_PATH = CONFIG_DIR / "gpu_config.yaml"
GENERATED_DIR = CONFIG_DIR / "skypilot" / "generated"  # git-ignored

JOB_PREFIX = "ehrseq"
WORKSPACE_NAME = f"{JOB_PREFIX}-workspace"

# Editable install of the ehrsequencing package. ``--no-deps`` because the NGC
# PyTorch image ships an optimized CUDA torch, and pyproject's ``torch = ^2.0``
# (plus ``numpy = ^1.24``) must not be allowed to pull a PyPI wheel over it. The
# runtime deps the package actually imports are installed explicitly from
# ``pip_packages`` in gpu_config.yaml. The build backend is poetry-core (from
# pyproject.toml), whose editable install is a plain ``.pth`` onto ``src/`` --
# so workdir re-syncs to a warm pod are picked up without reinstalling.
_PACKAGE_INSTALL = "pip install --no-deps -e ."


# --------------------------------------------------------------------------
# GPU catalog. Rates are SkyPilot's RunPod catalog for the CA-MTL-1 datacenter
# (where the default network volume lives), secure cloud, Oct 2026 snapshot.
# Indicative only -- check `sky show-gpus --cloud runpod` before relying on them.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class GpuSpec:
    accelerator: str  # SkyPilot accelerator string
    vram_gb: int
    vcpus: int
    ram_gb: int
    usd_per_hr: float
    label: str


GPU_SPECS: dict[str, GpuSpec] = {
    # Budget tier -- ample for the small BEHRT / LSTM models and 2K-20K synthetic
    # patients this repo trains. Prefer more vCPUs: synthetic cohort generation
    # and DataLoader collation run on the CPU.
    "rtx2000ada": GpuSpec("RTX2000-Ada:1", 16, 6, 31, 0.24, "NVIDIA RTX 2000 Ada 16 GB"),
    "rtxa4000": GpuSpec("RTXA4000:1", 16, 6, 35, 0.25, "NVIDIA RTX A4000 16 GB"),
    "rtxa4500": GpuSpec("RTXA4500:1", 20, 7, 30, 0.25, "NVIDIA RTX A4500 20 GB"),
    "rtxa5000": GpuSpec("RTXA5000:1", 24, 3, 25, 0.27, "NVIDIA RTX A5000 24 GB"),
    "rtx4000ada": GpuSpec("RTX4000-Ada:1", 20, 8, 47, 0.28, "NVIDIA RTX 4000 Ada 20 GB"),
    # Mid tier -- larger models / sweeps.
    "l4": GpuSpec("L4:1", 24, 8, 45, 0.59, "NVIDIA L4 24 GB"),
    "a40": GpuSpec("A40:1", 48, 9, 48, 0.59, "NVIDIA A40 48 GB"),
    "rtx4090": GpuSpec("RTX4090:1", 24, 5, 29, 0.89, "NVIDIA RTX 4090 24 GB"),
    "rtx5090": GpuSpec("RTX5090:1", 32, 6, 46, 1.19, "NVIDIA RTX 5090 32 GB"),
    # High tier -- rarely needed here.
    "a100": GpuSpec("A100-80GB:1", 80, 8, 117, 1.79, "NVIDIA A100 80 GB"),
    "h100": GpuSpec("H100:1", 80, 16, 176, 2.89, "NVIDIA H100 80 GB"),
}


# --------------------------------------------------------------------------
# Infra configuration
# --------------------------------------------------------------------------


@dataclass
class InfraConfig:
    """Infrastructure settings (see ``configs/gpu_config.yaml`` for docs)."""

    gpu: str = "rtx4000ada"
    cloud: str = "runpod"
    docker_image: str = "nvcr.io/nvidia/pytorch:25.02-py3"
    use_volume: bool = True
    volume_name: str = "AI lab extension"
    volume_mount: str = "/runpod-volume"
    volume_namespace: str = "ehr-sequencing"
    data_prefix: str = "data"
    data_path: str = ""
    output_dir: str = "output"
    pip_packages: list[str] = field(default_factory=list)
    extra_setup: str = ""
    envs: dict[str, str] = field(default_factory=dict)

    # ---- construction ---------------------------------------------------

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_CONFIG_PATH) -> "InfraConfig":
        path = Path(path)
        if not path.exists():
            logger.warning("config not found: %s -- using built-in defaults", path)
            return cls()
        data = yaml.safe_load(path.read_text()) or {}
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            logger.warning("ignoring unknown keys in %s: %s", path, ", ".join(unknown))
        cfg = cls(**{k: v for k, v in data.items() if k in known and v is not None})
        cfg._validate()
        return cfg

    def apply_overrides(self, **kwargs: Any) -> None:
        """Apply non-None CLI overrides in place."""
        for key, value in kwargs.items():
            if value is None:
                continue
            if not hasattr(self, key):
                raise AttributeError(f"unknown InfraConfig field: {key!r}")
            setattr(self, key, value)
        self._validate()

    def _validate(self) -> None:
        if self.gpu not in GPU_SPECS:
            raise ValueError(f"unknown gpu {self.gpu!r}; choices: {', '.join(GPU_SPECS)}")

    # ---- derived --------------------------------------------------------

    @property
    def spec(self) -> GpuSpec:
        return GPU_SPECS[self.gpu]

    @property
    def image_id(self) -> str:
        img = self.docker_image
        return img if img.startswith("docker:") else f"docker:{img}"

    @property
    def remote_root(self) -> str:
        """Project namespace on the shared volume (avoids sibling-project collisions)."""
        return f"{self.volume_mount}/{self.volume_namespace}"

    @property
    def output_remote(self) -> str:
        """Where results physically live on the pod (rsync source for fetch)."""
        if self.use_volume:
            return f"{self.remote_root}/{self.output_dir}"
        return f"~/sky_workdir/{self.output_dir}"

    @property
    def local_data_dir(self) -> str | None:
        """Repo-relative dataset dir, or None when no dataset is linked."""
        return f"{self.data_prefix}/{self.data_path}" if self.data_path else None

    @property
    def volume_data_dir(self) -> str | None:
        if not self.data_path:
            return None
        return f"{self.remote_root}/{self.data_prefix}/{self.data_path}"


# --------------------------------------------------------------------------
# SkyPilot config assembly
# --------------------------------------------------------------------------


def build_setup_lines(infra: InfraConfig) -> list[str]:
    """The SkyPilot ``setup`` block (runs once per launch, before ``run``)."""
    lines = [
        "set -e",
        # Some RunPod hosts (seen repeatedly in CA-MTL-1) come up with a dead
        # Docker embedded resolver; repair DNS only if pypi is unresolvable.
        'getent hosts pypi.org >/dev/null 2>&1 || '
        'printf "nameserver 8.8.8.8\\nnameserver 1.1.1.1\\n" > /etc/resolv.conf',
        # NGC images pin packages via PIP_CONSTRAINT; we never touch torch, so
        # lift it so lifelines & co. can resolve. The pod is disposable, so also
        # allow pip to write into the (possibly externally-managed) system env.
        "unset PIP_CONSTRAINT 2>/dev/null || true",
        "export PIP_BREAK_SYSTEM_PACKAGES=1",
    ]
    if infra.use_volume:
        cache = f"{infra.remote_root}/pip-cache"
        lines += [f"export PIP_CACHE_DIR={cache}", 'mkdir -p "$PIP_CACHE_DIR"']
    lines.append(_PACKAGE_INSTALL)
    if infra.pip_packages:
        lines.append("pip install " + " ".join(shlex.quote(p) for p in infra.pip_packages))
    if infra.extra_setup:
        lines.append(infra.extra_setup.strip())
    lines.append('python -c "import torch, ehrsequencing; '
                 'print(\'[ehrseq-ops] torch\', torch.__version__, '
                 '\'cuda\', torch.cuda.is_available())"')
    return lines


def _workspace_lines(infra: InfraConfig) -> list[str]:
    """Run-block preamble: make ``output/`` (and optionally ``data/<path>``) point at
    the volume so the same repo-relative paths work locally and on the pod."""
    out = infra.output_dir
    lines = ["set -e"]
    if infra.use_volume:
        lines += [
            f"mkdir -p {infra.output_remote}",
            # A real dir here would make `ln -sfn` nest the link inside it.
            f'if [ -e {out} ] && [ ! -L {out} ]; then mv {out} "{out}.local.$(date +%s)"; fi',
            f"ln -sfn {infra.output_remote} {out}",
        ]
    else:
        lines.append(f"mkdir -p {out}")

    if infra.local_data_dir:
        data_local = infra.local_data_dir
        src = infra.volume_data_dir if infra.use_volume else f"/workspace/{data_local}"
        lines += [
            # The local data/ may be a symlink, which workdir sync copies as a
            # dangling link on the pod.
            f"[ -L {infra.data_prefix} ] && rm -f {infra.data_prefix} || true",
            f"mkdir -p {Path(data_local).parent}",
            f'if [ -d {data_local} ] && [ ! -L {data_local} ]; then rm -rf {data_local}; fi',
            f"ln -sfn {src} {data_local}",
            f"[ -n \"$(ls -A {data_local}/ 2>/dev/null)\" ] || "
            f"echo '[ehrseq-ops] WARNING: {data_local}/ is empty -- stage it with ops/stage_data.py'",
        ]
    lines.append("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true")
    return lines


def _derive_job_name(run_command: str) -> str:
    """'python path/to/01_train_x.py ...' -> 'ehrseq-train-x'."""
    try:
        tokens = shlex.split(run_command)
    except ValueError:
        tokens = run_command.split()
    for tok in tokens:
        if tok.endswith(".py"):
            stem = re.sub(r"^\d+_?", "", Path(tok).stem) or Path(tok).stem
            slug = re.sub(r"[^a-zA-Z0-9]+", "-", stem).strip("-").lower()
            return f"{JOB_PREFIX}-{slug}"
    return f"{JOB_PREFIX}-job"


def build_skypilot_config(
    infra: InfraConfig, run_command: str, job_name: str | None = None
) -> dict[str, Any]:
    """Assemble a SkyPilot task (dict ready for YAML) for one command."""
    job_name = job_name or _derive_job_name(run_command)

    run_lines = _workspace_lines(infra) + [
        "",
        run_command,
        "",
        'echo "=================================================="',
        f'echo "[ehrseq-ops] job {job_name} done. Results in {infra.output_remote}"',
        'echo "=================================================="',
    ]

    config: dict[str, Any] = {
        "name": job_name,
        "workdir": str(PROJECT_ROOT),
        "resources": {
            "accelerators": infra.spec.accelerator,
            "cloud": infra.cloud,
            "image_id": infra.image_id,
        },
        "envs": {"PYTHONUNBUFFERED": "1", **{k: str(v) for k, v in infra.envs.items()}},
        "setup": "\n".join(build_setup_lines(infra)) + "\n",
        "run": "\n".join(run_lines) + "\n",
    }
    if infra.use_volume:
        config["volumes"] = {infra.volume_mount: infra.volume_name}
    elif infra.local_data_dir:
        # No volume: upload the dataset with the launch (slow for big data).
        config["file_mounts"] = {
            f"/workspace/{infra.local_data_dir}": str(PROJECT_ROOT / infra.local_data_dir)
        }
    return config


def keepalive_config(infra: InfraConfig, name: str = WORKSPACE_NAME) -> dict[str, Any]:
    """A task that just sets up the env + workspace links and leaves the pod up."""
    return build_skypilot_config(
        infra, f'echo "[ehrseq-ops] workspace ready -- ssh {name}; cd ~/sky_workdir"',
        job_name=name,
    )


# --------------------------------------------------------------------------
# YAML I/O
# --------------------------------------------------------------------------


class _BlockDumper(yaml.SafeDumper):
    """Render multi-line strings (setup/run scripts) as literal ``|`` blocks."""


_BlockDumper.add_representer(
    str,
    lambda d, s: d.represent_scalar("tag:yaml.org,2002:str", s, style="|" if "\n" in s else None),
)


def dump_yaml(config: dict[str, Any]) -> str:
    return yaml.dump(config, Dumper=_BlockDumper, sort_keys=False, width=1000)


def write_generated(config: dict[str, Any], name: str | None = None) -> Path:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    path = GENERATED_DIR / f"{name or config['name']}.yaml"
    path.write_text(dump_yaml(config))
    return path


# --------------------------------------------------------------------------
# Dry-run (no cloud calls, no SkyPilot needed)
# --------------------------------------------------------------------------


def estimate_cost(infra: InfraConfig, hours: float = 1.0) -> float:
    return infra.spec.usd_per_hr * hours


def print_dry_run(
    config: dict[str, Any], infra: InfraConfig, output_local: str | Path | None = None
) -> Path:
    """Print the generated YAML + cost + the commands a real run would issue."""
    name = config["name"]
    path = write_generated(config)
    output_local = Path(output_local or PROJECT_ROOT / infra.output_dir)
    s = infra.spec
    bar = "=" * 70
    print(bar)
    print(f"[ehrseq-ops] DRY RUN -- '{name}' (nothing launched, no cost)")
    print(bar)
    print(dump_yaml(config).rstrip())
    print(bar)
    print(f"GPU            : {infra.gpu} -- {s.label}, {s.vcpus} vCPU, {s.ram_gb} GB RAM")
    print(f"Est. cost      : ~${s.usd_per_hr:.2f}/hr (indicative)")
    print(f"Volume         : {infra.volume_name!r} -> {infra.remote_root}"
          if infra.use_volume else "Volume         : none (outputs die with the pod)")
    print(f"Generated YAML : {path}")
    print(f"Results        : {infra.output_remote}/ -> {output_local}/")
    print(bar)
    print("A real run would do:")
    print(f"  sky launch {path} -y -c {name}")
    print(f"  rsync -Pavz -u {name}:{infra.output_remote}/ {output_local}/")
    print(f"  sky down {name} -y        # unless kept alive")
    print("Re-run with --execute to launch.")
    print(bar)
    return path


# --------------------------------------------------------------------------
# Live launch (requires the `sky` CLI)
# --------------------------------------------------------------------------


def sky_bin() -> str:
    """Path to the SkyPilot CLI: $SKY_BIN, else `sky` on PATH.

    SkyPilot need not live in the ehrsequencing env -- point SKY_BIN at any
    env's binary, e.g. ``export SKY_BIN=~/miniforge3/envs/cfensemble/bin/sky``.
    """
    explicit = os.environ.get("SKY_BIN")
    if explicit:
        return os.path.expanduser(explicit)
    found = shutil.which("sky")
    if not found:
        raise RuntimeError(
            "SkyPilot CLI not found. Either install it into this env\n"
            "    pip install 'skypilot[runpod]' && sky check runpod\n"
            "or point at an existing one:\n"
            "    export SKY_BIN=~/miniforge3/envs/<env-with-sky>/bin/sky"
        )
    return found


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    print(f"[ehrseq-ops] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=check)


def list_clusters() -> list[tuple[str, str]]:
    """(name, status) for every cluster in `sky status` (UP / INIT / STOPPED ...)."""
    out = subprocess.run([sky_bin(), "status"], capture_output=True, text=True,
                         check=False).stdout
    clusters = []
    for line in out.splitlines():
        cols = line.split()
        if not cols or cols[0] == "NAME":
            continue
        status = next((c for c in cols[1:] if c in ("UP", "INIT", "STOPPED")), None)
        if status:
            clusters.append((cols[0], status))
    return clusters


def cluster_is_up(name: str) -> bool:
    """True if the cluster exists and is billing (UP or INIT)."""
    return any(n == name and st in ("UP", "INIT") for n, st in list_clusters())


# `sky logs --status` exit codes (sky.exceptions.JobExitCode)
JOB_SUCCEEDED, JOB_FAILED, JOB_NOT_FINISHED, JOB_NOT_FOUND, JOB_CANCELLED = 0, 100, 101, 102, 103
_JOB_DONE = {JOB_SUCCEEDED, JOB_FAILED, JOB_NOT_FOUND, JOB_CANCELLED}


def wait_for_job(sky: str, name: str, poll_seconds: float = 30.0,
                 max_unknown: int = 5) -> int | None:
    """Follow the latest job's logs until it finishes; return its JobExitCode.

    The log stream (``sky logs``) can drop while the job keeps running on the
    pod, so its exit code is never trusted: after each disconnect the job's
    real status is queried with ``sky logs --status`` and the stream is
    re-attached if the job is still running. Returns ``None`` if the status
    cannot be determined after ``max_unknown`` consecutive tries; the caller
    must then keep the pod rather than kill a job that may still be running.
    """
    unknown = 0
    while True:
        subprocess.run([sky, "logs", name], check=False)
        rc = subprocess.run([sky, "logs", "--status", name], check=False,
                            capture_output=True).returncode
        if rc in _JOB_DONE:
            return rc
        if rc == JOB_NOT_FINISHED:
            unknown = 0
            print(f"[ehrseq-ops] log stream ended but the job is still running; re-attaching",
                  flush=True)
        else:
            unknown += 1
            if unknown >= max_unknown:
                return None
            print(f"[ehrseq-ops] could not query job status (rc={rc}); retrying", flush=True)
        time.sleep(poll_seconds)


def launch(
    config: dict[str, Any],
    infra: InfraConfig,
    output_local: str | Path | None = None,
    cluster: str | None = None,
    teardown: bool = True,
) -> None:
    """Launch on a pod, wait for the job, rsync ``output/`` back, then tear down.

    The cluster gets a deterministic name (``-c``) so rsync/teardown targets are
    unambiguous. The job is submitted detached (``--detach-run``) and awaited with
    :func:`wait_for_job`, so a dropped log stream never counts as a job failure.
    Results are fetched whether the job succeeded or failed (partial results
    survive). Teardown runs in ``finally`` so a failed job never leaves a pod
    billing -- except when the fetch fails or the job's status is unknown, in
    which case the pod is kept so nothing is lost.
    """
    sky = sky_bin()
    missing = [src for src in config.get("file_mounts", {}).values() if not Path(src).exists()]
    if missing:
        raise RuntimeError(f"file_mounts source(s) not found locally: {', '.join(missing)}")
    name = cluster or config["name"]
    output_local = Path(output_local or PROJECT_ROOT / infra.output_dir)
    output_local.mkdir(parents=True, exist_ok=True)
    yaml_path = write_generated(config)
    s = infra.spec

    launched = keep_pod = False
    t0 = time.time()
    try:
        try:
            # Provisioning and setup run synchronously; only the run step is detached.
            _run([sky, "launch", str(yaml_path), "-y", "-c", name, "--detach-run"])
            launched = True
        except subprocess.CalledProcessError as e:
            launched = cluster_is_up(name)
            raise RuntimeError(f"provisioning or setup failed on cluster '{name}'. "
                               f"Inspect: sky logs --provision {name}") from e
        job_rc = wait_for_job(sky, name)
        if job_rc is None:
            keep_pod = True
            raise RuntimeError(
                f"could not determine the job's status; pod '{name}' kept alive. Check:\n"
                f"    sky logs --status {name}; sky logs {name}\n"
                f"then fetch with rsync and: sky down {name} -y")
        # -u: never let a stale pod overwrite newer local results.
        try:
            _run(["rsync", "-Pavz", "-u", f"{name}:{infra.output_remote}/", f"{output_local}/"])
        except subprocess.CalledProcessError as e:
            keep_pod = True
            raise RuntimeError(
                f"fetch failed; pod '{name}' kept alive so results are not lost. Retry:\n"
                f"    rsync -Pavz -u {name}:{infra.output_remote}/ {output_local}/\n"
                f"then: sky down {name} -y"
            ) from e
        print(f"[ehrseq-ops] results -> {output_local}/")
        if job_rc != JOB_SUCCEEDED:
            raise RuntimeError(f"job on cluster '{name}' ended with status code {job_rc} "
                               f"(100 failed, 102 not found, 103 cancelled); partial results "
                               f"fetched. Logs: sky logs {name}")
    finally:
        hours = (time.time() - t0) / 3600
        if not launched:
            print(f"[ehrseq-ops] cluster '{name}' was NOT provisioned; nothing to tear down.")
        elif teardown and not keep_pod:
            subprocess.run([sky, "down", name, "-y"], check=False)
            print(f"[ehrseq-ops] torn down '{name}'")
        else:
            print(f"[ehrseq-ops] pod '{name}' left running (ssh {name}). "
                  f"Reuse: --cluster {name}   Tear down: sky down {name} -y")
        print(f"[ehrseq-ops] wall time {hours * 60:.1f} min, "
              f"~${s.usd_per_hr * hours:.2f} at ${s.usd_per_hr:.2f}/hr")


def provision(config: dict[str, Any], name: str = WORKSPACE_NAME) -> None:  # pragma: no cover
    """Bring up a long-lived cluster (no fetch, no teardown)."""
    sky = sky_bin()
    yaml_path = write_generated(config, name)
    _run([sky, "launch", str(yaml_path), "-y", "-c", name])
    print(f"[ehrseq-ops] cluster '{name}' is up.  ssh {name}  (repo at ~/sky_workdir)")
    print(f"[ehrseq-ops] run jobs on it: python ops/run_pipeline.py --execute --cluster {name} -- <cmd>")
    print(f"[ehrseq-ops] tear down:      python ops/provision_cluster.py --down {name}")


def status() -> None:  # pragma: no cover
    _run([sky_bin(), "status", "--refresh"], check=False)


def down(name: str) -> None:  # pragma: no cover
    _run([sky_bin(), "down", name, "-y"])


def down_all() -> None:  # pragma: no cover
    _run([sky_bin(), "down", "--all", "-y"])
