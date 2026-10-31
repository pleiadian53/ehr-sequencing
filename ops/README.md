# ops/ — remote GPU runs (SkyPilot + RunPod)

Run any ehr-sequencing script on a rented GPU with one command: provision a
RunPod pod via [SkyPilot](https://skypilot.co/), sync the repo, install
`ehrsequencing`, run the command, rsync `output/` back, tear the pod down.

This is infrastructure, not model code. Nothing in `ops/` imports
`ehrsequencing`, and the library never imports `ops/`. Ported from
`agentic-spliceai/ops` (layout, `--local-only`) and `cf-ensemble/ops` (lean
runner, safe fetch/teardown).

```
compute_check ──▶ run_pipeline (dry-run) ──▶ run_pipeline --execute ──▶ output/
                         └── or: provision_cluster ──▶ ssh / run_pipeline --cluster ──▶ --down
```

## When you need it

Most work here is small: BEHRT / LSTM survival models on synthetic cohorts
of 200–20K patients. `--data-scale smoke` and `local` (≤2K patients, small
models) run fine on the laptop (MPS/CPU). Use a pod for `--data-scale pod`
(20K+), medium/large models, seed sweeps, or anything that runs for hours.

```bash
python ops/compute_check.py        # device, VRAM, RAM, disk, plus a verdict
```

## Prerequisites (one-time)

1. **SkyPilot with RunPod enabled.** It does not need to live in the
   `ehrsequencing` env, because `ops/` only needs `pyyaml` and the `sky` CLI:
   ```bash
   pip install "skypilot[runpod]" && sky check runpod
   # or reuse another env's install:
   export SKY_BIN=~/miniforge3/envs/cfensemble/bin/sky
   ```
2. **A RunPod network volume**, named in
   [`configs/gpu_config.yaml`](configs/gpu_config.yaml). The default is the shared
   `"AI lab extension"` volume (CA-MTL-1), which sibling projects also use. Its
   contents for this repo are namespaced under `/runpod-volume/ehr-sequencing/`.
   No volume? Pass `--no-volume` (outputs then live only on the pod until fetched).

Dry runs need neither of these.

## Run one job

Everything after `--` is the command, run from the repo root on the pod.
**Dry-run is the default**: it prints the generated SkyPilot YAML and a cost
estimate, and makes no cloud calls.

```bash
# 1. Smoke-test locally first (no pod, no cost)
python ops/run_pipeline.py --local-only -- \
    python examples/survival_analysis/benchmark_hierarchical_vs_flat.py \
    --data-scale smoke --epochs 2 --output-dir output/bench_smoke

# 2. Inspect what would launch (prints the SkyPilot YAML + cost)
python ops/run_pipeline.py -- \
    python examples/survival_analysis/benchmark_hierarchical_vs_flat.py \
    --data-scale local --epochs 30 --output-dir output/bench_hier_vs_flat_local

# 3. Launch: fresh pod, run, rsync output/ back, tear down
python ops/run_pipeline.py --execute -- \
    python examples/survival_analysis/benchmark_hierarchical_vs_flat.py \
    --data-scale local --epochs 30 --output-dir output/bench_hier_vs_flat_local
cat output/bench_hier_vs_flat_local/benchmark_results.json

# Bigger run on a bigger card, keep the pod for follow-ups
python ops/run_pipeline.py --execute --gpu a40 --no-teardown -- \
    python examples/survival_analysis/benchmark_hierarchical_vs_flat.py \
    --data-scale pod --model-size medium --output-dir output/bench_hier_vs_flat_pod
```

**Write results under `output/`.** On the pod, `output/` is a symlink into the
volume (`/runpod-volume/ehr-sequencing/output`), so results survive teardown.
`--execute` rsyncs that tree into the local `output/` (git-ignored) with
`rsync -u`, so newer local files are never overwritten. The same
`--output-dir output/<run>` works in all three modes (local, dry-run, pod).

The command is joined into the pod's bash script verbatim, so quoted shell
syntax works: `-- 'python a.py && python b.py'`.

## Warm workspace pod (iterative work)

```bash
python ops/provision_cluster.py               # preview (dry run is the default)
python ops/provision_cluster.py --execute     # PROVISIONS FOR REAL (rtx4000ada default)
ssh ehrseq-workspace                          # repo at ~/sky_workdir, package installed

# Send jobs to it. With --cluster the pod is KEPT unless you pass --teardown.
python ops/run_pipeline.py --execute --cluster ehrseq-workspace -- \
    python examples/survival_analysis/benchmark_hierarchical_vs_flat.py \
    --data-scale local --seed 7 --output-dir output/bench_seed7

python ops/provision_cluster.py --status
python ops/provision_cluster.py --down        # ehrseq-workspace (or --down NAME / --down-all)
```

Each `--execute` re-syncs the working tree and re-runs setup. This is quick on a
warm pod with the volume's pip cache, and the editable install picks up code
changes. **Tear pods down when done**: they bill whether or not they're busy.

## Data (optional)

You don't need to stage anything for the survival benchmarks: they generate
synthetic cohorts on the fly (`--data-scale smoke|local|pod`). For real data
(e.g. Synthea exports under `data/`) or a pretrained checkpoint, stage it once
to the volume of a running pod. It persists across pods:

```bash
python ops/stage_data.py --dry-run data/synthea/v1
python ops/stage_data.py data/synthea/v1             # auto-detects the single UP cluster
python ops/run_pipeline.py --execute --data-path synthea/v1 -- <cmd>   # links data/synthea/v1
```

With `--no-volume`, `--data-path` uploads `data/<path>` with each launch instead.

## Configuration

Defaults live in [`configs/gpu_config.yaml`](configs/gpu_config.yaml). CLI flags
override them.

| Field | Default | Notes |
|---|---|---|
| `gpu` | `rtx4000ada` | key in `GPU_SPECS` ([`gpu_runner.py`](gpu_runner.py)); `--gpu` |
| `use_volume` / `volume_name` | `true` / `"AI lab extension"` | `--no-volume` to run in any datacenter |
| `volume_namespace` | `ehr-sequencing` | per-project dir on the shared volume |
| `data_path` | `""` (none) | dataset to link as `data/<path>`; `--data-path` |
| `output_dir` | `output` | repo-relative results dir (pod symlink → volume) |
| `pip_packages` | runtime deps minus torch | installed after `pip install --no-deps -e .` |
| `extra_setup` | `""` | e.g. `pip install gensim umap-learn`; `--extra-setup` |

**Install on the pod.** The image is NGC PyTorch (CUDA torch, Python 3.12).
`ehrsequencing` is installed with `pip install --no-deps -e .`, so pyproject's
`torch`/`numpy` pins can never replace the image's CUDA build. The deps it
actually imports (pandas, scikit-learn, lifelines, …) come from `pip_packages`.
Optional extras (gensim for Word2Vec embeddings, umap-learn, plotly) are left
out. Add them through `extra_setup` when a job needs them.

### GPUs (RunPod CA-MTL-1, secure cloud; indicative)

| Key | GPU | VRAM | vCPU / RAM | ~$/hr |
|---|---|---|---|---|
| `rtx2000ada` | RTX 2000 Ada | 16 GB | 6 / 31 GB | 0.24 |
| `rtxa4000` | RTX A4000 | 16 GB | 6 / 35 GB | 0.25 |
| `rtxa4500` | RTX A4500 | 20 GB | 7 / 30 GB | 0.25 |
| `rtxa5000` | RTX A5000 | 24 GB | 3 / 25 GB | 0.27 |
| **`rtx4000ada`** | RTX 4000 Ada (default) | 20 GB | 8 / 47 GB | 0.28 |
| `l4` | L4 | 24 GB | 8 / 45 GB | 0.59 |
| `a40` | A40 | 48 GB | 9 / 48 GB | 0.59 |
| `rtx4090` | RTX 4090 | 24 GB | 5 / 29 GB | 0.89 |
| `rtx5090` | RTX 5090 | 32 GB | 6 / 46 GB | 1.19 |
| `a100` | A100 80 GB | 80 GB | 8 / 117 GB | 1.79 |
| `h100` | H100 | 80 GB | 16 / 176 GB | 2.89 |

Prices are from SkyPilot's RunPod catalog. Check `sky show-gpus --cloud runpod`
before launching anything expensive. The default favours vCPUs/RAM over raw
VRAM, because synthetic generation and batch collation run on the CPU.

## Files

| File | Purpose |
|---|---|
| `gpu_runner.py` | Python API: `InfraConfig`, `GPU_SPECS`, `build_skypilot_config`, `print_dry_run`, `launch`, `provision`, `status`/`down` |
| `run_pipeline.py` | One job: dry-run (default) / `--execute` / `--local-only`; `--cluster`, `--no-teardown` |
| `provision_cluster.py` | Long-lived workspace pod; dry-run (default) / `--execute`, `--status`, `--down [NAME]`, `--down-all` |
| `stage_data.py` | rsync local paths to a running pod's volume and symlink them into the workdir |
| `compute_check.py` | Local/pod hardware report (`--json`) |
| `configs/gpu_config.yaml` | Infra defaults |
| `configs/skypilot/generated/` | Generated SkyPilot task YAMLs (git-ignored) |

The manual, dashboard-driven RunPod workflow in `runpods/` still works. `ops/`
is the programmatic path: no hand-written pod setup, and every launch is
reproducible from `gpu_config.yaml`.
