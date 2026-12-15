# Survival Analysis Examples

This directory contains training scripts and documentation for discrete-time survival analysis on EHR sequences.

## Directory Structure

```
survival_analysis/
├── README.md                      # This file
├── train_lstm_demo.py             # Educational demo (small datasets, notebooks)
├── train_lstm.py                  # Production training script (full-scale)
├── synthea_landmark_forecast.py   # Forecast a first diagnosis on Synthea records, next to two simpler models
└── docs/
    └── runpods_training_guide.md  # Guide for cloud GPU training
```

## Scripts

### `train_lstm_demo.py`

**Purpose**: Educational demonstration script for learning and quick testing

**Use cases**:
- Understanding the training pipeline
- Notebook demonstrations
- Quick prototyping and debugging
- Local testing on CPU/MPS

**Characteristics**:
- Small dataset (100-200 patients)
- Fixed epochs (no early stopping needed)
- Minimal configuration
- Fast iteration (< 10 minutes)

**Example usage**:
```bash
python examples/survival_analysis/train_lstm_demo.py \
    --data-dir ~/work/loinc-predictor/data/synthea/all_cohorts/ \
    --outcome synthetic \
    --epochs 50 \
    --batch-size 32
```

**Expected performance**: C-index 0.50-0.60 (limited by small dataset)

---

### `train_lstm.py`

**Purpose**: Production-ready training script with proper safeguards

**Use cases**:
- Full-scale training (1000+ patients)
- Production model development
- Hyperparameter optimization
- Both local (large datasets) and cloud GPU training

**Key features**:
- Early stopping to prevent overfitting
- Learning rate scheduling
- Gradient clipping for stability
- Configurable batch sizes and hyperparameters
- Comprehensive logging and checkpointing
- Training history export

**Example usage**:
```bash
# Local with medium dataset
python examples/survival_analysis/train_lstm.py \
    --data-dir ~/work/loinc-predictor/data/synthea/large_cohort_1000/ \
    --outcome synthetic \
    --epochs 100 \
    --batch-size 32 \
    --early-stopping-patience 10

# Cloud GPU (RunPods, Vast.ai, etc.) with large dataset
python examples/survival_analysis/train_lstm.py \
    --data-dir /workspace/loinc-predictor/data/synthea/large_cohort_1000/ \
    --outcome synthetic \
    --epochs 100 \
    --batch-size 64 \
    --early-stopping-patience 10 \
    --output-dir checkpoints_large
```

**Expected performance**: C-index 0.65-0.75 (with 1000+ patients)

---

### `synthea_landmark_forecast.py`

**Purpose**: The shortest complete path from Synthea tables to a scored forecast on records with real dates.

**The question**: an adult of 40 or older has no ischemic heart disease on record on a given date. Will a first diagnosis, or a first heart attack, follow within three years? The question is asked on six dates a year apart, and on each date the model sees only what was recorded before it. Training, validation and test sets hold different patients.

**What it compares**: the LSTM next to a logistic regression on age and sex, and a logistic regression that also sees which codes occur in the history but not their order. Each is scored by test AUC with a 95% range from resampling test patients, and by average precision.

**Example usage**:
```bash
python examples/survival_analysis/synthea_landmark_forecast.py \
    --data-dir ~/work/loinc-predictor/data/synthea/all_cohorts/ \
    --output-dir output/synthea_landmark_forecast
```

With about 1,000 Synthea patients, each test set holds only some 20 patients who develop the disease, so the ranges are wide. Several seeds or a larger cohort belong on the pod.

---

## Documentation

### `docs/runpods_training_guide.md`

Comprehensive guide covering:
- Problem analysis and troubleshooting
- RunPods setup and configuration
- Hyperparameter recommendations
- Expected performance metrics
- Cost estimation
- Common issues and solutions

**Read this if**:
- You're training on cloud GPUs for the first time
- Your model is overfitting or underfitting
- You want to optimize training performance
- You need to understand C-index and survival metrics

---

## Related Resources

### Notebooks
- `notebooks/02_survival_analysis/01_discrete_time_survival_lstm.ipynb` - Interactive tutorial with explanations and theory

### Source Code
- `src/ehrsequencing/models/survival_lstm.py` - Model implementations
- `src/ehrsequencing/models/losses.py` - Loss functions and C-index computation
- `src/ehrsequencing/synthetic/survival.py` - Synthetic data generation

---

## Quick Start

### 1. Local Testing (Small Dataset)

```bash
# Test on your local machine
python examples/survival_analysis/train_lstm_basic.py \
    --data-dir ~/work/loinc-predictor/data/synthea/all_cohorts/ \
    --outcome synthetic \
    --epochs 20 \
    --batch-size 16
```

### 2. Cloud GPU Training (Large Dataset)

```bash
# On RunPods A40 GPU
cd /workspace/ehr-sequencing
mamba activate ehrsequencing
tmux new -s training

python examples/survival_analysis/train_lstm_runpods.py \
    --data-dir /workspace/loinc-predictor/data/synthea/large_cohort_1000/ \
    --outcome synthetic \
    --epochs 100 \
    --batch-size 64 \
    --early-stopping-patience 10
```

---

## Performance Expectations

| Dataset Size | Script | C-index | Training Time | Hardware |
|--------------|--------|---------|---------------|----------|
| 100 patients | `train_lstm_basic.py` | 0.50-0.55 | 5-10 min | CPU/MPS |
| 200 patients | `train_lstm_basic.py` | 0.55-0.60 | 10-15 min | MPS/Small GPU |
| 1000 patients | `train_lstm_runpods.py` | 0.65-0.75 | 1-2 hours | A40/RTX 4090 |

---

## Troubleshooting

### Issue: Poor C-index (< 0.55)

**Possible causes**:
- Dataset too small (< 500 patients)
- Model too simple or too complex
- Synthetic outcomes are random

**Solutions**:
- Use larger dataset
- Check synthetic outcome quality
- Adjust model hyperparameters

See `docs/runpods_training_guide.md` for detailed troubleshooting.

### Issue: Overfitting

**Symptoms**: Train loss decreasing, val loss increasing

**Solutions**:
- Use `train_lstm_runpods.py` with early stopping
- Increase dropout: `--dropout 0.5`
- Increase weight decay: `--weight-decay 0.001`
- Use more data

### Issue: Out of Memory

**Solutions**:
- Reduce batch size: `--batch-size 16`
- Reduce model size: `--embedding-dim 64 --hidden-dim 128`
- Use gradient checkpointing (advanced)

---

## Contributing

When adding new survival analysis examples:

1. **Scripts** go in `examples/survival_analysis/`
2. **Documentation** goes in `examples/survival_analysis/docs/`
3. **Notebooks** go in `notebooks/02_survival_analysis/`
4. **Theory docs** go in `dev/explainer/discrete_time_survival_analysis/`

This maintains consistency with the project structure.

---

## Citation

If you use these scripts in your research, please cite:

```bibtex
@software{ehr_sequencing_survival,
  title = {EHR Sequencing: Discrete-Time Survival Analysis},
  author = {Your Name},
  year = {2026},
  url = {https://github.com/pleiadian53/ehr-sequencing}
}
```
