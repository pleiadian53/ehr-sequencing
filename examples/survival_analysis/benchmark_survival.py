"""
Landmark survival benchmark: LSTM vs flat BEHRT vs hierarchical BEHRT, plus Cox and
oracle baselines, on pre-specified prediction questions.

Q(L, H): "event-free and observed after visit L, using visits 0..L only, what is
P(event at one of visits L+1..L+H)?"

    PRIMARY   Q(2, 3)  - fixed before any model comparison (A2 spec, 2026-10-30)
    secondary Q(0, 3), Q(0, 5), Q(2, 5), Q(4, 3), Q(4, 5)

Each method is scored by IPCW time-dependent AUC and Brier score at L+H (Brier skill
vs a Kaplan–Meier null) plus calibration bins. All methods share the same patient
split, landmark cohorts and outcomes. Every model is causal and forecasts H future
hazards from visits <= t (models/forecast.py). Spec:
dev/planning/discrete_time_survival_analysis/a2_causal_attention_design.md

Heavy runs belong on a pod (ops/run_pipeline.py). Locally, smoke-test only:

    python examples/survival_analysis/benchmark_survival.py --data-scale smoke \\
        --seeds 0 --epochs 2 --output-dir output/bench_smoke

Pod (A4):

    python ops/run_pipeline.py --execute -- python examples/survival_analysis/benchmark_survival.py \\
        --scenario early-event --data-scale pod --seeds 0 1 2 3 4 --output-dir output/bench_early
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import numpy as np
import torch
from torch.utils.data import DataLoader

from ehrsequencing.data.behrt_survival_dataset import BEHRTSurvivalDataset, collate_behrt_survival
from ehrsequencing.data.hierarchical_survival_dataset import (
    HierarchicalSurvivalDataset,
    collate_hierarchical_survival,
)
from ehrsequencing.evaluation.landmark_baselines import cox_risk, oracle_risk
from ehrsequencing.evaluation.landmark_metrics import landmark_cohort, landmark_metrics
from ehrsequencing.models.behrt import BEHRTConfig
from ehrsequencing.models.behrt_survival import BEHRTForSurvival, BEHRTSurvivalConfig
from ehrsequencing.models.forecast import ForecastHazardLoss, horizon_risk
from ehrsequencing.models.hierarchical_survival import (
    HierarchicalBEHRTForSurvival,
    HierarchicalSurvivalConfig,
)
from ehrsequencing.models.survival_lstm import DiscreteTimeSurvivalLSTM
from ehrsequencing.synthetic import (
    DATA_PRESETS,
    SURVIVAL_SCENARIOS,
    generate_hazard_process_sequences,
    scenario_config,
)

PRIMARY = (2, 3)
SECONDARY = [(0, 3), (0, 5), (2, 5), (4, 3), (4, 5)]
QUESTIONS = [PRIMARY] + SECONDARY
MAX_H = max(h for _, h in QUESTIONS)


def parse_args():
    p = argparse.ArgumentParser(description='Landmark survival benchmark (A2/A4).')
    p.add_argument('--scenario', default='early-event', choices=sorted(SURVIVAL_SCENARIOS))
    p.add_argument('--version', default='2.1', choices=['2.1', '2.0'])
    p.add_argument('--data-scale', default='local', choices=list(DATA_PRESETS))
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    p.add_argument('--models', nargs='+', default=['lstm', 'flat', 'hier'],
                   choices=['lstm', 'flat', 'hier'])
    p.add_argument('--weighting', default='landmark', choices=['landmark', 'patient'],
                   help='training weight per eligible landmark (default) or per patient')
    p.add_argument('--attention', default='causal', choices=['causal', 'bidirectional'],
                   help='bidirectional = look-ahead ablation for the two transformers')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr-lstm', type=float, default=1e-3)
    p.add_argument('--lr-flat', type=float, default=1e-4)
    p.add_argument('--lr-hier', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=1e-5)
    p.add_argument('--flat-max-seq', type=int, default=512,
                   help='flat BEHRT token budget (also its max_position)')
    p.add_argument('--output-dir', default='output/benchmark_survival')
    p.add_argument('--device', default='auto')
    return p.parse_args()


def pick_device(name: str) -> torch.device:
    if name != 'auto':
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def split_by_patient(n: int, seed: int, train=0.7, val=0.15):
    """Split patient indices first; landmark examples are built within each split."""
    idx = np.random.default_rng(seed).permutation(n)
    a, b = int(train * n), int((train + val) * n)
    parts = idx[:a], idx[a:b], idx[b:]
    assert not (set(parts[0]) & set(parts[1]) or set(parts[0]) & set(parts[2])
                or set(parts[1]) & set(parts[2]))
    return parts


def outcomes(seqs):
    return (np.array([s['outcome']['event_time'] for s in seqs]),
            np.array([s['outcome']['event_indicator'] for s in seqs]))


# ---------------------------------------------------------------------------
# Models: one constructor, one loader factory, one forecast call per kind
# ---------------------------------------------------------------------------

def build_model(kind: str, args, preset: dict) -> torch.nn.Module:
    causal = args.attention == 'causal'
    vocab = preset['vocab_size']
    if kind == 'hier':
        cfg = HierarchicalSurvivalConfig.small(vocab)
        cfg.max_visits, cfg.max_codes_per_visit = preset['max_visits'], preset['max_codes_per_visit']
        cfg.causal, cfg.forecast_horizon = causal, MAX_H
        return HierarchicalBEHRTForSurvival(cfg)
    if kind == 'flat':
        cfg = BEHRTSurvivalConfig(
            behrt_config=BEHRTConfig.small(vocab, max_position=args.flat_max_seq),
            hazard_hidden_dim=128, causal=causal, forecast_horizon=MAX_H)
        return BEHRTForSurvival(cfg)
    return DiscreteTimeSurvivalLSTM(vocab_size=vocab, embedding_dim=64, hidden_dim=128,
                                    forecast_horizon=MAX_H)


def make_loader(kind: str, seqs, args, preset: dict, shuffle: bool) -> DataLoader:
    if kind == 'flat':
        ds = BEHRTSurvivalDataset(seqs, vocab_size=preset['vocab_size'],
                                  max_seq_length=args.flat_max_seq)
        collate = collate_behrt_survival
    else:
        ds = HierarchicalSurvivalDataset(seqs, vocab_size=preset['vocab_size'],
                                         max_visits=preset['max_visits'],
                                         max_codes_per_visit=preset['max_codes_per_visit'])
        collate = collate_hierarchical_survival
    return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, collate_fn=collate)


def forecast(kind: str, model, batch, device) -> torch.Tensor:
    b = {k: v.to(device) for k, v in batch.items()}
    if kind == 'hier':
        return model.forecast(b['codes'], b['ages'], b['time_deltas'], b['code_mask'], b['visit_mask'])
    if kind == 'flat':
        return model.forecast(b['codes'], b['ages'], b['visit_ids'], b['attention_mask'])
    return model.forecast(b['codes'], b['code_mask'], b['visit_mask'])


def batch_loss(kind, model, batch, loss_fn, device):
    fh = forecast(kind, model, batch, device)
    return loss_fn(fh, batch['event_time'].to(device), batch['event_indicator'].to(device))


def train(kind, model, train_loader, val_loader, args, device):
    lr = {'lstm': args.lr_lstm, 'flat': args.lr_flat, 'hier': args.lr_hier}[kind]
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    loss_fn = ForecastHazardLoss(args.weighting)
    best, best_state, bad, t0 = float('inf'), None, 0, time.time()
    for epoch in range(args.epochs):
        model.train()
        for batch in train_loader:
            loss = batch_loss(kind, model, batch, loss_fn, device)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            val = np.mean([batch_loss(kind, model, b, loss_fn, device).item() for b in val_loader])
        if val < best - 1e-5:
            best, bad = val, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(f"    [{kind}] epoch {epoch + 1:3d}  val_loss={val:.4f}  best={best:.4f}")
        if bad >= args.patience:
            break
    model.load_state_dict(best_state)
    return {'best_val_loss': best, 'epochs_run': epoch + 1, 'train_seconds': time.time() - t0}


def predict_risks(kind, model, loader, device) -> dict:
    """{(L, H): (N,) risk}; NaN where the patient has no visit L."""
    model.eval()
    out = {q: [] for q in QUESTIONS}
    with torch.no_grad():
        for batch in loader:
            fh = forecast(kind, model, batch, device).cpu()
            has = batch['num_visits']
            for L, H in QUESTIONS:
                r = torch.full((fh.shape[0],), float('nan'))
                if fh.shape[1] > L:
                    r = horizon_risk(fh, L, H)
                r[has <= L] = float('nan')
                out[(L, H)].append(r.numpy())
    return {q: np.concatenate(v) for q, v in out.items()}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_seed(seed: int, args, device) -> dict:
    preset = DATA_PRESETS[args.data_scale]
    torch.manual_seed(seed)
    seqs = generate_hazard_process_sequences(
        **preset, config=scenario_config(args.scenario, seed=seed, version=args.version))
    tr_idx, va_idx, te_idx = split_by_patient(len(seqs), seed)
    train_s, val_s, test_s = ([seqs[i] for i in idx] for idx in (tr_idx, va_idx, te_idx))
    (T_tr, E_tr), (T_te, E_te) = outcomes(train_s), outcomes(test_s)

    feasibility = {}
    for L, H in QUESTIONS:
        at_risk, res, ev = landmark_cohort(T_te, E_te, L)
        feasibility[f'Q({L},{H})'] = {'test_at_risk': int(at_risk.sum()),
                                      'events_in_window': int((ev & (res <= H)).sum()),
                                      'censored_in_window': int((~ev & (res <= H)).sum())}
    print(f"  seed {seed}: train/val/test = {len(train_s)}/{len(val_s)}/{len(test_s)}; "
          f"primary: {feasibility['Q({},{})'.format(*PRIMARY)]}")

    risks, training = {}, {}
    for kind in args.models:
        model = build_model(kind, args, preset).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        loaders = [make_loader(kind, s, args, preset, shuffle=(s is train_s))
                   for s in (train_s, val_s, test_s)]
        training[kind] = {**train(kind, model, loaders[0], loaders[1], args, device),
                          'parameters': n_params}
        risks[kind] = predict_risks(kind, model, loaders[2], device)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', RuntimeWarning)
        risks['cox'] = {q: cox_risk(train_s, test_s, *q) for q in QUESTIONS}
    cox_fallbacks = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    for msg in cox_fallbacks:
        print(f"  WARNING: {msg}")
    risks['oracle'] = {q: oracle_risk(test_s, *q) for q in QUESTIONS}

    metrics = {method: {f'Q({L},{H})': landmark_metrics(r[(L, H)], T_te, E_te, T_tr, E_tr, L, H)
                        for L, H in QUESTIONS}
               for method, r in risks.items()}
    return {'seed': seed, 'feasibility': feasibility, 'training': training,
            'cox_fallbacks': cox_fallbacks, 'metrics': metrics}


def summarize(results: list[dict]) -> str:
    methods = list(results[0]['metrics'])
    lines = []
    for L, H in QUESTIONS:
        q = f'Q({L},{H})'
        tag = 'PRIMARY' if (L, H) == PRIMARY else 'secondary'
        lines += [f"\n{q}  [{tag}]  mean ± sd over seeds {[r['seed'] for r in results]}",
                  f"  {'method':8s} {'AUC':>15s} {'Brier':>17s} {'Brier skill':>17s}"]
        for m in methods:
            vals = {k: np.array([r['metrics'][m][q][k] for r in results])
                    for k in ('auc', 'brier', 'brier_skill')}
            fmt = lambda v, w: f"{v.mean():.{w}f} ± {v.std(ddof=1) if len(v) > 1 else 0:.{w}f}"
            lines.append(f"  {m:8s} {fmt(vals['auc'], 3):>15s} {fmt(vals['brier'], 4):>17s} "
                         f"{fmt(vals['brier_skill'], 3):>17s}")
    return '\n'.join(lines)


def main():
    args = parse_args()
    device = pick_device(args.device)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"scenario={args.scenario} version={args.version} scale={args.data_scale} "
          f"weighting={args.weighting} attention={args.attention} device={device}")

    results = []
    for seed in args.seeds:
        results.append(run_seed(seed, args, device))
        (out / f'seed_{seed}.json').write_text(json.dumps(results[-1], indent=2))

    summary = summarize(results)
    print(summary)
    (out / 'summary.txt').write_text(summary + '\n')
    (out / 'config.json').write_text(json.dumps(vars(args), indent=2))


if __name__ == '__main__':
    main()
