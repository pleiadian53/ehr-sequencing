"""
Two figures for the longitudinal-measurements tutorial, made with the kidney disease simulator.

The simulator draws every random number from a generator seeded by (seed, month), so runs that differ only in a
treatment policy share every injury, measurement error and death. This script runs one cohort of diabetic
patients with moderately reduced kidney function three times (usual care, SGLT2 inhibitor never, SGLT2
inhibitor from entry) and draws:

1. ``counterfactual_patient.png``: one patient's true kidney function under the three policies, with the eGFR
   values the record shows under usual care.
2. ``selection_bias.png``: the naive comparison of patients ever and never prescribed the drug under usual care,
   next to the same two groups in the run where nobody gets the drug.

Usage:
    python examples/longitudinal_measurements/sglt2_policy_figures.py --output-dir docs/images/longitudinal
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ehrsequencing.synthetic.ckd import CKDSimulatorConfig, simulate_ckd_cohort
from ehrsequencing.synthetic.ckd.population import parametric_baseline
from ehrsequencing.synthetic.ckd.simulator import CKDCohort

EGFR_CODE = '98979-8'          # LOINC: eGFR by CKD-EPI 2021
POLICIES = ('usual', 'never', 'always')
HORIZON_MONTHS = 48


def diabetic_ckd_baseline(n: int, seed: int) -> pd.DataFrame:
    """A baseline of diabetic patients with eGFR around 60 and raised albuminuria (illustrative, not NHANES)."""
    rng = np.random.default_rng(seed)
    base = parametric_baseline(n, rng)
    base['diabetes'] = True
    base['egfr'] = np.clip(rng.normal(62, 10, n), 35, 85)
    base['uacr'] = np.exp(rng.normal(5.5, 0.8, n))
    base['hba1c'] = rng.normal(8.0, 1.0, n)
    return base


def run_policies(n: int, seed: int) -> Dict[str, CKDCohort]:
    """Simulate the same baseline under each SGLT2 policy with common random numbers."""
    base = diabetic_ckd_baseline(n, seed=7)
    cohorts = {}
    for policy in POLICIES:
        cfg = CKDSimulatorConfig(n_patients=n, seed=seed)
        cfg.treatment.sglt2_policy = policy
        cohorts[policy] = simulate_ckd_cohort(cfg, baseline=base.copy())
    return cohorts


def yearly_change(monthly: pd.DataFrame, horizon: int = HORIZON_MONTHS) -> pd.Series:
    """True change in kidney function per year over the first ``horizon`` months, for patients alive that long."""
    monthly = monthly.sort_values(['patient_id', 'month'])
    first = monthly.groupby('patient_id').gfr.first()
    at_h = monthly[monthly.groupby('patient_id').cumcount() == horizon].set_index('patient_id').gfr
    return (at_h - first.reindex(at_h.index)) / (horizon / 12)


def months_to_years(months: pd.Series, origin: pd.Timestamp) -> np.ndarray:
    stamps = pd.to_datetime(months)
    return ((stamps - origin).dt.days / 365.25).to_numpy()


def plot_patient(cohorts: Dict[str, CKDCohort], output: Path) -> str:
    """Pick a patient treated 2–5 years after entry under usual care, with a large gap between policies."""
    usual = cohorts['usual'].monthly
    start = usual[usual.on_sglt2 > 0].groupby('patient_id').month.min()
    entry = usual.groupby('patient_id').month.min()
    best, best_gap = None, -np.inf
    for pid in start.index:
        lag = (pd.Period(start[pid], 'M') - pd.Period(entry[pid], 'M')).n
        paths = {p: cohorts[p].monthly[cohorts[p].monthly.patient_id == pid] for p in POLICIES}
        n = min(len(v) for v in paths.values())
        if not 24 < lag < 60 or n < 96:
            continue
        gap = float(paths['always'].gfr.iloc[n - 1] - paths['never'].gfr.iloc[n - 1])
        if gap > best_gap:
            best, best_gap = pid, gap

    origin = pd.Timestamp(entry[best])
    style = {'never': ('#b45309', '-', 2.0, 'True kidney function, never given SGLT2i'),
             'always': ('#2563eb', '-', 2.0, 'True kidney function, SGLT2i from entry'),
             'usual': ('#6b7280', '--', 1.2, 'True kidney function, usual care')}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for policy in ('never', 'always', 'usual'):
        monthly = cohorts[policy].monthly
        path = monthly[monthly.patient_id == best].sort_values('month')
        color, ls, lw, label = style[policy]
        ax.plot(months_to_years(path.month, origin), path.gfr, color=color, ls=ls, lw=lw, label=label)
    events = cohorts['usual'].events
    egfr = events[(events.patient_id == best) & (events.code == EGFR_CODE)]
    ax.scatter((pd.to_datetime(egfr.timestamp) - origin).dt.days / 365.25, egfr.value.astype(float), s=14,
               color='#111827', zorder=3, label='eGFR the record shows (usual care)')
    t_start = months_to_years(pd.Series([start[best]]), origin)[0]
    ax.axvline(t_start, color='#6b7280', lw=0.8, ls=':')
    ax.text(t_start + 0.1, ax.get_ylim()[1] * 0.97, 'usual care starts SGLT2i', fontsize=8, va='top')
    for bound in (60, 45, 30, 15):
        ax.axhline(bound, color='#e5e7eb', lw=0.8, zorder=0)
    ax.set_xlabel('Years since entering the record')
    ax.set_ylabel('mL/min/1.73 m²')
    ax.set_title('One simulated patient, three treatment policies, the same random draws', fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc='lower left')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)
    return best


def plot_selection(cohorts: Dict[str, CKDCohort], output: Path) -> Dict[str, float]:
    """Naive ever-vs-never comparison next to the same groups under the no-drug policy."""
    change = {p: yearly_change(cohorts[p].monthly) for p in POLICIES}
    ids = change['usual'].index.intersection(change['never'].index).intersection(change['always'].index)
    treated = cohorts['usual'].monthly.groupby('patient_id').on_sglt2.max().reindex(ids).astype(bool).to_numpy()
    effect = float((change['always'][ids] - change['never'][ids]).mean())
    groups = [('What the record shows\n(usual care)', change['usual'][ids]),
              ('Same two groups if\nnobody got the drug', change['never'][ids])]

    fig, ax = plt.subplots(figsize=(7, 3.6))
    width = 0.3
    for i, (_, values) in enumerate(groups):
        for offset, mask, color, label in ((-width / 2, treated, '#2563eb', 'ever prescribed SGLT2i'),
                                           (width / 2, ~treated, '#b45309', 'never prescribed')):
            v = float(values[mask].mean())
            ax.bar(i + offset, v, width, color=color, label=label if i == 0 else None)
            ax.text(i + offset, v + 0.08, f'{v:.1f}', ha='center', va='bottom', color='white', fontsize=9)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([g[0] for g in groups], fontsize=9)
    ax.set_ylabel('True eGFR change, first 4 years\n(mL/min/1.73 m² per year)', fontsize=9)
    ax.axhline(0, color='black', lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc='lower center', bbox_to_anchor=(0.5, 0.02))
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title(f'The 2-unit "benefit" is there even without the drug. True average effect: +{effect:.2f}/yr',
                 fontsize=9.5)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)
    return {'patients': len(ids), 'treated': int(treated.sum()), 'true_average_effect': effect}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-dir', default='docs/images/longitudinal')
    parser.add_argument('--n-patients', type=int, default=400)
    parser.add_argument('--seed', type=int, default=3)
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cohorts = run_policies(args.n_patients, args.seed)
    pid = plot_patient(cohorts, out / 'counterfactual_patient.png')
    summary = plot_selection(cohorts, out / 'selection_bias.png')
    print(f'patient: {pid}; {summary}')


if __name__ == '__main__':
    main()
