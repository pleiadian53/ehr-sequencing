"""
Scenario marginals and Q(L, H) feasibility for the v2 survival generator.

Measures the scenario design targets exactly as defined in
dev/planning/discrete_time_survival_analysis/a2_causal_attention_design.md §5c,
plus how many patients the landmark question Q(L, H) can use, and checks that the
observed records are chronological. Uses generator marginals only, never model results.

Usage:
    python examples/survival_analysis/scenario_marginals.py --scenario early-event
    python examples/survival_analysis/scenario_marginals.py --scenario early-event --version 2.0
"""

import argparse

import numpy as np
from lifelines import KaplanMeierFitter

from ehrsequencing.synthetic import DATA_PRESETS, generate_hazard_process_sequences, scenario_config


def marginals(seqs: list[dict], L: int, H: int) -> dict:
    T = np.array([s['outcome']['event_time'] for s in seqs])
    E = np.array([s['outcome']['event_indicator'] for s in seqs])
    km = KaplanMeierFitter().fit(T, E)
    at_risk = T > L
    events_in_window = at_risk & (E == 1) & (T <= L + H)
    censored_in_window = at_risk & (E == 0) & (T < L + H)
    visits = [s['visits'] for s in seqs]
    return {
        'events at visit 0 (%)':      100 * np.mean((E == 1) & (T == 0)),
        'KM median event time':       km.median_survival_time_,
        'event rate (%)':             100 * E.mean(),
        f'at risk after visit {L} (%)': 100 * at_risk.mean(),
        f'events in visits {L+1}-{L+H} (% of at risk)':
            100 * events_in_window.sum() / max(at_risk.sum(), 1),
        f'censored before visit {L+H} (% of at risk)':
            100 * censored_in_window.sum() / max(at_risk.sum(), 1),
        'ages go backwards (% patients)':
            100 * np.mean([any(np.diff([v['age'] for v in vs]) < 0) for vs in visits if len(vs) > 1]),
        'observed visits, median':    float(np.median([len(vs) for vs in visits])),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--scenario', default='early-event')
    p.add_argument('--version', default='2.1', choices=['2.1', '2.0'])
    p.add_argument('--data-scale', default='local', choices=list(DATA_PRESETS))
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    p.add_argument('--landmark', type=int, default=2)
    p.add_argument('--horizon', type=int, default=3)
    args = p.parse_args()

    rows = []
    for seed in args.seeds:
        cfg = scenario_config(args.scenario, seed=seed, version=args.version)
        seqs = generate_hazard_process_sequences(**DATA_PRESETS[args.data_scale], config=cfg)
        rows.append(marginals(seqs, args.landmark, args.horizon))

    n = DATA_PRESETS[args.data_scale]['num_patients']
    print(f"scenario={args.scenario}  version={args.version}  patients={n}  seeds={args.seeds}")
    for key in rows[0]:
        vals = np.array([r[key] for r in rows], dtype=float)
        print(f"  {key:45s} {vals.mean():7.2f}   ({vals.min():.2f} – {vals.max():.2f})")


if __name__ == '__main__':
    main()
