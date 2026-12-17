"""
Does the kidney disease simulator behave like real patients? Checks against published and NHANES figures.

A simulated dataset earns trust only where it can be compared with reality. The simulator's patients start as
copies of NHANES participants, so the baseline matches the US population by construction; every check here
looks at what the simulator adds on top, the passage of time, which nothing in the baseline fixes:

1. **Aging.** Adults aged 40–59 are simulated forward. At the end of follow-up, the survivors' kidney function
   is compared with NHANES adults of the ages they have reached. If decline is too slow or too fast, the older
   ages come out too healthy or too sick.
2. **Slopes.** The yearly change of eGFR as a clinic would measure it (a straight line through each patient's
   recorded values), for patients with moderate CKD, against the CRIC cohort: mean −1.4 (SD 3.3) without
   diabetes, −2.7 (SD 4.7) with diabetes; and about 12% faster than −5 per year in pooled CKD cohorts.
3. **Kidney Failure Risk Equation.** The published four-variable equation, applied to simulated patients with
   eGFR 15–59 at entry, should rank them about as well as it ranks real ones (C statistic about 0.90 at 2 years
   and 0.88 at 5) and predict about the right number of dialysis starts.
4. **Death by stage.** Age- and sex-adjusted hazard ratios of death for each cell of the KDIGO grid, against
   the NHANES linked-mortality figures, and the share of deaths from kidney disease in each risk group.
5. **Treatment effect.** A trial emulated inside the simulator: the same DAPA-CKD-like patients (eGFR 25–75,
   UACR 200–5000) simulated twice, with an SGLT2 inhibitor from entry and without one, sharing every other
   random event. The hazard ratio for the kidney composite (sustained 50% loss of function, dialysis or kidney
   death) should be near the trials' 0.6–0.7 (DAPA-CKD 0.61).

Each check runs its own cohort (the population each comparison needs) of ``--n`` patients. Simulating costs a
few seconds per 10,000 patients; the Cox fits dominate. It needs the NHANES participant table and reference
figures written by ``nhanes_kidney_reference.py``.

Usage:
    python examples/data_validity/ckd_simulator_check.py --n 20000
    python examples/data_validity/ckd_simulator_check.py --n 100000 --output-dir output/ckd_simulator_check
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ehrsequencing.clinical.kidney import (
    ALBUMINURIA_CATEGORIES, GFR_CATEGORIES, albuminuria_category, gfr_category, kdigo_risk_group, kfre_risk,
)
from ehrsequencing.data.references import combined_weights
from ehrsequencing.synthetic.ckd import CKDSimulatorConfig, simulate_ckd_cohort
from ehrsequencing.synthetic.ckd.population import nhanes_baseline

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

NHANES_DIR = Path('output/nhanes_kidney_reference')
GRID_ROWS = {'G1–G2': ['G1', 'G2'], 'G3a': ['G3a'], 'G3b': ['G3b'], 'G4–G5': ['G4', 'G5']}
CRIC = {'no diabetes': (-1.4, 3.3), 'diabetes': (-2.7, 4.7)}
KFRE_PUBLISHED_C = {2: 0.90, 5: 0.88}


def measured(values, log_sd, rng):
    """One clinic measurement of a true value with multiplicative error."""
    return np.asarray(values) * np.exp(rng.normal(0.0, log_sd, len(values)))


def years_between(later, earlier):
    return (pd.to_datetime(later) - pd.to_datetime(earlier)).dt.days / 365.25


# --- 1. Aging -----------------------------------------------------------------------------------------------
def aging(participants, n, seed):
    rng = np.random.default_rng(seed)
    base = nhanes_baseline(n, rng, 'adults', participants)
    young = base[base['age'] < 60].reset_index(drop=True)
    cohort = simulate_ckd_cohort(CKDSimulatorConfig(seed=seed, cohort='adults'), baseline=young)
    last = cohort.monthly.groupby('patient_id').tail(1)
    alive_at_end = cohort.subjects.set_index('patient_id')['death_date'].isna()
    last = last[last['patient_id'].map(alive_at_end).to_numpy()]
    final_age = (young['age'].to_numpy()[last['patient_id'].str[4:].astype(int).to_numpy()]
                 + years_between(last['month'], cohort.subjects.set_index('patient_id').loc[last['patient_id'], 'entry_date'].to_numpy()).to_numpy())
    sim = pd.DataFrame({'age': final_age, 'egfr': measured(last['gfr'].to_numpy(), 0.08, rng),
                        'uacr': np.exp(last['log_uacr'].to_numpy() + rng.normal(0, 0.35, len(last)))})

    ref = participants[participants['in_sample']].copy()
    ref['w'] = combined_weights(ref, sorted(ref['cycle'].unique()))
    rows = []
    for lo, hi in ((50, 60), (60, 70), (70, 80)):
        s = sim[(sim['age'] >= lo) & (sim['age'] < hi)]
        r = ref[(ref['age'] >= lo) & (ref['age'] < hi)]
        if len(s) < 50:
            continue
        for name, fn in (('eGFR < 60', lambda d: d['egfr'] < 60), ('eGFR < 45', lambda d: d['egfr'] < 45),
                         ('UACR ≥ 30', lambda d: d['uacr'] >= 30)):
            rows.append({'age': f'{lo}–{hi - 1}', 'measure': name, 'simulated': fn(s).mean(),
                         'nhanes': np.average(fn(r), weights=r['w']), 'simulated_n': len(s)})
        rows.append({'age': f'{lo}–{hi - 1}', 'measure': 'median eGFR', 'simulated': s['egfr'].median(),
                     'nhanes': weighted_median(r['egfr'], r['w']), 'simulated_n': len(s)})
    return pd.DataFrame(rows)


def weighted_median(x, w):
    order = np.argsort(x.to_numpy())
    cw = np.cumsum(w.to_numpy()[order])
    return x.to_numpy()[order][np.searchsorted(cw, cw[-1] / 2)]


# --- 2. Slopes ------------------------------------------------------------------------------------------------
def slopes(cohort):
    ev = cohort.events
    egfr = ev[(ev['code'] == '98979-8') & ev['encounter_id'].notna()]
    egfr = egfr[egfr['encounter_id'].isin(ev.loc[ev['code'] == 'OUTPATIENT', 'encounter_id'])]
    t = (egfr['timestamp'] - egfr.groupby('patient_id')['timestamp'].transform('min')).dt.days / 365.25
    d = pd.DataFrame({'pid': egfr['patient_id'], 't': t, 'y': egfr['value'].astype(float)})
    g = d.groupby('pid')
    stats = pd.DataFrame({'n': g.size(), 'span': g['t'].max(), 'first': g['y'].first()})
    d['tc'] = d['t'] - g['t'].transform('mean')
    d['yc'] = d['y'] - g['y'].transform('mean')
    stats['slope'] = (d['tc'] * d['yc']).groupby(d['pid']).sum() / (d['tc'] ** 2).groupby(d['pid']).sum()
    keep = stats[(stats['n'] >= 3) & (stats['span'] >= 2) & stats['first'].between(20, 70)]
    dm = cohort.subjects.set_index('patient_id')['baseline_diabetes']
    rows = []
    for label, flag in (('no diabetes', False), ('diabetes', True)):
        s = keep.loc[dm[keep.index] == flag, 'slope']
        rows.append({'group': label, 'patients': len(s), 'mean': s.mean(), 'sd': s.std(),
                     'faster_than_minus_5': (s < -5).mean(), 'cric_mean': CRIC[label][0], 'cric_sd': CRIC[label][1]})
    s = keep['slope']
    rows.append({'group': 'all', 'patients': len(s), 'mean': s.mean(), 'sd': s.std(),
                 'faster_than_minus_5': (s < -5).mean(), 'cric_mean': np.nan, 'cric_sd': np.nan})
    return pd.DataFrame(rows)


# --- 3. KFRE --------------------------------------------------------------------------------------------------
def auc(score, label):
    from scipy.stats import rankdata
    score, label = np.asarray(score), np.asarray(label, bool)
    r = rankdata(score)
    n1, n0 = label.sum(), (~label).sum()
    return (r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def kfre_check(cohort, seed):
    rng = np.random.default_rng(seed)
    s = cohort.subjects
    egfr = measured(s['baseline_egfr'].to_numpy(), 0.08, rng)
    uacr = np.exp(np.log(s['baseline_uacr'].to_numpy()) + rng.normal(0, 0.35, len(s)))
    eligible = (egfr >= 15) & (egfr < 60)
    rows = []
    t_dialysis = years_between(s['dialysis_date'], s['entry_date'])
    t_death = years_between(s['death_date'], s['entry_date'])
    for years in (2, 5):
        risk = kfre_risk(s['baseline_age'], s['baseline_female'], egfr, uacr, years=years)
        event = (t_dialysis <= years).to_numpy()
        died_first = ((t_death <= years) & ~(t_dialysis <= years)).to_numpy()
        e = eligible
        # Death-censored risk (Kaplan–Meier style): drop those who died first without dialysis from the
        # denominator only after the time they died; approximated by the one-minus product over yearly steps.
        rows.append({
            'horizon_years': years, 'patients': int(e.sum()), 'dialysis_starts': int(event[e].sum()),
            'deaths_before_dialysis': int(died_first[e].sum()),
            'c_statistic': auc(risk[e], event[e]),
            'c_statistic_published': KFRE_PUBLISHED_C[years],
            'mean_predicted_risk': risk[e].mean(),
            'observed_cumulative_incidence': event[e].mean(),
            'observed_death_censored_risk': death_censored_risk(t_dialysis[e], t_death[e], years),
        })
    return pd.DataFrame(rows)


def death_censored_risk(t_event, t_death, horizon):
    """Kaplan–Meier risk of the event by ``horizon`` with death as censoring (how the KFRE was developed)."""
    from lifelines import KaplanMeierFitter
    t_event, t_death = np.asarray(t_event, float), np.asarray(t_death, float)
    time = np.fmin(np.where(np.isnan(t_event), np.inf, t_event), np.where(np.isnan(t_death), np.inf, t_death))
    time = np.minimum(time, horizon + 1)
    event = ~np.isnan(t_event) & (t_event <= time)
    km = KaplanMeierFitter().fit(time, event)
    return 1.0 - float(km.survival_function_at_times(horizon).iloc[0])


# --- 4. Death by stage ----------------------------------------------------------------------------------------
def death_by_stage(cohort, seed):
    from lifelines import CoxPHFitter
    rng = np.random.default_rng(seed)
    s = cohort.subjects
    egfr = measured(s['baseline_egfr'].to_numpy(), 0.08, rng)
    uacr = np.exp(np.log(s['baseline_uacr'].to_numpy()) + rng.normal(0, 0.35, len(s)))
    g = gfr_category(egfr).astype(str)
    a = albuminuria_category(uacr).astype(str)
    row = g.map({x: r for r, xs in GRID_ROWS.items() for x in xs})
    cell = row + ' ' + a
    end = s['death_date'].fillna(s['record_end'].max())
    design = pd.DataFrame({'years': years_between(end, s['entry_date']), 'died': s['death_date'].notna().astype(int),
                           'age10': s['baseline_age'] / 10, 'female': s['baseline_female'].astype(int)})
    reference = 'G1–G2 A1'
    cells = [f'{r} {x}' for r in GRID_ROWS for x in ALBUMINURIA_CATEGORIES]
    for c in cells:
        if c != reference:
            design[c] = (cell == c).astype(int).to_numpy()
    cox = CoxPHFitter().fit(design, 'years', 'died', fit_options={'step_size': 0.2, 'max_steps': 2000})
    nh = pd.read_csv(NHANES_DIR / 'mortality_by_kdigo_cell.csv').set_index('cell')
    rows = [{'cell': 'age per 10 years', 'simulated_hr': np.exp(cox.params_['age10']), 'nhanes_hr': 2.35},
            {'cell': 'women', 'simulated_hr': np.exp(cox.params_['female']), 'nhanes_hr': 0.68}]
    for c in cells:
        rows.append({'cell': c, 'patients': int((cell == c).sum()),
                     'simulated_hr': 1.0 if c == reference else np.exp(cox.params_[c]),
                     'nhanes_hr': nh.loc[c, 'hazard_ratio']})

    risk = kdigo_risk_group(g, a).astype(str).to_numpy()
    died = s['death_date'].notna().to_numpy()
    causes = pd.read_csv(NHANES_DIR / 'causes_of_death_by_risk_group.csv').set_index('risk group')
    cause_rows = []
    for group in ['low', 'moderate', 'high', 'very high']:
        d = died & (risk == group)
        cause_rows.append({'risk_group': group, 'deaths': int(d.sum()),
                           'simulated_kidney_share': (s['death_cause'].to_numpy()[d] == 'kidney').mean() if d.any() else np.nan,
                           'nhanes_kidney_share': causes.loc[group, 'kidney disease']})
    return pd.DataFrame(rows), pd.DataFrame(cause_rows)


# --- 5. Treatment effect --------------------------------------------------------------------------------------
def sglt2_trial(participants, n, seed):
    from lifelines import CoxPHFitter
    rng = np.random.default_rng(seed)
    base = nhanes_baseline(n * 4, rng, 'ckd_g3_g4', participants)
    pool = pd.concat([base, nhanes_baseline(n * 4, rng, 'at_risk', participants)], ignore_index=True)
    trial = pool[(pool['egfr'].between(25, 75)) & (pool['uacr'].between(200, 5000))].head(n).reset_index(drop=True)
    arms = {}
    for policy in ('always', 'never'):
        cfg = CKDSimulatorConfig(seed=seed)
        cfg.treatment.sglt2_policy = policy
        arms[policy] = simulate_ckd_cohort(cfg, baseline=trial)

    frames = []
    for policy, cohort in arms.items():
        s = cohort.subjects.set_index('patient_id')
        m = cohort.monthly
        g0 = m.groupby('patient_id')['gfr'].transform('first')
        # Sustained 50% loss: below half the entry value in two consecutive months (true function).
        low = (m['gfr'] < 0.5 * g0).astype(int)
        sustained = low & low.groupby(m['patient_id']).shift(1, fill_value=0).astype(bool)
        first_loss = m.loc[sustained.astype(bool)].groupby('patient_id')['month'].min()
        kidney_death = s['death_date'].where(s['death_cause'] == 'kidney')
        composite = pd.concat([first_loss.reindex(s.index), s['dialysis_date'], kidney_death], axis=1).min(axis=1)
        end = s['death_date'].fillna(m.groupby('patient_id')['month'].max() + pd.offsets.MonthEnd(0))
        stop = composite.fillna(end)
        frames.append(pd.DataFrame({'years': years_between(stop, s['entry_date']).clip(lower=1 / 365),
                                    'event': composite.notna().astype(int), 'treated': int(policy == 'always')}))
    data = pd.concat(frames, ignore_index=True)
    data = data.assign(years=np.minimum(data['years'], 5.0), event=np.where(data['years'] > 5.0, 0, data['event']))
    cox = CoxPHFitter().fit(data, 'years', 'event')
    hr = float(np.exp(cox.params_['treated']))
    return pd.DataFrame([{'patients_per_arm': len(trial), 'events_treated': int(data.loc[data.treated == 1, 'event'].sum()),
                          'events_untreated': int(data.loc[data.treated == 0, 'event'].sum()),
                          'hazard_ratio_5y': hr, 'dapa_ckd_published': 0.61}])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--n', type=int, default=20_000, help='patients per check cohort')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output-dir', default='output/ckd_simulator_check')
    parser.add_argument('--checks', default='aging,slopes,kfre,death,trial')
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    participants = pd.read_parquet(NHANES_DIR / 'kidney_participants.parquet')
    checks = args.checks.split(',')
    pd.set_option('display.width', 200)

    if 'aging' in checks:
        r = aging(participants, args.n, args.seed)
        r.to_csv(out / 'aging.csv', index=False)
        print('\n1. Aging: survivors of a 40–59 cohort against NHANES at the same ages\n', r.round(3).to_string(index=False))
    if 'slopes' in checks or 'kfre' in checks:
        ckd = simulate_ckd_cohort(CKDSimulatorConfig(n_patients=args.n, seed=args.seed, cohort='ckd_g3_g4'),
                                  participants=participants)
    if 'slopes' in checks:
        r = slopes(ckd)
        r.to_csv(out / 'slopes.csv', index=False)
        print('\n2. Measured eGFR slopes (first eGFR 20–70, ≥3 values over ≥2 years) against CRIC\n', r.round(3).to_string(index=False))
    if 'kfre' in checks:
        r = kfre_check(ckd, args.seed)
        r.to_csv(out / 'kfre.csv', index=False)
        print('\n3. Kidney Failure Risk Equation on simulated eGFR 15–59 at entry\n', r.round(3).to_string(index=False))
    if 'death' in checks:
        adults = simulate_ckd_cohort(CKDSimulatorConfig(n_patients=args.n, seed=args.seed, cohort='adults'),
                                     participants=participants)
        hr, causes = death_by_stage(adults, args.seed)
        hr.to_csv(out / 'death_by_stage.csv', index=False)
        causes.to_csv(out / 'kidney_deaths.csv', index=False)
        print('\n4. Death by KDIGO cell, age- and sex-adjusted hazard ratios, against NHANES\n', hr.round(2).to_string(index=False))
        print('\n   Share of deaths from kidney disease\n', causes.round(3).to_string(index=False))
    if 'trial' in checks:
        r = sglt2_trial(participants, min(args.n, 20_000), args.seed)
        r.to_csv(out / 'sglt2_trial.csv', index=False)
        print('\n5. Emulated SGLT2 trial (kidney composite, 5 years)\n', r.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
