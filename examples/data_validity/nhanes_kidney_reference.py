"""
Kidney disease in the US population: reference figures from NHANES 1999–2018.

Any dataset meant to teach a model about chronic kidney disease (CKD), real or simulated, should agree with what
is known about real people: how common each stage is, at which ages, and how much each stage raises the risk of
death. This script computes those figures from NHANES, the US national health examination survey, where they can
be checked against published estimates. They become the targets that a dataset must meet before any model
trained on it is believed.

What it computes, for adults aged 20 and over with both kidney measures:

1. **Prevalence on the KDIGO grid.** The share of adults in each combination of eGFR category (G1 to G5) and
   albuminuria category (A1 to A3), and in each of the four guideline risk groups. Survey weights make the shares
   represent the US population; confidence intervals respect the survey's clustered design.
2. **CKD prevalence.** eGFR below 60 or albumin-to-creatinine ratio of 30 or more, by period, age, sex and
   diabetes, next to the published figure for the same years (CDC: about 14% of US adults).
3. **Death by stage.** Weighted Cox models of all-cause death after the exam, linked to the National Death Index
   up to 31 December 2019 (up to 20 years of follow-up), adjusted for age and sex: hazard ratios for each cell of
   the grid against normal kidney function without albuminuria. Also crude death rates per 1,000 person-years.
4. **What people die of.** The share of deaths from heart disease, stroke, cancer and kidney disease in each risk
   group. Kidney failure and death compete: if deaths from other causes dominate even at high risk, a simulator
   must reproduce that, or its patients will reach kidney failure too often.

Single measurements: the guideline asks that a low eGFR or albuminuria last three months, which a survey cannot
show, so these are prevalences of CKD "on one measurement", as in the CDC and USRDS reports.

The NHANES files are downloaded once (118 MB) into ``$DATA_LAKE_ROOT/epidemiology/nhanes``. The script runs in
about a minute on a laptop.

Usage:
    python examples/data_validity/nhanes_kidney_reference.py
    python examples/data_validity/nhanes_kidney_reference.py --data-dir /path/to/nhanes --output-dir output/x
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ehrsequencing.clinical.kidney import (
    ALBUMINURIA_CATEGORIES, RISK_GROUPS, albuminuria_category, gfr_category, has_ckd, kdigo_risk_group,
)
from ehrsequencing.data.references import combined_weights, weighted_proportion
from ehrsequencing.data.references import nhanes

ALL_CYCLES = list(nhanes.CYCLES)
RECENT = [2015, 2017]
PERIODS = {'1999–2006': [1999, 2001, 2003, 2005], '2007–2012': [2007, 2009, 2011], '2013–2018': [2013, 2015, 2017]}
PUBLISHED_CKD_PREVALENCE = 0.14   # CDC, "Chronic Kidney Disease in the United States, 2023" (NHANES 2017–March 2020)
CAUSES = {1: 'heart disease', 5: 'stroke', 2: 'cancer', 9: 'kidney disease', 7: 'diabetes'}

# Rows of the mortality grid: G1 and G2 merged (both are normal function), G4 and G5 merged (few people).
GRID_ROWS = {'G1–G2': ['G1', 'G2'], 'G3a': ['G3a'], 'G3b': ['G3b'], 'G4–G5': ['G4', 'G5']}

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


def adults_with_kidney_measures(table: pd.DataFrame) -> pd.DataFrame:
    """Adults aged 20+ (everyone stays in the frame for the design; ``in_sample`` marks the analysed ones)."""
    df = table.copy()
    df['gfr_cat'] = gfr_category(df['egfr']).values
    df['alb_cat'] = albuminuria_category(df['uacr']).values
    df['risk'] = kdigo_risk_group(df['gfr_cat'], df['alb_cat']).values
    df['ckd'] = has_ckd(df['egfr'], df['uacr']).values
    df['grid_row'] = df['gfr_cat'].astype(object).map(
        {g: row for row, gs in GRID_ROWS.items() for g in gs})
    df['in_sample'] = (df['age'] >= 20) & df['egfr'].notna() & df['uacr'].notna()
    return df


def share(df, indicator, weights, domain):
    est = weighted_proportion(indicator.astype(float), weights, df['stratum'], df['cycle'] * 10 + df['psu'],
                              domain=domain)
    return est


def prevalence_tables(df):
    rows = []
    for label, cycles in [('1999–2018', ALL_CYCLES), ('2015–2018', RECENT)]:
        w = combined_weights(df, cycles)
        domain = df['in_sample'] & df['cycle'].isin(cycles)
        for g in nhanes_gfr_order():
            for a in ALBUMINURIA_CATEGORIES:
                est = share(df, (df['gfr_cat'] == g) & (df['alb_cat'] == a), w, domain)
                rows.append({'period': label, 'kind': 'cell', 'group': f'{g} {a}', **est})
        for r in RISK_GROUPS:
            est = share(df, df['risk'] == r, w, domain)
            rows.append({'period': label, 'kind': 'risk group', 'group': r, **est})
    return pd.DataFrame(rows)


def nhanes_gfr_order():
    return ['G1', 'G2', 'G3a', 'G3b', 'G4', 'G5']


def ckd_prevalence(df):
    rows = []
    ckd = df['ckd'].astype(float)
    for label, cycles in [('2015–2018', RECENT), *PERIODS.items()]:
        w = combined_weights(df, cycles)
        base = df['in_sample'] & df['cycle'].isin(cycles)
        subgroups = {'all adults': base}
        if label == '2015–2018':
            subgroups.update({
                'age 20–44': base & df['age'].between(20, 44),
                'age 45–64': base & df['age'].between(45, 64),
                'age 65+': base & (df['age'] >= 65),
                'women': base & df['female'],
                'men': base & ~df['female'],
                'diabetes': base & (df['diabetes'] == True),       # noqa: E712 (nullable boolean)
                'no diabetes': base & (df['diabetes'] == False),   # noqa: E712
            })
        for name, domain in subgroups.items():
            rows.append({'period': label, 'group': name, **share(df, ckd, w, domain.fillna(False))})
    return pd.DataFrame(rows)


def mortality(df):
    """Weighted Cox models of all-cause death, adjusted for age and sex, and crude death rates."""
    from lifelines import CoxPHFitter

    w = combined_weights(df, ALL_CYCLES)
    m = df[df['in_sample'] & df['eligible'] & df['months'].notna() & (w > 0)].copy()
    m['weight'] = w[m.index]
    m['years'] = m['months'] / 12
    m['cell'] = m['grid_row'] + ' ' + m['alb_cat'].astype(str)
    reference = 'G1–G2 A1'

    cells = [f'{row} {a}' for row in GRID_ROWS for a in ALBUMINURIA_CATEGORIES]
    # Survey weights run into the tens of thousands; scaling them to average 1 leaves the estimates unchanged
    # and keeps the fit numerically stable.
    design = pd.DataFrame({
        'years': m['years'], 'died': m['died'].astype(int), 'weight': m['weight'] / m['weight'].mean(),
        'age10': m['age'] / 10, 'female': m['female'].astype(int),
        'cluster': m['cycle'] * 1000 + m['stratum'] * 10 + m['psu'],
    })
    for c in cells:
        if c != reference:
            design[c] = (m['cell'] == c).astype(int)
    # Full Newton steps overshoot on the rare cells (the default diverges); a smaller step reaches the same
    # optimum as a smaller one still (checked: coefficients agree to 1e-6 at steps 0.2 and 0.05).
    cox = CoxPHFitter()
    cox.fit(design, duration_col='years', event_col='died', weights_col='weight', cluster_col='cluster',
            robust=True, fit_options={'step_size': 0.2, 'max_steps': 2000})
    summary = cox.summary

    rows = []
    for c in cells:
        in_cell = m['cell'] == c
        person_years = (m.loc[in_cell, 'weight'] * m.loc[in_cell, 'years']).sum()
        deaths = (m.loc[in_cell, 'weight'] * m.loc[in_cell, 'died']).sum()
        row = {'cell': c, 'participants': int(in_cell.sum()), 'deaths': int(m.loc[in_cell, 'died'].sum()),
               'death_rate_per_1000py': 1000 * deaths / person_years if person_years else np.nan}
        if c == reference:
            row.update({'hazard_ratio': 1.0, 'lower': np.nan, 'upper': np.nan})
        else:
            s = summary.loc[c]
            row.update({'hazard_ratio': s['exp(coef)'], 'lower': s['exp(coef) lower 95%'],
                        'upper': s['exp(coef) upper 95%']})
        rows.append(row)

    adjusters = summary.loc[['age10', 'female'], ['exp(coef)', 'exp(coef) lower 95%', 'exp(coef) upper 95%']]
    return pd.DataFrame(rows), adjusters, m


def causes_of_death(m):
    rows = []
    for r in RISK_GROUPS:
        dead = m[(m['risk'] == r) & m['died']]
        total = dead['weight'].sum()
        row = {'risk group': r, 'deaths': len(dead)}
        for code, name in CAUSES.items():
            row[name] = (dead.loc[dead['cause'] == code, 'weight'].sum() / total) if total else np.nan
        row['other'] = 1 - sum(row[name] for name in CAUSES.values()) if total else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def pct(x):
    return f'{100 * x:.1f}%'


def write_summary(path, prev, ckd, hr, adjusters, causes, n_adults):
    lines = ['# Kidney disease reference figures, NHANES 1999–2018', '',
             f'Adults aged 20+ with eGFR and UACR: {n_adults:,}. Shares are survey-weighted; intervals are 95%, '
             'design-based.', '', '## CKD prevalence on one measurement', '',
             '| Period | Group | Prevalence | 95% CI | Participants |', '|---|---|---|---|---|']
    for _, r in ckd.iterrows():
        lines.append(f"| {r['period']} | {r['group']} | {pct(r['estimate'])} | {pct(r['lower'])}–{pct(r['upper'])} "
                     f"| {r['n']:,} |")
    lines += ['', f'Published reference: about {pct(PUBLISHED_CKD_PREVALENCE)} of US adults (CDC 2023, NHANES '
              '2017–March 2020, CKD-EPI 2021).', '', '## KDIGO grid, 2015–2018 (% of adults)', '',
              '| eGFR | A1 | A2 | A3 |', '|---|---|---|---|']
    recent = prev[(prev['period'] == '2015–2018') & (prev['kind'] == 'cell')].set_index('group')
    for g in nhanes_gfr_order():
        lines.append(f'| {g} | ' + ' | '.join(pct(recent.loc[f'{g} {a}', 'estimate'])
                                              for a in ALBUMINURIA_CATEGORIES) + ' |')
    lines += ['', '| Risk group | 1999–2018 | 2015–2018 |', '|---|---|---|']
    groups = prev[prev['kind'] == 'risk group'].set_index(['period', 'group'])['estimate']
    for r in RISK_GROUPS:
        lines.append(f"| {r} | {pct(groups[('1999–2018', r)])} | {pct(groups[('2015–2018', r)])} |")
    lines += ['', '## All-cause death, 1999–2018 exams followed to 31 Dec 2019', '',
              'Hazard ratios against G1–G2 A1, adjusted for age and sex; weighted, with PSU-clustered intervals. '
              f"Age: {adjusters.loc['age10', 'exp(coef)']:.2f} per 10 years; "
              f"female: {adjusters.loc['female', 'exp(coef)']:.2f}.", '',
              '| Cell | Participants | Deaths | Deaths per 1,000 person-years | Hazard ratio (95% CI) |',
              '|---|---|---|---|---|']
    for _, r in hr.iterrows():
        ci = '' if np.isnan(r['lower']) else f" ({r['lower']:.2f}–{r['upper']:.2f})"
        lines.append(f"| {r['cell']} | {r['participants']:,} | {r['deaths']:,} | {r['death_rate_per_1000py']:.1f} "
                     f"| {r['hazard_ratio']:.2f}{ci} |")
    lines += ['', '## Underlying cause of death by risk group (weighted share of deaths)', '',
              '| Risk group | Deaths | ' + ' | '.join(list(CAUSES.values()) + ['other']) + ' |',
              '|---|---|' + '---|' * (len(CAUSES) + 1)]
    for _, r in causes.iterrows():
        lines.append(f"| {r['risk group']} | {r['deaths']:,} | "
                     + ' | '.join(pct(r[c]) for c in list(CAUSES.values()) + ['other']) + ' |')
    Path(path).write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0].strip())
    parser.add_argument('--data-dir', default=None,
                        help='NHANES folder (default: $DATA_LAKE_ROOT/epidemiology/nhanes)')
    parser.add_argument('--output-dir', default='output/nhanes_kidney_reference')
    parser.add_argument('--no-download', action='store_true', help='Fail instead of downloading missing files')
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not args.no_download:
        nhanes.download(args.data_dir)

    df = adults_with_kidney_measures(nhanes.kidney_table(args.data_dir))
    n_adults = int(df['in_sample'].sum())
    logger.info('Adults aged 20+ with eGFR and UACR: %d', n_adults)

    prev = prevalence_tables(df)
    ckd = ckd_prevalence(df)
    hr, adjusters, m = mortality(df)
    causes = causes_of_death(m)

    df.to_parquet(out / 'kidney_participants.parquet', index=False)
    prev.to_csv(out / 'kdigo_prevalence.csv', index=False)
    ckd.to_csv(out / 'ckd_prevalence.csv', index=False)
    hr.to_csv(out / 'mortality_by_kdigo_cell.csv', index=False)
    causes.to_csv(out / 'causes_of_death_by_risk_group.csv', index=False)
    write_summary(out / 'summary.md', prev, ckd, hr, adjusters, causes, n_adults)
    print((out / 'summary.md').read_text())


if __name__ == '__main__':
    main()
