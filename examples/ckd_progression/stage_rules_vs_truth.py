"""
How often is the stage a record shows not the patient's true stage? Simple stage rules scored against the truth.

In a real health record the stage of chronic kidney disease is never observed. It is read from eGFR tests, which
carry measurement error and day-to-day variation, are taken months apart, and are taken more often when the
patient is sicker. Studies and phenotype algorithms almost always use a simple rule to turn those tests into a
stage. This script asks how often three such rules give the wrong stage, and how long each takes to notice a
real decline, on a simulated cohort whose true kidney function is known month by month.

The truth. The simulator stores each patient's true GFR every month. Its KDIGO category (G1 ≥ 90, G2 60–89, G3a
45–59, G3b 30–44, G4 15–29, G5 < 15) is the raw true stage. The raw stage flickers near a boundary from month to
month, so the reference used here is the *held* true stage: a new stage counts from its first month once it has
lasted at least three months (the time KDIGO requires for CKD), and shorter excursions are folded back into the
stage they interrupted. Agreement with the raw stage is reported beside it.

The rules, each applied with only the record before the date it is asked about:

1. **Latest test.** The category of the most recent eGFR result.
2. **Confirmed.** The most recent eGFR and the most recent earlier one taken at least 90 days before it; the
   stage is the milder of the two categories. This is the KDIGO requirement that an abnormality persist for
   three months. Without such a pair the rule gives no stage.
3. **eMERGE.** The Columbia CKD phenotype algorithm (eMERGE, version 4.2), as far as the simulated record
   allows: the latest eGFR decides the stage; it is void (no stage) if it lies within 31 days of a recorded
   acute kidney injury; and a category worse than G1 needs chronicity, either a CKD diagnosis code or another
   eGFR below 90 more than three months earlier, without which the rule gives no stage. (The algorithm also
   uses kidney transplant codes, sepsis, shock and volume depletion, and the CKD-EPI 2009 equation with race;
   the simulated record has none of these yet.)

What is measured:

* **Agreement at yearly landmarks.** On 1 January of each year, for every patient whose record is open, who is
  alive, not on dialysis and has had at least one eGFR test: each rule's stage against the held true stage
  (exact, within one category, confusion matrix), how often the rule gives a stage at all, and how old the
  latest test is.
* **CKD at stage G3a or worse** (eGFR below 60, the usual definition of CKD by function): sensitivity and
  positive predictive value of each rule.
* **Detection of a real decline.** For each patient whose held true stage first crosses below 60 (into G3a or
  worse) or below 30 (into G4 or worse) while the record is open, the time from the true crossing to the first
  test at which each rule shows it, and how many crossings a rule never shows before the record ends. Also
  false alarms: patients a rule shows below the threshold at some test while the truth has not crossed.

Usage:
    python examples/ckd_progression/stage_rules_vs_truth.py --cohort output/ckd_sim/at_risk_20k
    python examples/ckd_progression/stage_rules_vs_truth.py --cohort output/ckd_sim/at_risk_100k \\
        --output-dir output/ckd_progression/stage_rules_100k

The cohort is the output folder of ``scripts/data/simulate_ckd_cohort.py`` (``meds/`` and ``truth/``).
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ehrsequencing.synthetic.ckd import gfr_state

logger = logging.getLogger(__name__)

STAGES = ['G1', 'G2', 'G3a', 'G3b', 'G4', 'G5']
EGFR = 'LAB//LOINC//98979-8'
AKI = 'DIAGNOSIS//ICD10CM//N17.9'
CKD_CODES = [f'DIAGNOSIS//ICD10CM//N18.{s}' for s in ('1', '2', '31', '32', '4', '5', '6')]
RULES = ['latest', 'confirmed', 'emerge']
G3A, G4 = 2, 4                       # category indices of G3a and G4
DAY = pd.Timedelta(days=1)


# ----------------------------------------------------------------------------------------------- loading

def load_record(meds_dir: Path) -> dict:
    """The parts of the MEDS record the rules read: eGFR results, AKI codes and CKD codes, keyed by patient_id."""
    import pyarrow.dataset as ds
    wanted = [EGFR, AKI] + CKD_CODES
    table = ds.dataset(meds_dir / 'data', format='parquet').to_table(
        columns=['subject_id', 'time', 'code', 'numeric_value'], filter=ds.field('code').isin(wanted))
    events = table.to_pandas()
    ids = pd.read_parquet(meds_dir / 'metadata' / 'ehrsequencing_subject_ids.parquet')
    events['patient_id'] = events['subject_id'].map(ids.set_index('subject_id')['source_id'])
    events['time'] = pd.to_datetime(events['time']).astype('datetime64[ns]')
    tests = (events[events['code'] == EGFR][['patient_id', 'time', 'numeric_value']]
             .rename(columns={'numeric_value': 'egfr'}).astype({'egfr': float})
             .sort_values(['patient_id', 'time']).reset_index(drop=True))
    aki = events[events['code'] == AKI][['patient_id', 'time']].drop_duplicates().sort_values('time')
    ckd = events[events['code'].isin(CKD_CODES)].groupby('patient_id', as_index=False)['time'].min()
    logger.info('Record: %d eGFR tests, %d AKI codes, %d patients with a CKD code',
                len(tests), len(aki), len(ckd))
    return {'tests': tests, 'aki': aki, 'first_ckd_code': ckd.rename(columns={'time': 'ckd_code_time'})}


def held_stage(monthly: pd.DataFrame, min_months: int = 3) -> np.ndarray:
    """True KDIGO category per month, with runs shorter than ``min_months`` folded into the stage before them.

    ``monthly`` must be sorted by patient and month and carry ``patient_id`` and ``raw``. A patient whose
    first run is short takes the first stage that lasts; a patient with no lasting run keeps the raw stage.
    """
    pid = monthly['patient_id'].to_numpy()
    raw = monthly['raw'].to_numpy()
    first = np.r_[True, pid[1:] != pid[:-1]]
    new_run = first | np.r_[True, raw[1:] != raw[:-1]]
    run_id = np.cumsum(new_run) - 1
    run_len = np.bincount(run_id)[run_id]
    held = pd.Series(np.where(run_len >= min_months, raw, np.nan), index=monthly.index)
    held = held.groupby(pid, sort=False).ffill()
    held = held.groupby(pid, sort=False).bfill()
    return held.fillna(pd.Series(raw, index=monthly.index)).to_numpy().astype(int)


def load_truth(truth_dir: Path) -> tuple:
    subjects = pd.read_parquet(truth_dir / 'subjects.parquet',
                               columns=['patient_id', 'entry_date', 'record_end', 'death_date', 'dialysis_date'])
    monthly = pd.read_parquet(truth_dir / 'monthly.parquet', columns=['patient_id', 'month', 'gfr'])
    monthly = monthly.sort_values(['patient_id', 'month'], kind='stable').reset_index(drop=True)
    monthly['month'] = monthly['month'].astype('datetime64[ns]')
    monthly['raw'] = gfr_state(monthly['gfr'].to_numpy())
    monthly['held'] = held_stage(monthly)
    for col in ('entry_date', 'record_end', 'death_date', 'dialysis_date'):
        subjects[col] = pd.to_datetime(subjects[col]).astype('datetime64[ns]')
    logger.info('Truth: %d patients, %d patient-months; held stage differs from raw in %.2f%% of months',
                len(subjects), len(monthly), 100 * (monthly['raw'] != monthly['held']).mean())
    return subjects, monthly[['patient_id', 'month', 'raw', 'held']]


# ----------------------------------------------------------------------------------------------- the rules

def _asof(left: pd.DataFrame, left_on: str, right: pd.DataFrame, right_on: str, cols: list,
          exact: bool = True, direction: str = 'backward') -> pd.DataFrame:
    """``merge_asof`` by patient that keeps ``left``'s row order."""
    left = left.reset_index().rename(columns={'index': '_row'})
    out = pd.merge_asof(left.sort_values(left_on), right[['patient_id', right_on] + cols].sort_values(right_on),
                        left_on=left_on, right_on=right_on, by='patient_id',
                        allow_exact_matches=exact, direction=direction, suffixes=('', '_r'))
    return out.sort_values('_row').set_index('_row')


def apply_rules(queries: pd.DataFrame, record: dict, inclusive: bool) -> pd.DataFrame:
    """Each rule's category index (NaN = no stage) at each query (``patient_id``, ``at``).

    ``inclusive`` says whether a test taken exactly at ``at`` counts (True when the queries are the test times
    themselves, False for landmarks).
    """
    tests = record['tests']
    q = queries[['patient_id', 'at']].copy()
    latest = _asof(q, 'at', tests.rename(columns={'time': 't1', 'egfr': 'e1'}), 't1', ['e1'], exact=inclusive)
    q['t1'], q['e1'] = latest['t1'].to_numpy(), latest['e1'].to_numpy()
    has = q['t1'].notna()
    q['latest'] = np.where(has, gfr_state(q['e1'].fillna(0).to_numpy()), np.nan)

    # Confirmed: the most recent earlier test at least 90 days before the latest one; the milder of the two.
    q['t1_minus_90'] = q['t1'] - 90 * DAY
    prior = _asof(q[has], 't1_minus_90', tests.rename(columns={'time': 't0', 'egfr': 'e0'}), 't0', ['e0'])
    q.loc[has, 'e0'] = prior['e0'].to_numpy()
    milder = np.fmax(q['e0'].to_numpy(), q['e1'].to_numpy())
    q['confirmed'] = np.where(q['e0'].notna(), gfr_state(np.nan_to_num(milder)), np.nan)

    # eMERGE: void within 31 days of an AKI code known by the query time; chronicity for categories worse than G1.
    aki = record['aki']
    before = _asof(q[has], 't1', aki.rename(columns={'time': 'aki_before'}), 'aki_before', [])
    after = _asof(q[has], 't1', aki.rename(columns={'time': 'aki_after'}), 'aki_after', [], direction='forward')
    near_before = (q.loc[has, 't1'] - before['aki_before']).le(31 * DAY)
    known_after = after['aki_after'] <= q.loc[has, 'at'] if inclusive else after['aki_after'] < q.loc[has, 'at']
    near_after = (after['aki_after'] - q.loc[has, 't1']).le(31 * DAY) & known_after
    q['aki_void'] = False
    q.loc[has, 'aki_void'] = (near_before | near_after).to_numpy()

    below90 = tests[tests['egfr'] < 90].rename(columns={'time': 't_low'})
    low = _asof(q[has], 't1_minus_90', below90, 't_low', [], exact=False)
    q['earlier_low'] = False
    q.loc[has, 'earlier_low'] = low['t_low'].notna().to_numpy()
    code = q.merge(record['first_ckd_code'], on='patient_id', how='left')['ckd_code_time'].to_numpy()
    q['ckd_code'] = (code < q['at'].to_numpy()) if not inclusive else (code <= q['at'].to_numpy())
    chronic = q['earlier_low'] | q['ckd_code']
    stage = q['latest'].to_numpy()
    q['emerge'] = np.where(q['aki_void'] | ((stage > 0) & ~chronic), np.nan, stage)
    return q


# ----------------------------------------------------------------------------------------------- landmarks

def landmark_table(subjects: pd.DataFrame, monthly: pd.DataFrame, record: dict, years: range) -> pd.DataFrame:
    rows = []
    for year in years:
        at = pd.Timestamp(f'{year}-01-01')
        ok = ((subjects['entry_date'] < at) & (subjects['record_end'] > at)
              & ~(subjects['death_date'] <= at) & ~(subjects['dialysis_date'] <= at))
        rows.append(pd.DataFrame({'patient_id': subjects.loc[ok, 'patient_id'], 'at': at}))
    lm = pd.concat(rows, ignore_index=True)
    lm['at'] = lm['at'].astype('datetime64[ns]')
    lm = apply_rules(lm, record, inclusive=False)
    lm = lm[lm['t1'].notna()].copy()
    truth = monthly.rename(columns={'month': 'at'})
    lm = lm.merge(truth, on=['patient_id', 'at'], how='inner')
    lm['test_age_days'] = (lm['at'] - lm['t1']).dt.days
    logger.info('Landmarks: %d patient-years from %d patients', len(lm), lm['patient_id'].nunique())
    return lm


def agreement(lm: pd.DataFrame) -> pd.DataFrame:
    out = []
    for rule in RULES:
        staged = lm[rule].notna()
        s = lm.loc[staged, rule].astype(int)
        held, raw = lm.loc[staged, 'held'], lm.loc[staged, 'raw']
        true_ckd, rule_ckd = held >= G3A, s >= G3A
        out.append({
            'rule': rule,
            'patient_years': len(lm),
            'share_staged': staged.mean(),
            'exact_vs_held': (s == held).mean(),
            'within_one_vs_held': ((s - held).abs() <= 1).mean(),
            'exact_vs_raw': (s == raw).mean(),
            'too_severe': (s > held).mean(),
            'too_mild': (s < held).mean(),
            'ckd_sensitivity': (rule_ckd & true_ckd).sum() / max(true_ckd.sum(), 1),
            'ckd_ppv': (rule_ckd & true_ckd).sum() / max(rule_ckd.sum(), 1),
            'true_ckd_staged': true_ckd.sum(),
            'true_ckd_all': (lm['held'] >= G3A).sum(),
        })
    return pd.DataFrame(out)


def by_test_age(lm: pd.DataFrame) -> pd.DataFrame:
    """The latest-test rule's agreement by how old the latest test is at the landmark."""
    bins = [-1, 91, 182, 365, 730, np.inf]
    labels = ['up to 3 months', '3–6 months', '6–12 months', '1–2 years', 'over 2 years']
    age = pd.cut(lm['test_age_days'], bins=bins, labels=labels)
    d = lm.assign(age=age, exact=lm['latest'] == lm['held'], milder=lm['latest'] < lm['held'],
                  severer=lm['latest'] > lm['held'])
    out = d.groupby('age', observed=False).agg(patient_years=('exact', 'size'), exact=('exact', 'mean'),
                                               too_mild=('milder', 'mean'), too_severe=('severer', 'mean'))
    out['share_of_patient_years'] = out['patient_years'] / len(lm)
    return out.reset_index()


def emerge_unstaged(lm: pd.DataFrame) -> dict:
    """Why the eMERGE rule gives no stage: the latest test is near an AKI, or chronicity is not shown."""
    unstaged = lm['emerge'].isna()
    return {'share_unstaged': float(unstaged.mean()),
            'share_void_near_aki': float(lm['aki_void'].mean()),
            'share_chronicity_not_shown': float((unstaged & ~lm['aki_void']).mean()),
            'unstaged_share_truly_g3a_or_worse': float((lm.loc[unstaged, 'held'] >= G3A).mean())}


def confusion(lm: pd.DataFrame, rule: str) -> pd.DataFrame:
    staged = lm[lm[rule].notna()]
    tab = pd.crosstab(staged['held'].map(dict(enumerate(STAGES))), staged[rule].astype(int).map(dict(enumerate(STAGES))),
                      normalize='index').reindex(index=STAGES, columns=STAGES).fillna(0.0)
    tab.index.name, tab.columns.name = 'true (held)', rule
    return tab


# ----------------------------------------------------------------------------------------------- detection

def detection(subjects: pd.DataFrame, monthly: pd.DataFrame, record: dict) -> tuple:
    """Delay from each first true crossing (below 60, below 30) to the first test at which each rule shows it."""
    tests = record['tests'][['patient_id', 'time']].rename(columns={'time': 'at'})
    at_tests = apply_rules(tests, record, inclusive=True)

    # Observation window per patient: entry to the earliest of record end, death and dialysis start.
    s = subjects.set_index('patient_id')
    stop = s[['record_end', 'death_date', 'dialysis_date']].min(axis=1)
    m = monthly.merge(s[['entry_date']].assign(stop=stop), left_on='patient_id', right_index=True)
    m = m[(m['month'] >= m['entry_date']) & (m['month'] < m['stop'])]

    rows, alarms = [], []
    for name, threshold in (('below 60 (G3a or worse)', G3A), ('below 30 (G4 or worse)', G4)):
        start = m.groupby('patient_id')['held'].first()
        crossed = m[m['held'] >= threshold].groupby('patient_id')['month'].first()
        crossed = crossed[start.reindex(crossed.index) < threshold]          # crossings after entry, not at it
        never = start.index[(start < threshold)].difference(m[m['held'] >= threshold]['patient_id'].unique())
        window_end = stop.reindex(crossed.index)
        t = at_tests[at_tests['patient_id'].isin(crossed.index)].copy()
        t['crossing'] = t['patient_id'].map(crossed)
        t['window_end'] = t['patient_id'].map(window_end)
        after = t[(t['at'] >= t['crossing']) & (t['at'] < t['window_end'])]
        first_test = after.groupby('patient_id')['at'].min()
        row = {'threshold': name, 'true_crossings': len(crossed),
               'share_with_a_test_after': len(first_test) / max(len(crossed), 1),
               'months_to_first_test_median': ((first_test - crossed.reindex(first_test.index)).dt.days / 30.44).median()}
        for rule in RULES:
            hit = after[after[rule] >= threshold].groupby('patient_id')['at'].min()
            delay = (hit - crossed.reindex(hit.index)).dt.days / 30.44
            row[f'{rule}_share_shown'] = len(hit) / max(len(crossed), 1)
            row[f'{rule}_months_median'] = delay.median()
            row[f'{rule}_months_p75'] = delay.quantile(0.75)
            early = t[(t['at'] < t['crossing']) & (t['at'] >= t['patient_id'].map(s['entry_date']))]
            row[f'{rule}_shown_before_true_crossing'] = early[early[rule] >= threshold]['patient_id'].nunique() / max(len(crossed), 1)
            never_tests = at_tests[at_tests['patient_id'].isin(never)]
            never_tests = never_tests[never_tests['at'] < never_tests['patient_id'].map(stop)]
            alarms.append({'threshold': name, 'rule': rule, 'patients_never_crossing_with_tests': never_tests['patient_id'].nunique(),
                           'share_falsely_shown': never_tests[never_tests[rule] >= threshold]['patient_id'].nunique()
                           / max(never_tests['patient_id'].nunique(), 1)})
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(alarms)


# ----------------------------------------------------------------------------------------------- report

def report(agree: pd.DataFrame, confusions: dict, det: pd.DataFrame, alarms: pd.DataFrame, lm: pd.DataFrame,
           ages: pd.DataFrame, unstaged: dict) -> str:
    pct = lambda x: f'{100 * x:.1f}%'
    lines = ['# Stage rules against the true stage', '',
             f'{len(lm):,} patient-years (1 January landmarks) from {lm["patient_id"].nunique():,} patients. '
             f'Latest eGFR test: median {lm["test_age_days"].median():.0f} days old, '
             f'{pct((lm["test_age_days"] > 365).mean())} older than a year.', '',
             '| Rule | Gives a stage | Exact (held truth) | Within one | Exact (raw truth) | Too severe | Too mild | CKD sensitivity | CKD PPV |',
             '|---|---|---|---|---|---|---|---|---|']
    for _, r in agree.iterrows():
        lines.append(f"| {r['rule']} | {pct(r['share_staged'])} | {pct(r['exact_vs_held'])} | {pct(r['within_one_vs_held'])} | "
                     f"{pct(r['exact_vs_raw'])} | {pct(r['too_severe'])} | {pct(r['too_mild'])} | "
                     f"{pct(r['ckd_sensitivity'])} | {pct(r['ckd_ppv'])} |")
    lines += ['', 'Agreement, severity and CKD figures are over the patient-years where the rule gives a stage; '
              'CKD means held true stage G3a or worse.', '',
              f"eMERGE gives no stage in {pct(unstaged['share_unstaged'])} of patient-years: the latest test lies within "
              f"31 days of a kidney injury in {pct(unstaged['share_void_near_aki'])}, chronicity is not shown in "
              f"{pct(unstaged['share_chronicity_not_shown'])}; {pct(unstaged['unstaged_share_truly_g3a_or_worse'])} of "
              'the unstaged patient-years are truly G3a or worse.', '',
              '## Latest-test rule by the age of the latest test', '',
              '| Age of latest test | Share of patient-years | Exact | Too mild | Too severe |', '|---|---|---|---|---|']
    for _, r in ages.iterrows():
        lines.append(f"| {r['age']} | {pct(r['share_of_patient_years'])} | {pct(r['exact'])} | {pct(r['too_mild'])} | {pct(r['too_severe'])} |")
    lines.append('')
    for rule, tab in confusions.items():
        lines += [f'## Confusion, {rule} (rows: held true stage; share of each row)', '',
                  '| true \\ rule | ' + ' | '.join(STAGES) + ' |', '|---' * (len(STAGES) + 1) + '|']
        for st, row in tab.iterrows():
            lines.append(f'| {st} | ' + ' | '.join(f'{100 * v:.0f}' for v in row) + ' |')
        lines.append('')
    lines += ['## Detecting a real decline', '',
              '| Threshold | True crossings | With a test after | Months to next test | ' + ' | '.join(f'{r}: shown, median months (p75), shown early' for r in RULES) + ' |',
              '|---' * (4 + len(RULES)) + '|']
    for _, r in det.iterrows():
        cells = [f"{pct(r[f'{u}_share_shown'])}, {r[f'{u}_months_median']:.1f} ({r[f'{u}_months_p75']:.1f}), "
                 f"{pct(r[f'{u}_shown_before_true_crossing'])}" for u in RULES]
        lines.append(f"| {r['threshold']} | {r['true_crossings']:,} | {pct(r['share_with_a_test_after'])} | "
                     f"{r['months_to_first_test_median']:.1f} | " + ' | '.join(cells) + ' |')
    lines += ['', '"Shown early": share of true crossers the rule showed past the threshold at some test before the '
              'true crossing.', '', '## False alarms among patients who never cross', '',
              '| Threshold | Rule | Patients | Shown past the threshold at some test |', '|---|---|---|---|']
    for _, r in alarms.iterrows():
        lines.append(f"| {r['threshold']} | {r['rule']} | {r['patients_never_crossing_with_tests']:,} | {pct(r['share_falsely_shown'])} |")
    return '\n'.join(lines) + '\n'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cohort', default='output/ckd_sim/at_risk_100k', help='simulate_ckd_cohort.py output folder')
    parser.add_argument('--output-dir', default=None, help='default: output/ckd_progression/stage_rules_<cohort name>')
    parser.add_argument('--first-year', type=int, default=2011)
    parser.add_argument('--last-year', type=int, default=2024)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

    cohort = Path(args.cohort)
    out = Path(args.output_dir or f'output/ckd_progression/stage_rules_{cohort.name}')
    out.mkdir(parents=True, exist_ok=True)
    record = load_record(cohort / 'meds')
    subjects, monthly = load_truth(cohort / 'truth')

    lm = landmark_table(subjects, monthly, record, range(args.first_year, args.last_year + 1))
    agree = agreement(lm)
    confusions = {rule: confusion(lm, rule) for rule in RULES}
    det, alarms = detection(subjects, monthly, record)
    ages, unstaged = by_test_age(lm), emerge_unstaged(lm)

    agree.to_csv(out / 'agreement.csv', index=False)
    for rule, tab in confusions.items():
        tab.to_csv(out / f'confusion_{rule}.csv')
    det.to_csv(out / 'detection.csv', index=False)
    alarms.to_csv(out / 'false_alarms.csv', index=False)
    ages.to_csv(out / 'latest_by_test_age.csv', index=False)
    (out / 'emerge_unstaged.json').write_text(json.dumps(unstaged, indent=2))
    text = report(agree, confusions, det, alarms, lm, ages, unstaged)
    (out / 'summary.md').write_text(text)
    (out / 'run.json').write_text(json.dumps(vars(args), indent=2))
    print(text)
    logger.info('Wrote %s', out)


if __name__ == '__main__':
    main()
