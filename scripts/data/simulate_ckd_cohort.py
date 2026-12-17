"""
Generate a simulated kidney disease cohort: the record as a MEDS dataset, and the truth beside it.

The simulator (``ehrsequencing.synthetic.ckd``) draws baseline patients from NHANES and follows each one's true
kidney function, albuminuria, blood pressure, treatments, kidney injuries, dialysis and death month by month,
writing only what a health system would record. This script runs it and writes two folders:

    <output-dir>/meds/     the record, as MEDS 0.4: read it with ehrsequencing.data.MEDSAdapter, exactly as a
                           real hospital dataset; patients are split 80/10/10 into train, tuning and held_out
    <output-dir>/truth/    what the record never shows: subjects.parquet (baseline state, true dialysis and death
                           dates, causes of death), monthly.parquet (true state each month), transitions.parquet
                           (every change of KDIGO stage, dialysis and death: the multi-state truth),
                           aki_episodes.parquet, and config.json (the settings, so the cohort can be regenerated)

It needs the NHANES participant table written by ``examples/data_validity/nhanes_kidney_reference.py`` (pass
``--participants``, or run that script first). Before using a cohort, run
``examples/data_validity/ckd_simulator_check.py`` with the same settings to see how it compares with the
published figures.

Size: 100,000 patients take about a minute to simulate and give roughly 12 million record rows and 13 million
monthly truth rows (several GB in memory); generate cohorts of that size on the pod.

Usage:
    python scripts/data/simulate_ckd_cohort.py --n-patients 100000 --cohort at_risk \\
        --output-dir output/ckd_sim/at_risk_100k
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ehrsequencing.synthetic.ckd import COHORTS, CKDSimulatorConfig, simulate_ckd_cohort
from ehrsequencing.synthetic.ckd.population import DEFAULT_PARTICIPANTS

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0].strip())
    parser.add_argument('--n-patients', type=int, default=100_000)
    parser.add_argument('--cohort', default='at_risk', choices=sorted(COHORTS))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--participants', default=str(DEFAULT_PARTICIPANTS),
                        help='NHANES participant table from nhanes_kidney_reference.py')
    parser.add_argument('--sglt2-policy', default='usual', choices=['usual', 'never', 'always'])
    parser.add_argument('--acei-policy', default='usual', choices=['usual', 'never', 'always'])
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    cfg = CKDSimulatorConfig(n_patients=args.n_patients, cohort=args.cohort, seed=args.seed)
    cfg.treatment.sglt2_policy = args.sglt2_policy
    cfg.treatment.acei_policy = args.acei_policy
    cohort = simulate_ckd_cohort(cfg, participants=pd.read_parquet(args.participants))

    rng = np.random.default_rng([args.seed, 99])
    draw = rng.random(len(cohort.patients))
    split = np.where(draw < 0.8, 'train', np.where(draw < 0.9, 'tuning', 'held_out'))
    out = Path(args.output_dir)
    cohort.to_meds(str(out / 'meds'), splits=dict(zip(cohort.patients['patient_id'], split)),
                   overwrite=args.overwrite)
    cohort.save_truth(str(out / 'truth'))

    s = cohort.subjects
    logger.info(f"{len(s)} patients, {len(cohort.events)} record rows; "
                f"{s['dialysis_date'].notna().sum()} started dialysis, {s['death_date'].notna().sum()} died, "
                f"{(s['record_end_reason'] == 'lost_to_follow_up').sum()} left the health system")


if __name__ == '__main__':
    main()
