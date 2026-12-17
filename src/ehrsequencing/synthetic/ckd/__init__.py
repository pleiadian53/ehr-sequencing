"""
A kidney disease simulator in which every record entry is an observation of one underlying physiology.

    from ehrsequencing.synthetic.ckd import CKDSimulatorConfig, simulate_ckd_cohort
    cohort = simulate_ckd_cohort(CKDSimulatorConfig(n_patients=100_000))
    cohort.to_meds('data/ckd_sim/meds')          # the record, readable by MEDSAdapter
    cohort.save_truth('data/ckd_sim/truth')      # true states, stage transitions, injuries, causes of death

See :mod:`.simulator` for the model, :mod:`.config` for every setting and its source, and :mod:`.population` for
how baseline patients are drawn from NHANES.
"""

from .config import CODES, STATES, CKDSimulatorConfig
from .population import COHORTS, nhanes_baseline, parametric_baseline
from .simulator import CKDCohort, gfr_state, simulate_ckd_cohort

__all__ = ['CKDSimulatorConfig', 'CKDCohort', 'simulate_ckd_cohort', 'nhanes_baseline', 'parametric_baseline',
           'gfr_state', 'CODES', 'STATES', 'COHORTS']
