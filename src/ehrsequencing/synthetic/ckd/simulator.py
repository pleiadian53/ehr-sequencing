"""
A kidney disease simulator built on one underlying physiology per patient.

Each patient carries a true state that the record never shows directly:

* kidney function G(t), the filtration rate in mL/min/1.73 m², falling at a rate that depends on the patient's
  own frailty, albuminuria, diabetes, blood sugar, blood pressure, age, treatments and past kidney injuries;
* albuminuria, the log urine albumin-to-creatinine ratio, drifting upward with diabetes and blood pressure;
* systolic blood pressure;
* treatments (ACE inhibitor or receptor blocker, SGLT2 inhibitor, metformin), dialysis, and life or death.

Everything the record holds is an observation of that state, made the way a health system makes it: visits whose
frequency follows what the clinician knows, tests that are ordered or not, creatinine reported with measurement
error and turned into eGFR by the laboratory's equation, diagnosis codes that need laboratory evidence and are
often left out, prescriptions that follow the measured values, hospital stays for acute kidney injury with daily
creatinine, monthly dialysis sessions, patients who leave the health system, and deaths that are not always
recorded. Because the true state is kept, every model can be scored against the truth: the true stage path of
each patient (the multi-state truth), the true time of dialysis and death, and the outcome under another
treatment policy.

Common random numbers
---------------------
Every random number of month k is drawn from a generator seeded by ``(seed, k)``, in a fixed order and for every
patient whether used or not, and the patient-level draws from ``(seed, 0)`` before the loop. Two runs with the
same seed that differ only in a treatment policy therefore share every injury, measurement error and death
draw, so their difference is the effect of the policy for each patient, not a different random history.

Time runs in calendar months. Each patient enters in a month drawn between ``enroll_from`` and ``enroll_until``
and is followed to ``end``; within a month, events get a day and a time of day.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ehrsequencing.clinical.kidney import creatinine_from_egfr, egfr_ckd_epi_2021

from .config import (CKD_STAGE_CODE_IDS, CODE_ID, CODES, ESRD_CODE_ID, STATES, CKDSimulatorConfig)
from .population import nhanes_baseline

logger = logging.getLogger(__name__)

MINUTES_PER_DAY = 1440
LOG10 = np.log(10.0)
_GFR_BOUNDS = np.array([15.0, 30.0, 45.0, 60.0, 90.0])   # G5 | G4 | G3b | G3a | G2 | G1

# Fixed order of the uniform and normal draws of one month (see "Common random numbers").
_U = ['visit', 'visit_day', 'aki', 'aki_day', 'aki_death', 'aki_coded', 'krt', 'death', 'death_day', 'cause',
      'ltfu', 'capture', 'cr_order', 'uacr_order', 'a1c_order', 'code_ckd', 'code_dm', 'code_htn',
      'ace_start', 'ace_stop', 'sglt2_start', 'sglt2_stop', 'met_start', 'met_stop']
_Z = ['g_walk', 'l_walk', 'sbp_walk', 'cr', 'uacr', 'a1c', 'sbp']
_MAX_STAY = 21


def gfr_state(g: np.ndarray) -> np.ndarray:
    """KDIGO eGFR category index (0 = G1 … 5 = G5) of each value."""
    return 5 - np.searchsorted(_GFR_BOUNDS, g, side='right')


@dataclass
class CKDCohort:
    """A simulated cohort: the record (``patients``, ``events``) and the truth behind it.

    Attributes:
        config: The settings that produced it.
        patients: One row per patient as the record knows them: ``patient_id``, ``birth_date``, ``gender``,
            ``race``, ``death_date`` (recorded deaths only).
        events: The record, one row per event, with the :class:`MedicalEvent` fields ``patient_id``,
            ``timestamp``, ``code``, ``code_type``, ``code_system``, ``value``, ``unit``, ``encounter_id`` and a
            ``description``.
        subjects: Truth per patient: baseline state, frailty, entry, true dialysis and death dates, cause of
            death, end of the record and why it ended.
        monthly: Truth per patient and month alive: true function (``gfr``), log UACR, systolic pressure,
            decline rate, treatments, dialysis, and whether the record was still open.
        transitions: The multi-state truth: every change of state among :data:`STATES` with its time.
        aki_episodes: Every kidney injury episode, recorded or not.
    """
    config: CKDSimulatorConfig
    patients: pd.DataFrame
    events: pd.DataFrame
    subjects: pd.DataFrame
    monthly: pd.DataFrame
    transitions: pd.DataFrame
    aki_episodes: pd.DataFrame

    def to_meds(self, output_dir: str, splits: Optional[Dict[str, str]] = None, overwrite: bool = False) -> Path:
        """Write the record (not the truth) as a MEDS dataset that :class:`MEDSAdapter` reads."""
        from ehrsequencing.data.adapters.meds import write_meds_frame
        return write_meds_frame(self.patients, self.events, output_dir, dataset_name='ckd_simulator',
                                splits=splits, overwrite=overwrite)

    def save_truth(self, output_dir: str) -> Path:
        """Write the truth tables as parquet files and the configuration as JSON."""
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        for name in ('subjects', 'monthly', 'transitions', 'aki_episodes'):
            getattr(self, name).to_parquet(root / f'{name}.parquet', index=False)
        (root / 'config.json').write_text(json.dumps(self.config.to_dict(), indent=2))
        return root


class _EventLog:
    """Collects events as arrays, month by month, and turns them into one frame at the end."""

    def __init__(self):
        self.parts: List[tuple] = []

    def add(self, idx, minutes, code_id, value=None, encounter=None):
        n = len(idx)
        if n == 0:
            return
        value = np.full(n, np.nan, np.float32) if value is None else np.asarray(value, np.float32)
        encounter = np.full(n, -1, np.int32) if encounter is None else np.asarray(encounter, np.int32)
        code = np.broadcast_to(np.asarray(code_id, np.int16), (n,))
        self.parts.append((np.asarray(idx, np.int32), np.asarray(minutes, np.int64), code, value, encounter))

    def frame(self, patient_ids: np.ndarray) -> pd.DataFrame:
        if not self.parts:
            return pd.DataFrame(columns=['patient_id', 'timestamp', 'code', 'code_type', 'code_system', 'value',
                                         'unit', 'encounter_id', 'description'])
        idx, minutes, code, value, enc = (np.concatenate(cols) for cols in zip(*self.parts))
        order = np.lexsort((minutes, idx))          # by patient, then time; stable for ties
        idx, minutes, code, value, enc = idx[order], minutes[order], code[order], value[order], enc[order]
        table = np.array(CODES, dtype=object)
        pid = patient_ids[idx]
        encounter = np.where(enc >= 0, pd.Series(pid).str.cat(enc.astype(str), sep='-v').to_numpy(), None)
        return pd.DataFrame({
            'patient_id': pid,
            'timestamp': pd.to_datetime(minutes, unit='m'),
            'code': table[code, 2],
            'code_type': table[code, 0],
            'code_system': table[code, 1],
            'value': pd.array(np.where(np.isnan(value), None, value.astype(float)), dtype=object),
            'unit': table[code, 3],
            'encounter_id': encounter,
            'description': table[code, 4],
        })


def _ragged(idx: np.ndarray, counts: np.ndarray):
    """Repeat each index ``counts`` times and number the copies 0, 1, …: for daily labs of stays of any length."""
    rep = np.repeat(idx, counts)
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    return rep, np.arange(len(rep)) - starts


def _by_threshold(values: np.ndarray, table) -> np.ndarray:
    """Look up ``values`` in a table of (upper bound, result) pairs sorted by bound."""
    bounds = np.array([b for b, _ in table])
    results = np.array([r for _, r in table])
    return results[np.minimum(np.searchsorted(bounds, values, side='right'), len(results) - 1)]


def simulate_ckd_cohort(config: Optional[CKDSimulatorConfig] = None, baseline: Optional[pd.DataFrame] = None,
                        participants: Optional[pd.DataFrame] = None) -> CKDCohort:
    """Simulate a cohort.

    Args:
        config: Settings; the default :class:`CKDSimulatorConfig` if not given.
        baseline: Baseline patients with the columns of :data:`population.BASELINE_COLUMNS`. If not given,
            ``config.n_patients`` are drawn from NHANES by :func:`nhanes_baseline` (``participants`` is passed
            through to it).

    Returns:
        A :class:`CKDCohort`.
    """
    cfg = config or CKDSimulatorConfig()
    pg, ak, kf, mo, tr, ca = cfg.progression, cfg.aki, cfg.kidney_failure, cfg.mortality, cfg.treatment, cfg.care
    rng0 = np.random.default_rng([cfg.seed, 0])
    if baseline is None:
        baseline = nhanes_baseline(cfg.n_patients, rng0, cfg.cohort, participants=participants)
    base = baseline.reset_index(drop=True)
    n = len(base)
    patient_ids = np.array([f'ckd-{i:07d}' for i in range(n)], dtype=object)

    months = pd.period_range(cfg.enroll_from, cfg.end, freq='M')
    n_months = len(months)
    month_start = months.to_timestamp().values.astype('datetime64[m]').astype(np.int64)
    n_enroll = len(pd.period_range(cfg.enroll_from, cfg.enroll_until, freq='M'))
    month_index = {str(p): i for i, p in enumerate(months)}
    glycemic_from = month_index.get(tr.sglt2_glycemic_from, 0)
    kidney_from = month_index.get(tr.sglt2_kidney_from, 0)

    # --- patient-level draws, fixed order -------------------------------------------------------------------
    entry = rng0.integers(0, n_enroll, n)
    frailty = rng0.normal(0.0, pg.frailty_sd, n)
    krt_level = rng0.uniform(kf.start_low, kf.start_high, n)
    engagement = np.exp(rng0.normal(-ca.engagement_sd ** 2 / 2, ca.engagement_sd, n))
    uacr_propensity = rng0.beta(2.0, 2.0, n) * 2.0
    never_coder = rng0.random(n) < ca.never_coder_share
    code_probability = rng0.beta(10 * ca.code_probability_mean, 10 * (1 - ca.code_probability_mean), n)
    lisinopril = rng0.random(n) < 0.6
    empagliflozin = rng0.random(n) < 0.5
    u_ace_entry, u_met_entry = rng0.random(n), rng0.random(n)
    creatinine_drift = rng0.normal(0.0, ca.creatinine_generation_drift_sd, n)

    # --- initial state ---------------------------------------------------------------------------------------
    female = base['female'].to_numpy(bool)
    dm = base['diabetes'].to_numpy(bool)
    a1c = base['hba1c'].to_numpy(float)
    age = base['age'].to_numpy(float).copy()
    sbp0 = base['sbp'].to_numpy(float)
    uacr0 = base['uacr'].to_numpy(float)
    egfr0 = base['egfr'].to_numpy(float)

    for name in ('acei', 'sglt2'):
        mode = getattr(tr, f'{name}_policy')
        if mode not in ('usual', 'never', 'always'):
            raise ValueError(f"{name}_policy must be 'usual', 'never' or 'always', got {mode!r}")
    ace_mode, sglt2_mode = tr.acei_policy, tr.sglt2_policy
    qualifies_ace = dm | (sbp0 >= 140) | (uacr0 >= 30)
    on_ace = {'usual': qualifies_ace & (u_ace_entry < tr.acei_on_at_entry),
              'never': np.zeros(n, bool), 'always': np.ones(n, bool)}[ace_mode]
    on_sglt2 = np.full(n, sglt2_mode == 'always')
    on_met = dm & (egfr0 >= 45) & (u_met_entry < tr.metformin_at_entry)
    # The survey measured people on whatever they took; patients already treated at entry have their untreated
    # level above the measured one.
    l_off = np.where(on_ace, np.log(tr.acei_alb_factor), 0.0)
    sbp_off = np.where(on_ace, tr.acei_sbp_mmhg, 0.0)
    dip = np.zeros(n)
    l_base = np.log(np.maximum(uacr0, 0.5)) - l_off
    sbp_base = sbp0 - sbp_off
    g_struct = egfr0.copy()

    htn_known = sbp0 >= 140
    alive = np.ones(n, bool)
    record_open = np.ones(n, bool)
    krt = np.zeros(n, bool)
    conservative = np.zeros(n, bool)
    aki_mult = np.ones(n)
    last_egfr = np.full(n, np.nan)
    last_uacr = np.full(n, np.nan)
    first_low_egfr = np.full(n, -1, np.int64)
    first_high_uacr = np.full(n, -1, np.int64)
    lab_ckd = np.zeros(n, bool)
    ckd_coded = np.zeros(n, bool)
    encounters = np.zeros(n, np.int32)
    death_time = np.full(n, -1, np.int64)
    death_cause = np.full(n, '', dtype=object)
    death_recorded = np.zeros(n, bool)
    krt_time = np.full(n, -1, np.int64)
    record_end = np.full(n, -1, np.int64)
    end_reason = np.full(n, 'administrative', dtype=object)
    state = gfr_state(np.maximum(g_struct, pg.floor))
    n_aki = np.zeros(n, np.int32)

    log = _EventLog()
    monthly_parts, transition_parts, aki_parts = [], [], []
    relax = 1.0 - np.exp(-1.0 / tr.effect_months)

    for k in range(n_months):
        cal = entry + k
        act = alive & (cal < n_months)
        if not act.any():
            break
        t0 = month_start[np.minimum(cal, n_months - 1)]
        rng = np.random.default_rng([cfg.seed, k + 1])
        U = dict(zip(_U, rng.random((len(_U), n))))
        Z = dict(zip(_Z, rng.standard_normal((len(_Z), n))))
        aki_drop = rng.beta(ak.drop_a, ak.drop_b, n)
        aki_residual = rng.beta(ak.residual_a, ak.residual_b, n)
        aki_stay = np.minimum(ak.min_stay_days + rng.poisson(ak.extra_stay_mean_days, n), _MAX_STAY)
        z_daily = rng.standard_normal((n, _MAX_STAY))

        # Policies that are not 'usual' hold for every live patient, every month.
        if sglt2_mode == 'always':
            on_sglt2 = act & ~krt
        if ace_mode == 'always':
            on_ace = act.copy()

        # Treatment effects set in, or wear off, gradually.
        l_off += relax * (np.log(tr.acei_alb_factor) * on_ace + np.log(tr.sglt2_alb_factor) * on_sglt2 - l_off)
        sbp_off += relax * (tr.acei_sbp_mmhg * on_ace - sbp_off)
        dip += relax * (tr.sglt2_dip * on_sglt2 - dip)
        log_uacr = l_base + l_off
        sbp = sbp_base + sbp_off

        # Progression of the underlying state.
        decline = pg.base_decline * np.exp(
            frailty + pg.beta_albuminuria * (log_uacr - LOG10) + pg.beta_diabetes * dm
            + pg.beta_hba1c * dm * (a1c - 7.0) + pg.beta_sbp * (sbp - 130.0) / 10.0
            + pg.beta_age * (age - 60.0) / 10.0)
        decline *= np.where(on_ace, tr.acei_decline_multiplier, 1.0)
        decline *= np.where(on_sglt2, tr.sglt2_decline_multiplier, 1.0)
        decline *= aki_mult
        decline = np.where(krt, 0.0, decline)
        g_struct = np.where(act, np.maximum(g_struct - decline / 12 + pg.monthly_noise_sd * Z['g_walk'], pg.floor),
                            g_struct)
        l_base += act * ((pg.albuminuria_drift + pg.albuminuria_drift_diabetes * dm
                          + pg.albuminuria_drift_per_10_sbp * (sbp - 130.0) / 10.0) / 12
                         + pg.albuminuria_walk_sd * np.sqrt(1 / 12) * Z['l_walk'])
        sbp_base += act * (pg.sbp_drift / 12 + pg.sbp_walk_sd * np.sqrt(1 / 12) * Z['sbp_walk'])
        gfr = np.maximum(g_struct - dip, pg.floor)

        # Acute kidney injury: a hospital stay with daily creatinine, and a lasting loss.
        aki_rate = (ak.base_rate * np.exp(ak.per_10y_age * (age - 60.0) / 10.0) * ak.diabetes_multiplier ** dm
                    * (1.0 + ak.extra_below_60 * (gfr < 60) + ak.extra_below_30 * (gfr < 30)))
        aki = act & ~krt & (U['aki'] < 1.0 - np.exp(-aki_rate / 12))
        admit_day = np.floor(U['aki_day'] * 18).astype(np.int64)
        aki_death = aki & (U['aki_death'] < ak.in_hospital_death)
        ai = np.flatnonzero(aki)
        if len(ai):
            g_pre = gfr[ai]
            n_aki[ai] += 1
            aki_parts.append(pd.DataFrame({
                'subject': ai, 'admit_minute': t0[ai] + admit_day[ai] * MINUTES_PER_DAY,
                'stay_days': aki_stay[ai], 'peak_drop': aki_drop[ai], 'lasting_loss': aki_residual[ai] * aki_drop[ai] * g_pre,
                'gfr_before': g_pre, 'died_in_hospital': aki_death[ai], 'recorded': record_open[ai]}))
            seen = ai[record_open[ai]]
            if len(seen):
                enc = encounters[seen]
                encounters[seen] += 1
                admit = t0[seen] + admit_day[seen] * MINUTES_PER_DAY
                log.add(seen, admit, CODE_ID['INPATIENT'], encounter=enc)
                rep, day = _ragged(np.arange(len(seen)), aki_stay[seen])
                who = seen[rep]
                tau = np.maximum(aki_stay[who] / 2.0, 1.0)
                shape = np.where(day <= 1, (day + 1) / 2.0, np.exp(-(day - 1) / tau))
                g_day = np.maximum(gfr[who] * (1 - aki_drop[who] * shape), pg.floor)
                scr = np.round(creatinine_from_egfr(g_day, age[who], female[who])
                               * np.exp(ca.creatinine_cv * z_daily[who, day] + creatinine_drift[who] * k / 12), 2)
                when = admit[rep] + day * MINUTES_PER_DAY + 6 * 60
                log.add(who, when, CODE_ID['2160-0'], scr, enc[rep])
                log.add(who, when, CODE_ID['98979-8'], np.round(egfr_ckd_epi_2021(scr, age[who], female[who])), enc[rep])
                coded = seen[U['aki_coded'][seen] < ak.coded]
                discharge = t0[coded] + (admit_day[coded] + aki_stay[coded]) * MINUTES_PER_DAY
                log.add(coded, discharge, CODE_ID['N17.9'], encounter=encounters[coded] - 1)
            g_struct[ai] = np.maximum(g_struct[ai] - aki_residual[ai] * aki_drop[ai] * g_pre, pg.floor)
            aki_mult[ai] *= ak.slope_multiplier
            gfr = np.maximum(g_struct - dip, pg.floor)

        # Kidney failure: dialysis, or conservative care.
        reach = act & ~krt & ~conservative & (gfr < krt_level)
        start = reach & (U['krt'] < _by_threshold(age, kf.start_probability_by_age))
        krt |= start
        krt_time[start] = t0[start] + 14 * MINUTES_PER_DAY
        conservative |= reach & ~start
        on_sglt2 &= ~krt
        on_met &= ~krt

        # Death.
        hazard = (mo.reference * np.exp(mo.per_year_age * (age - 60.0)) * mo.female_hr ** female
                  * mo.diabetes_hr ** dm
                  * np.exp(mo.gfr_log_hr_per_10 * np.maximum(0.0, 60.0 - gfr) / 10.0
                           + mo.alb_log_hr * np.clip(log_uacr - LOG10, 0.0, LOG10)
                           + mo.alb_log_hr_above_100 * np.maximum(0.0, log_uacr - 2 * LOG10))
                  * np.where(krt, mo.dialysis_hr, 1.0) * np.where(conservative & (gfr < 10), mo.conservative_hr, 1.0))
        die = act & ((U['death'] < 1.0 - np.exp(-hazard / 12)) | aki_death)
        death_day = np.where(aki_death, admit_day + aki_stay, np.floor(U['death_day'] * 28)).astype(np.int64)

        # Outpatient visits, and monthly dialysis sessions.
        le = np.nan_to_num(last_egfr, nan=90.0)
        visit_rate = engagement * (ca.base_visits + ca.visits_diabetes * dm + ca.visits_hypertension * htn_known
                                   + ca.visits_below_60 * (le < 60) + ca.visits_below_45 * (le < 45)
                                   + ca.visits_below_30 * (le < 30) + ca.visits_below_15 * (le < 15))
        day = np.floor(U['visit_day'] * 28).astype(np.int64)
        before_death = ~die | (day < death_day)
        visit = act & record_open & ~krt & ~aki & before_death & ((k == 0) | (U['visit'] < 1 - np.exp(-visit_rate / 12)))
        dialysis_visit = act & record_open & krt & before_death
        vi = np.flatnonzero(visit)
        if len(vi):
            when = t0[vi] + day[vi] * MINUTES_PER_DAY + 9 * 60
            enc = encounters[vi]
            encounters[vi] += 1
            log.add(vi, when, CODE_ID['OUTPATIENT'], encounter=enc)
            sbp_seen = np.round(sbp[vi] + ca.sbp_sd * Z['sbp'][vi])
            log.add(vi, when + 5, CODE_ID['8480-6'], sbp_seen, enc)
            htn_known[vi] |= sbp_seen >= 140

            p_cr = np.minimum(ca.creatinine_base + ca.creatinine_known_risk * (dm | htn_known | on_ace)[vi]
                              + ca.creatinine_below_60 * (le[vi] < 60), 0.95)
            cr = U['cr_order'][vi] < p_cr
            ci = vi[cr]
            if len(ci):
                scr = np.round(creatinine_from_egfr(gfr[ci], age[ci], female[ci])
                               * np.exp(ca.creatinine_cv * Z['cr'][ci] + creatinine_drift[ci] * k / 12), 2)
                egfr_seen = np.round(egfr_ckd_epi_2021(scr, age[ci], female[ci]))
                tc = when[cr] + 30
                log.add(ci, tc, CODE_ID['2160-0'], scr, enc[cr])
                log.add(ci, tc, CODE_ID['98979-8'], egfr_seen, enc[cr])
                last_egfr[ci] = egfr_seen
                low = egfr_seen < 60
                first_low_egfr[ci] = np.where(low, np.where(first_low_egfr[ci] < 0, tc, first_low_egfr[ci]), -1)
                lab_ckd[ci] |= low & (tc - first_low_egfr[ci] >= 90 * MINUTES_PER_DAY)

            p_ua = np.minimum(uacr_propensity[vi] * (0.02 + ca.uacr_diabetes * dm[vi] + ca.uacr_hypertension * htn_known[vi]
                                                     + ca.uacr_known_ckd * (lab_ckd | ckd_coded)[vi]), 0.9)
            ua = U['uacr_order'][vi] < p_ua
            ui = vi[ua]
            if len(ui):
                uacr_seen = np.round(np.exp(log_uacr[ui] + ca.uacr_log_sd * Z['uacr'][ui]), 1)
                tu = when[ua] + 30
                log.add(ui, tu, CODE_ID['9318-7'], uacr_seen, enc[ua])
                last_uacr[ui] = uacr_seen
                high = uacr_seen >= 30
                first_high_uacr[ui] = np.where(high, np.where(first_high_uacr[ui] < 0, tu, first_high_uacr[ui]), -1)
                lab_ckd[ui] |= high & (tu - first_high_uacr[ui] >= 90 * MINUTES_PER_DAY)

            a1 = U['a1c_order'][vi] < np.where(dm[vi], ca.hba1c_diabetes, ca.hba1c_other)
            log.add(vi[a1], when[a1] + 30, CODE_ID['4548-4'],
                    np.round(a1c[vi[a1]] + ca.hba1c_sd * Z['a1c'][vi[a1]], 1), enc[a1])

            # Prescribing follows what has been measured.
            le_v = np.nan_to_num(last_egfr[vi], nan=90.0)
            lu_v = np.nan_to_num(last_uacr[vi], nan=0.0)
            if ace_mode == 'usual':
                eligible = (sbp_seen >= 140) | ((lu_v >= 30) & (dm[vi] | (lu_v >= 300) | ckd_coded[vi]))
                on_ace[vi] |= eligible & (U['ace_start'][vi] < tr.acei_start_per_visit)
            if sglt2_mode == 'usual':
                calendar = cal[vi]
                glycemic = dm[vi] & (le_v >= 45) & (calendar >= glycemic_from) & (U['sglt2_start'][vi] < tr.sglt2_glycemic_per_visit)
                kidney = ((le_v >= 20) & (le_v < 75) & ((lu_v >= 200) | dm[vi] | ckd_coded[vi]) & (calendar >= kidney_from)
                          & (U['sglt2_start'][vi] < tr.sglt2_kidney_per_visit))
                on_sglt2[vi] |= glycemic | kidney
            on_met[vi] |= dm[vi] & (le_v >= 45) & (U['met_start'][vi] < tr.metformin_start_per_visit)
            on_met[vi] &= ~((le_v < 30) & (U['met_stop'][vi] < tr.metformin_stop_below_30))

            # Diagnosis codes.
            td = when + 60
            code_dm = dm[vi] & (U['code_dm'][vi] < ca.diabetes_coded)
            log.add(vi[code_dm], td[code_dm], np.where(ckd_coded[vi[code_dm]], CODE_ID['E11.22'], CODE_ID['E11.9']),
                    encounter=enc[code_dm])
            code_htn = htn_known[vi] & (U['code_htn'][vi] < ca.hypertension_coded)
            log.add(vi[code_htn], td[code_htn], CODE_ID['I10'], encounter=enc[code_htn])
            stage = gfr_state(le_v)
            p_code = np.where(stage >= 4, ca.code_probability_advanced, np.where(never_coder[vi], 0.0, code_probability[vi]))
            code_ckd = lab_ckd[vi] & ~np.isnan(last_egfr[vi]) & (U['code_ckd'][vi] < p_code)
            log.add(vi[code_ckd], td[code_ckd], np.array(CKD_STAGE_CODE_IDS)[stage[code_ckd]], encounter=enc[code_ckd])
            ckd_coded[vi[code_ckd]] = True

            # Prescriptions written at the visit.
            tm = when + 65
            for on, code in ((on_ace[vi] & lisinopril[vi], '29046'), (on_ace[vi] & ~lisinopril[vi], '52175'),
                             (on_sglt2[vi] & empagliflozin[vi], '1545653'), (on_sglt2[vi] & ~empagliflozin[vi], '1488564'),
                             (on_met[vi], '6809')):
                log.add(vi[on], tm[on], CODE_ID[code], encounter=enc[on])

        di = np.flatnonzero(dialysis_visit)
        if len(di):
            when = t0[di] + day[di] * MINUTES_PER_DAY + 8 * 60
            enc = encounters[di]
            encounters[di] += 1
            log.add(di, when, CODE_ID['DIALYSIS'], encounter=enc)
            scr = np.round(creatinine_from_egfr(gfr[di], age[di], female[di])
                           * np.exp(ca.creatinine_cv * Z['cr'][di] + creatinine_drift[di] * k / 12), 2)
            log.add(di, when + 10, CODE_ID['2160-0'], scr, enc)
            log.add(di, when + 10, CODE_ID['98979-8'], np.round(egfr_ckd_epi_2021(scr, age[di], female[di])), enc)
            for code in ('90935', 'N18.6', 'Z99.2'):
                log.add(di, when + 20, CODE_ID[code], encounter=enc)
            ckd_coded[di] = True

        # Stopping treatments, outside visits.
        if ace_mode == 'usual':
            on_ace &= ~(act & (U['ace_stop'] < 1 - np.exp(-tr.acei_stop_per_year / 12)))
        if sglt2_mode == 'usual':
            on_sglt2 &= ~(act & (U['sglt2_stop'] < 1 - np.exp(-tr.sglt2_stop_per_year / 12)))
        if sglt2_mode == 'never':
            on_sglt2[:] = False
        if ace_mode == 'never':
            on_ace[:] = False

        # Truth of this month.
        ti = np.flatnonzero(act)
        monthly_parts.append((ti, cal[ti], gfr[ti].astype(np.float32), log_uacr[ti].astype(np.float32),
                              sbp[ti].astype(np.float32), decline[ti].astype(np.float32), on_ace[ti], on_sglt2[ti],
                              on_met[ti], krt[ti], record_open[ti]))
        new_state = np.where(krt, 6, gfr_state(gfr))
        changed = act & (new_state != state)
        ci = np.flatnonzero(changed)
        if len(ci):
            when = np.where(start[ci], krt_time[ci], t0[ci] + 14 * MINUTES_PER_DAY)
            transition_parts.append((ci, when, state[ci], new_state[ci]))
        state = np.where(act, new_state, state)

        # Deaths of this month, and who leaves the health system.
        dd = np.flatnonzero(die)
        if len(dd):
            death_time[dd] = t0[dd] + death_day[dd] * MINUTES_PER_DAY + 12 * 60
            p_kidney = np.where(krt[dd], mo.kidney_cause_by_egfr[0][1], _by_threshold(gfr[dd], mo.kidney_cause_by_egfr))
            u = U['cause'][dd]
            death_cause[dd] = np.where(u < p_kidney, 'kidney',
                                       np.where(u < p_kidney + mo.cardiovascular_cause * (1 + 0.3 * dm[dd]),
                                                'cardiovascular', 'other'))
            death_recorded[dd] = record_open[dd] & (U['capture'][dd] < ca.death_captured)
            transition_parts.append((dd, death_time[dd], state[dd], np.full(len(dd), 7)))
            state[dd] = 7
            closing = dd[record_open[dd]]
            record_end[closing] = death_time[closing]
            end_reason[closing] = 'death'
            record_open[dd] = False
            alive[dd] = False
        leave = act & alive & record_open & (U['ltfu'] < 1 - np.exp(-ca.lost_to_follow_up_per_year / 12))
        record_end[leave] = t0[leave] + 28 * MINUTES_PER_DAY
        end_reason[leave] = 'lost_to_follow_up'
        record_open &= ~leave
        age += act / 12.0

    still_open = record_end < 0
    admin_end = (pd.Period(cfg.end, freq='M') + 1).to_timestamp().to_datetime64().astype('datetime64[m]').astype(np.int64) - 1
    record_end[still_open] = np.where(death_time[still_open] >= 0, death_time[still_open], admin_end)

    def ts(minutes):
        """Minutes since 1970 as timestamps; negative values (never happened) become NaT."""
        return pd.Series(pd.to_datetime(np.where(minutes >= 0, minutes, 0), unit='m')).where(minutes >= 0)

    entry_time = month_start[entry]
    birth = entry_time - np.round(base['age'].to_numpy() * 365.25 * MINUTES_PER_DAY).astype(np.int64)
    patients = pd.DataFrame({
        'patient_id': patient_ids,
        'birth_date': pd.to_datetime(birth, unit='m').normalize(),
        'gender': np.where(female, 'F', 'M'),
        'race': base['race'].to_numpy(),
        'death_date': ts(np.where(death_recorded, death_time, -1)),
    })
    subjects = pd.concat([pd.DataFrame({'patient_id': patient_ids}), base.add_prefix('baseline_')], axis=1).assign(
        entry_date=ts(entry_time), frailty=frailty, dialysis_start_level=krt_level,
        dialysis_date=ts(krt_time), conservative_care=conservative, death_date=ts(death_time),
        death_cause=np.where(death_time >= 0, death_cause, None), death_recorded=death_recorded,
        record_end=ts(record_end), record_end_reason=end_reason, aki_episodes=n_aki,
        lab_ckd_seen=lab_ckd, ckd_coded=ckd_coded)

    cols = list(zip(*monthly_parts))
    ti = np.concatenate(cols[0])
    monthly = pd.DataFrame({
        'patient_id': patient_ids[ti],
        'month': months.to_timestamp()[np.concatenate(cols[1])],
        'gfr': np.concatenate(cols[2]), 'log_uacr': np.concatenate(cols[3]), 'sbp': np.concatenate(cols[4]),
        'decline_per_year': np.concatenate(cols[5]), 'on_acei': np.concatenate(cols[6]),
        'on_sglt2': np.concatenate(cols[7]), 'on_metformin': np.concatenate(cols[8]),
        'dialysis': np.concatenate(cols[9]), 'record_open': np.concatenate(cols[10]),
    })
    if transition_parts:
        tc = list(zip(*transition_parts))
        transitions = pd.DataFrame({'patient_id': patient_ids[np.concatenate(tc[0])],
                                    'time': pd.to_datetime(np.concatenate(tc[1]), unit='m'),
                                    'from_state': np.array(STATES, dtype=object)[np.concatenate(tc[2])],
                                    'to_state': np.array(STATES, dtype=object)[np.concatenate(tc[3])]})
        transitions = transitions.sort_values(['patient_id', 'time'], kind='stable').reset_index(drop=True)
    else:
        transitions = pd.DataFrame(columns=['patient_id', 'time', 'from_state', 'to_state'])
    if aki_parts:
        aki_episodes = pd.concat(aki_parts, ignore_index=True)
        aki_episodes.insert(0, 'patient_id', patient_ids[aki_episodes.pop('subject').to_numpy()])
        aki_episodes['admit_time'] = pd.to_datetime(aki_episodes.pop('admit_minute'), unit='m')
    else:
        aki_episodes = pd.DataFrame(columns=['patient_id', 'stay_days', 'peak_drop', 'lasting_loss', 'gfr_before',
                                             'died_in_hospital', 'recorded', 'admit_time'])

    events = log.frame(patient_ids)
    logger.info(f"Simulated {n} patients: {len(events)} events, {len(transitions)} state changes, "
                f"{len(aki_episodes)} kidney injury episodes")
    return CKDCohort(cfg, patients, events, subjects, monthly, transitions, aki_episodes)
