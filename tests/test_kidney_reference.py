"""Kidney equations and categories, survey statistics, and the NHANES file readers."""

import numpy as np
import pandas as pd
import pytest

from ehrsequencing.clinical.kidney import (
    albuminuria_category, egfr_ckd_epi_2021, gfr_category, has_ckd, kdigo_risk_group,
)
from ehrsequencing.data.references import combined_weights, weighted_proportion
from ehrsequencing.data.references import nhanes


def test_egfr_matches_the_published_equation():
    # Man, 50, creatinine 1.0 mg/dL: above kappa 0.9, so only the max term applies.
    assert egfr_ckd_epi_2021(1.0, 50, False) == pytest.approx(142 * (1.0 / 0.9) ** -1.2 * 0.9938 ** 50)
    # Woman, 60, creatinine 0.5 mg/dL: below kappa 0.7, so only the min term applies, with the female factor.
    assert egfr_ckd_epi_2021(0.5, 60, True) == pytest.approx(
        142 * (0.5 / 0.7) ** -0.241 * 0.9938 ** 60 * 1.012)
    # Known value: about 92 for the man above (NKF calculator rounds to 92).
    assert round(float(egfr_ckd_epi_2021(1.0, 50, False))) == 92


def test_egfr_falls_with_creatinine_and_age_and_passes_missing_through():
    values = egfr_ckd_epi_2021([0.8, 1.2, 2.0, np.nan], [40, 40, 40, 40], [False] * 4)
    assert values[0] > values[1] > values[2]
    assert np.isnan(values[3])
    assert egfr_ckd_epi_2021(1.0, 70, True) < egfr_ckd_epi_2021(1.0, 30, True)


def test_gfr_and_albuminuria_category_boundaries():
    g = gfr_category([120, 90, 89.9, 60, 59.9, 45, 44.9, 30, 29.9, 15, 14.9, np.nan])
    assert list(g.astype(object).iloc[:11]) == [
        'G1', 'G1', 'G2', 'G2', 'G3a', 'G3a', 'G3b', 'G3b', 'G4', 'G4', 'G5']
    assert pd.isna(g.iloc[11])
    a = albuminuria_category([5, 29.9, 30, 300, 300.5, np.nan])
    assert list(a.astype(object).iloc[:5]) == ['A1', 'A1', 'A2', 'A2', 'A3']
    assert pd.isna(a.iloc[5])


def test_kdigo_risk_groups_follow_the_heat_map():
    g = ['G1', 'G2', 'G3a', 'G3a', 'G3b', 'G3a', 'G4', None]
    a = ['A1', 'A2', 'A1', 'A2', 'A1', 'A3', 'A1', 'A1']
    risk = kdigo_risk_group(g, a)
    assert list(risk.astype(object).iloc[:7]) == [
        'low', 'moderate', 'moderate', 'high', 'high', 'very high', 'very high']
    assert pd.isna(risk.iloc[7])


def test_ckd_definition_needs_both_measures():
    result = has_ckd([90, 55, 90, np.nan], [10, 10, 45, 10])
    assert list(result.iloc[:3]) == [False, True, True]
    assert pd.isna(result.iloc[3])


def test_weighted_proportion_with_equal_weights_is_the_mean_and_its_design_variance():
    # Two strata, two PSUs each, equal weights.
    y = np.array([1, 0, 1, 1, 0, 0, 1, 0])
    strata = [1, 1, 1, 1, 2, 2, 2, 2]
    psu = [1, 1, 2, 2, 1, 1, 2, 2]
    est = weighted_proportion(y, np.ones(8), strata, psu)
    assert est['estimate'] == pytest.approx(0.5)
    # By hand: z_i = (y_i - p) / n, PSU totals per stratum, variance = sum n_h/(n_h-1) * sum (z - mean)^2.
    z = (y - 0.5) / 8
    totals = {1: [z[0] + z[1], z[2] + z[3]], 2: [z[4] + z[5], z[6] + z[7]]}
    variance = sum(2 * sum((t - np.mean(ts)) ** 2 for t in ts) for ts in totals.values())
    assert est['se'] == pytest.approx(np.sqrt(variance))
    assert est['lower'] < 0.5 < est['upper']
    assert est['n'] == 8 and est['cases'] == 4


def test_weighted_proportion_domain_and_weights():
    y = np.array([1, 0, 0, 1])
    w = np.array([3.0, 1.0, 1.0, 5.0])
    est = weighted_proportion(y, w, [1, 1, 1, 1], [1, 1, 2, 2], domain=[True, True, False, False])
    assert est['estimate'] == pytest.approx(3 / 4)
    assert est['n'] == 2
    # Missing outcomes leave the domain.
    est = weighted_proportion([1, np.nan, 0, 1], w, [1, 1, 1, 1], [1, 1, 2, 2])
    assert est['estimate'] == pytest.approx(8 / 9) and est['n'] == 3


def test_combined_weights_follow_the_nchs_rules():
    df = pd.DataFrame({'cycle': [1999, 2001, 2003, 2017],
                       'WTMEC2YR': [10.0, 20.0, 30.0, 40.0], 'WTMEC4YR': [6.0, 8.0, np.nan, np.nan]})
    w = combined_weights(df, [1999, 2001, 2003])
    assert list(w) == pytest.approx([6 * 2 / 3, 8 * 2 / 3, 30 / 3, 0.0])
    w = combined_weights(df, [2001, 2017])      # 1999 not pooled: two-year weights
    assert list(w) == pytest.approx([0.0, 10.0, 0.0, 20.0])


def test_nhanes_file_names_per_cycle():
    assert nhanes.file_name('creatinine', 1999) == 'LAB18'
    assert nhanes.file_name('creatinine', 2001) == 'L40_B'
    assert nhanes.file_name('creatinine', 2017) == 'BIOPRO_J'
    assert nhanes.file_name('urine_albumin', 2005) == 'ALB_CR_D'
    assert nhanes.file_name('demographics', 1999) == 'DEMO'
    assert nhanes.mortality_file_name(2017) == 'NHANES_2017_2018_MORT_2019_PUBLIC.dat'


def test_mortality_lines_parse_by_position():
    def line(seqn, elig, mort, ucod, months_int, months_exm):
        text = [' '] * 48
        def put(start, value):
            for i, ch in enumerate(value):
                text[start - 1 + i] = ch
        put(1, f'{seqn:6d}')
        put(15, elig)
        put(16, mort)
        put(17, ucod)
        put(43, months_int)
        put(46, months_exm)
        return ''.join(text)

    parsed = nhanes.parse_mortality_lines([
        line(93705, '1', '1', '009', '120', '118'),
        line(93706, '1', '0', '   ', '200', '199'),
        line(93703, '2', '.', '   ', '   ', '   '),
        '',
    ])
    assert list(parsed['SEQN']) == [93705, 93706, 93703]
    assert parsed.loc[0, 'UCOD_LEADING'] == 9 and parsed.loc[0, 'PERMTH_EXM'] == 118
    assert pd.isna(parsed.loc[1, 'UCOD_LEADING']) and parsed.loc[1, 'MORTSTAT'] == 0
    assert pd.isna(parsed.loc[2, 'MORTSTAT']) and parsed.loc[2, 'ELIGSTAT'] == 2


def test_data_dir_follows_the_data_lake(monkeypatch, tmp_path):
    monkeypatch.setenv('DATA_LAKE_ROOT', str(tmp_path))
    assert nhanes.data_dir() == tmp_path / 'epidemiology' / 'nhanes'
    assert nhanes.data_dir('/somewhere') == nhanes.data_dir('/somewhere')
