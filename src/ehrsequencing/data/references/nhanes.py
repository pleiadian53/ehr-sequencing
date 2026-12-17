"""
NHANES: real, public reference figures for checking clinical datasets.

The National Health and Nutrition Examination Survey (NHANES) examines a sample of about 10,000 people every two
years, chosen so that, with its weights, it represents the US population. Each participant has one examination:
an interview, a physical exam with blood pressure, and blood and urine tests. The National Center for Health
Statistics links adult participants to the National Death Index, so the public-use linked mortality files say
who died, when (in months after the exam) and of what broad cause, up to 31 December 2019.

NHANES has one visit per person, so it cannot train a sequence model. What it gives is the truth a dataset must
agree with: how common each stage of a disease is at each age, and how much each stage raises the risk of death.
Those are the reference figures the data validity checks compare any dataset with, real or simulated.

Files are downloaded once into the shared data lake (``$DATA_LAKE_ROOT/epidemiology/nhanes``, default
``~/work/data``) and read from there:

    raw/<first year of cycle>/<FILE>.xpt            one SAS transport file per component and cycle
    linked_mortality/NHANES_<years>_MORT_2019_PUBLIC.dat

Only the ten continuous cycles from 1999–2000 to 2017–2018 are used: the 2019–2020 cycle was cut short by the
pandemic, and its participants have no mortality follow-up in the 2019 linkage.
"""

from __future__ import annotations

import logging
import os
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

XPT_URL = 'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt'
MORTALITY_URL = (
    'https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/'
    'NHANES_{year}_{end}_MORT_2019_PUBLIC.dat'
)

# First year of each two-year cycle, and the letter NHANES appends to that cycle's file names.
CYCLES: Dict[int, str] = {
    1999: '', 2001: '_B', 2003: '_C', 2005: '_D', 2007: '_E',
    2009: '_F', 2011: '_G', 2013: '_H', 2015: '_I', 2017: '_J',
}

# The early cycles used different file names for the same laboratory tests.
_EARLY_NAMES = {
    'creatinine': {1999: 'LAB18', 2001: 'L40_B', 2003: 'L40_C'},
    'urine_albumin': {1999: 'LAB16', 2001: 'L16_B', 2003: 'L16_C'},
    'hba1c': {1999: 'LAB10', 2001: 'L10_B', 2003: 'L10_C'},
}
_LATER_STEMS = {'creatinine': 'BIOPRO', 'urine_albumin': 'ALB_CR', 'hba1c': 'GHB'}
COMPONENTS = ['demographics', 'creatinine', 'urine_albumin', 'hba1c', 'diabetes', 'blood_pressure']


def data_dir(root: Optional[str] = None) -> Path:
    """Where NHANES lives: ``root`` if given, else ``$DATA_LAKE_ROOT/epidemiology/nhanes``.

    ``SSLLAB_DATA_ROOT`` is accepted as the older name of ``DATA_LAKE_ROOT``; without either, ``~/work/data``.
    """
    if root is not None:
        return Path(root).expanduser()
    lake = os.environ.get('DATA_LAKE_ROOT') or os.environ.get('SSLLAB_DATA_ROOT') or '~/work/data'
    return Path(lake).expanduser() / 'epidemiology' / 'nhanes'


def file_name(component: str, year: int) -> str:
    """The NHANES file name (without extension) of a component in the cycle starting in ``year``."""
    suffix = CYCLES[year]
    if component == 'demographics':
        return f'DEMO{suffix}'
    if component == 'diabetes':
        return f'DIQ{suffix}'
    if component == 'blood_pressure':
        return f'BPX{suffix}'
    if component in _EARLY_NAMES:
        return _EARLY_NAMES[component].get(year, f'{_LATER_STEMS[component]}{suffix}')
    raise ValueError(f'Unknown component {component!r}; expected one of {COMPONENTS}')


def mortality_file_name(year: int) -> str:
    return f'NHANES_{year}_{year + 1}_MORT_2019_PUBLIC.dat'


def _fetch(url: str, target: Path) -> None:
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + '.part')
    logger.info('Downloading %s', url)
    with urllib.request.urlopen(url, timeout=120) as response, open(partial, 'wb') as out:
        out.write(response.read())
    partial.rename(target)


def download(root: Optional[str] = None, cycles: Iterable[int] = CYCLES) -> Path:
    """Download every component and mortality file for ``cycles`` that is not already present."""
    base = data_dir(root)
    for year in cycles:
        for component in COMPONENTS:
            name = file_name(component, year)
            _fetch(XPT_URL.format(year=year, name=name), base / 'raw' / str(year) / f'{name}.xpt')
        _fetch(MORTALITY_URL.format(year=year, end=year + 1),
               base / 'linked_mortality' / mortality_file_name(year))
    return base


def read_component(component: str, year: int, root: Optional[str] = None) -> pd.DataFrame:
    path = data_dir(root) / 'raw' / str(year) / f'{file_name(component, year)}.xpt'
    return pd.read_sas(path, format='xport')


# Fixed-width layout of the public-use linked mortality files, from NCHS's own read-in program
# (R_ReadInProgramAllSurveys.R, May 2022), as (start, end) character positions, 1-based and inclusive.
MORTALITY_LAYOUT = {
    'SEQN': (1, 6), 'ELIGSTAT': (15, 15), 'MORTSTAT': (16, 16), 'UCOD_LEADING': (17, 19),
    'DIABETES_MCOD': (20, 20), 'HYPERTEN_MCOD': (21, 21),
    'PERMTH_INT': (43, 45), 'PERMTH_EXM': (46, 48),
}


def parse_mortality_lines(lines: List[str]) -> pd.DataFrame:
    """Parse lines of a linked mortality file. Blank or '.' fields become missing."""
    rows = []
    for line in lines:
        if not line.strip():
            continue
        row = {}
        for column, (start, end) in MORTALITY_LAYOUT.items():
            text = line[start - 1:end].strip()
            row[column] = int(text) if text not in ('', '.') else None
        rows.append(row)
    return pd.DataFrame(rows, columns=list(MORTALITY_LAYOUT)).astype('Int64')


def read_mortality(year: int, root: Optional[str] = None) -> pd.DataFrame:
    path = data_dir(root) / 'linked_mortality' / mortality_file_name(year)
    return parse_mortality_lines(path.read_text().splitlines())


def _first_present(df: pd.DataFrame, names: List[str]) -> pd.Series:
    for name in names:
        if name in df:
            return df[name]
    raise KeyError(f'None of {names} in the table')


# NCHS's recommended corrections to make early serum creatinine comparable with the standardized (IDMS-traceable)
# assays of later cycles: 1999–2000 (Selvin et al., Am J Kidney Dis 2007) and 2005–2006 (BIOPRO_D documentation).
# 2001–2004 needed none, and 2007 onward was measured with standardized assays.
CREATININE_CORRECTION = {1999: (1.013, 0.147), 2005: (0.978, -0.016)}


def kidney_table(root: Optional[str] = None, cycles: Iterable[int] = CYCLES) -> pd.DataFrame:
    """One row per examined participant, with what kidney reference figures need.

    Columns: SEQN, cycle, age, female, race_ethnicity (RIDRETH1 code), WTMEC2YR, WTMEC4YR, stratum, psu,
    creatinine (mg/dL, corrected where NCHS recommends it), egfr (CKD-EPI 2021), uacr (mg/g), hba1c (%),
    diabetes (told by a doctor, or HbA1c ≥ 6.5%), sbp (mean of the available systolic readings, mmHg), and the
    linked mortality fields: eligible, died, months (exam to death or 31 Dec 2019), cause (UCOD_LEADING code).
    """
    from ehrsequencing.clinical.kidney import egfr_ckd_epi_2021

    frames = []
    for year in cycles:
        demo = read_component('demographics', year, root)
        demo = demo[demo['RIDSTATR'] == 2]   # examined, not only interviewed
        table = pd.DataFrame({
            'SEQN': demo['SEQN'].astype('int64'),
            'cycle': year,
            'age': demo['RIDAGEYR'],
            'female': demo['RIAGENDR'] == 2,
            'race_ethnicity': demo['RIDRETH1'],
            'WTMEC2YR': demo['WTMEC2YR'],
            'WTMEC4YR': demo['WTMEC4YR'] if 'WTMEC4YR' in demo else np.nan,
            'stratum': demo['SDMVSTRA'].astype('int64'),
            'psu': demo['SDMVPSU'].astype('int64'),
        })

        chem = read_component('creatinine', year, root)
        chem = pd.DataFrame({'SEQN': chem['SEQN'].astype('int64'),
                             'creatinine': _first_present(chem, ['LBXSCR', 'LBDSCR'])})
        if year in CREATININE_CORRECTION:
            slope, intercept = CREATININE_CORRECTION[year]
            chem['creatinine'] = intercept + slope * chem['creatinine']

        urine = read_component('urine_albumin', year, root)
        urine = pd.DataFrame({'SEQN': urine['SEQN'].astype('int64'),
                              'uacr': urine['URXUMA'] / urine['URXUCR'] * 100})   # mg/L ÷ mg/dL → mg/g

        ghb = read_component('hba1c', year, root)
        ghb = pd.DataFrame({'SEQN': ghb['SEQN'].astype('int64'), 'hba1c': ghb['LBXGH']})

        diq = read_component('diabetes', year, root)
        diq = pd.DataFrame({'SEQN': diq['SEQN'].astype('int64'), 'told_diabetes': diq['DIQ010'] == 1})

        bpx = read_component('blood_pressure', year, root)
        readings = [c for c in ('BPXSY1', 'BPXSY2', 'BPXSY3', 'BPXSY4') if c in bpx]
        bpx = pd.DataFrame({'SEQN': bpx['SEQN'].astype('int64'),
                            'sbp': bpx[readings].replace(0, np.nan).mean(axis=1)})

        mort = read_mortality(year, root)
        mort = pd.DataFrame({
            'SEQN': mort['SEQN'].astype('int64'),
            'eligible': mort['ELIGSTAT'] == 1,
            'died': mort['MORTSTAT'] == 1,
            'months': mort['PERMTH_EXM'].astype('float'),
            'cause': mort['UCOD_LEADING'],
        })

        for part in (chem, urine, ghb, diq, bpx, mort):
            table = table.merge(part, on='SEQN', how='left')
        frames.append(table)

    out = pd.concat(frames, ignore_index=True)
    out['egfr'] = egfr_ckd_epi_2021(out['creatinine'], out['age'], out['female'])
    told = out['told_diabetes'].astype('boolean')
    diabetes = told.fillna(False) | (out['hba1c'] >= 6.5)
    diabetes[told.isna() & out['hba1c'].isna()] = pd.NA
    out['diabetes'] = diabetes
    out['eligible'] = out['eligible'].fillna(False).astype(bool)
    out['died'] = out['died'].fillna(False).astype(bool)
    return out.drop(columns=['told_diabetes'])
