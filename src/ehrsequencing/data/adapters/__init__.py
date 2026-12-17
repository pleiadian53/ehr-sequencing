"""
Data adapters for various EHR data sources.

This module provides adapters for loading and normalizing EHR data from
different sources (Synthea, MEDS datasets such as MIMIC-IV, etc.) into a standardized format.
"""

from .base import BaseEHRAdapter, MedicalEvent, PatientInfo
from .synthea import SyntheaAdapter
from .meds import MEDSAdapter, write_meds, write_meds_frame

__all__ = [
    'BaseEHRAdapter',
    'MedicalEvent',
    'PatientInfo',
    'SyntheaAdapter',
    'MEDSAdapter',
    'write_meds',
    'write_meds_frame',
]

# from ehrsequencing.data.adapters.base import DataSourceAdapter
# from ehrsequencing.data.adapters.synthea import SyntheaAdapter
# from ehrsequencing.data.adapters.mimic3 import MIMIC3Adapter
