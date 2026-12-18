"""
The datasets the harness can prepare, by name. Each module provides ``NAME``, ``download(raw)`` and
``prepare(raw, out)``; ``prepare_data.py`` runs them.
"""

from __future__ import annotations

from types import ModuleType
from typing import Dict

from harness.datasets import ckd_sim, physionet2012, physionet2019

REGISTRY: Dict[str, ModuleType] = {
    physionet2012.NAME: physionet2012,
    physionet2019.NAME: physionet2019,
    ckd_sim.NAME: ckd_sim,
}


def get(name: str) -> ModuleType:
    """The module that prepares dataset ``name``."""
    if name not in REGISTRY:
        raise KeyError(f'unknown dataset {name!r}; known: {sorted(REGISTRY)}')
    return REGISTRY[name]
