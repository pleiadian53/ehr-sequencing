"""
Train, validation and test splits at the subject level, fixed by a hash of the subject id.

Every example of a subject (one per landmark) lands in the same split, so no subject is seen in training and
scored in testing. The split depends only on the id and a salt string, so it is the same in every run and on
every machine without storing a list, and a subject keeps its split when the dataset grows.
"""

from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np

from harness.config import SplitConfig

SPLITS = ('train', 'val', 'test')


def unit_hash(subject_ids: Sequence[str], salt: str) -> np.ndarray:
    """A number in [0, 1) per id, uniform and stable: the first 8 bytes of SHA-1(salt + id)."""
    out = np.empty(len(subject_ids), dtype=np.float64)
    for i, subject in enumerate(subject_ids):
        digest = hashlib.sha1(f'{salt}:{subject}'.encode()).digest()
        out[i] = int.from_bytes(digest[:8], 'big') / 2.0 ** 64
    return out


def assign_splits(subject_ids: Sequence[str], config: SplitConfig) -> np.ndarray:
    """``'train'``, ``'val'`` or ``'test'`` for each id, in the proportions of ``config``."""
    total = config.train + config.val + config.test
    if not np.isclose(total, 1.0):
        raise ValueError(f'split fractions sum to {total}, not 1')
    u = unit_hash(subject_ids, config.salt)
    return np.where(u < config.train, 'train', np.where(u < config.train + config.val, 'val', 'test'))
