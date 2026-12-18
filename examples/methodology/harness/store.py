"""
The event store: a prepared dataset held as flat arrays, indexed by subject.

All events of all subjects sit in four parallel arrays, sorted by subject and then time:

* ``times`` (float32), ``codes`` (int32, an index into ``code_names``), ``values`` (float32, NaN when the event
  has no number);
* ``offsets`` (int64, length ``n_subjects + 1``): the events of subject ``i`` are ``offsets[i]:offsets[i + 1]``.

This is the layout that scales. Reading one subject's history up to a landmark is two array lookups and a
binary search, not a filter over a table, and the arrays can be memory-mapped from disk, so a dataset larger
than memory still works: the operating system pages in only what is read. The arrays are written once next to
the canonical tables (``cache/``) and reused.

The store also learns, from the training subjects only, the two things a model needs that must not peek at
validation or test data: a ``Vocabulary`` (which codes become tokens) and a ``ValueScaler`` (per-code mean
and spread used to standardize values).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq

from harness.canonical import CanonicalDataset

CACHE_VERSION = 1


def concat_ranges(starts: np.ndarray, stops: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    The integers of every range ``starts[k]:stops[k]``, concatenated, and for each the range number ``k``;
    vectorized, so it costs one pass over the output however many ranges there are.
    """
    starts = np.asarray(starts, dtype=np.int64)
    lengths = np.maximum(np.asarray(stops, dtype=np.int64) - starts, 0)
    total = int(lengths.sum())
    owner = np.repeat(np.arange(len(lengths)), lengths)
    first = np.repeat(np.cumsum(lengths) - lengths, lengths)
    return np.repeat(starts, lengths) + (np.arange(total) - first), owner


@dataclass
class EventStore:
    subject_ids: np.ndarray        # (n_subjects,) str
    offsets: np.ndarray            # (n_subjects + 1,) int64
    times: np.ndarray              # (n_events,) float32
    codes: np.ndarray              # (n_events,) int32
    values: np.ndarray             # (n_events,) float32
    code_names: list

    # ------------------------------------------------------------------------------------------- building
    @classmethod
    def from_canonical(cls, dataset: CanonicalDataset, cache: bool = True) -> 'EventStore':
        """Build from ``events.parquet``, or load the cached arrays (memory-mapped) if present and current."""
        cache_dir = dataset.path / 'cache'
        if cache and (cache_dir / 'store.json').exists():
            meta = json.loads((cache_dir / 'store.json').read_text())
            source = (dataset.path / 'events.parquet').stat().st_mtime
            if meta.get('version') == CACHE_VERSION and meta.get('source_mtime') == source:
                return cls.load(cache_dir)
        store = cls._build(dataset.path / 'events.parquet')
        if cache:
            store.save(cache_dir, source_mtime=(dataset.path / 'events.parquet').stat().st_mtime)
            return cls.load(cache_dir)
        return store

    @classmethod
    def _build(cls, events_path: Path) -> 'EventStore':
        table = pq.read_table(events_path)
        subject = table.column('subject_id').combine_chunks().dictionary_encode()
        code = table.column('code').combine_chunks().dictionary_encode()
        subject_index = subject.indices.to_numpy().astype(np.int64)
        if np.any(np.diff(subject_index) < 0):
            raise ValueError('events.parquet is not sorted by subject; rebuild it with write_canonical')
        n_subjects = len(subject.dictionary)
        offsets = np.zeros(n_subjects + 1, dtype=np.int64)
        np.add.at(offsets, subject_index + 1, 1)
        offsets = np.cumsum(offsets)
        return cls(subject_ids=np.asarray(subject.dictionary.to_pylist(), dtype=object),
                   offsets=offsets,
                   times=table.column('time').to_numpy().astype(np.float32),
                   codes=code.indices.to_numpy().astype(np.int32),
                   values=table.column('value').to_numpy(zero_copy_only=False).astype(np.float32),
                   code_names=code.dictionary.to_pylist())

    def save(self, directory: Path, source_mtime: float = 0.0) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for name in ('offsets', 'times', 'codes', 'values'):
            np.save(directory / f'{name}.npy', getattr(self, name))
        (directory / 'store.json').write_text(json.dumps({
            'version': CACHE_VERSION, 'source_mtime': source_mtime,
            'subject_ids': list(map(str, self.subject_ids)), 'code_names': self.code_names}))

    @classmethod
    def load(cls, directory: Path, mmap: bool = True) -> 'EventStore':
        meta = json.loads((directory / 'store.json').read_text())
        mode = 'r' if mmap else None
        arrays = {name: np.load(directory / f'{name}.npy', mmap_mode=mode)
                  for name in ('offsets', 'times', 'codes', 'values')}
        return cls(subject_ids=np.asarray(meta['subject_ids'], dtype=object), code_names=meta['code_names'],
                   **arrays)

    # ------------------------------------------------------------------------------------------- reading
    @property
    def n_subjects(self) -> int:
        return len(self.subject_ids)

    @property
    def n_events(self) -> int:
        return len(self.times)

    def index_of(self) -> Dict[str, int]:
        return {s: i for i, s in enumerate(self.subject_ids)}

    def code_index(self, name: str) -> int:
        return self.code_names.index(name)

    def _sort_key(self) -> Tuple[np.ndarray, float, float]:
        """(subject, time) folded into one float64 that is sorted across the whole array, built once."""
        if getattr(self, '_key', None) is None:
            low = float(self.times.min()) if self.n_events else 0.0
            span = float(self.times.max()) - low + 1.0 if self.n_events else 1.0
            owner = np.repeat(np.arange(self.n_subjects, dtype=np.float64), np.diff(self.offsets))
            object.__setattr__(self, '_key', (owner * span + (self.times.astype(np.float64) - low), low, span))
        return self._key

    def history_end(self, subject: np.ndarray, landmark: np.ndarray) -> np.ndarray:
        """
        For each (subject index, landmark), the end of that subject's events with time <= landmark, as an
        index into the event arrays; one vectorized binary search over all examples at once.
        """
        subject = np.asarray(subject, dtype=np.int64)
        landmark = np.asarray(landmark, dtype=np.float64)
        key, low, span = self._sort_key()
        clipped = np.clip(landmark - low, -0.5, span - 0.5)   # stay inside the subject's own block of keys
        return np.searchsorted(key, subject * span + clipped, side='right')

    def gather(self, starts: np.ndarray, stops: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Event indices of the ranges ``starts[k]:stops[k]``, concatenated, and the range number of each."""
        return concat_ranges(starts, stops)


@dataclass
class Vocabulary:
    """Store code index → model token id. Token 0 is padding, 1 is unknown; known codes get 2, 3, ..."""

    token_of_code: np.ndarray      # (n_codes,) int64
    names: list                    # token id → code name (with '<pad>', '<unk>')

    PAD = 0
    UNK = 1

    @property
    def size(self) -> int:
        return len(self.names)

    @classmethod
    def fit(cls, store: EventStore, subjects: Sequence[int], min_count: int) -> 'Vocabulary':
        starts, stops = store.offsets[np.asarray(subjects)], store.offsets[np.asarray(subjects) + 1]
        index, _ = store.gather(starts, stops)
        counts = np.bincount(store.codes[index], minlength=len(store.code_names))
        kept = np.flatnonzero(counts >= min_count)
        kept = kept[np.argsort(-counts[kept], kind='stable')]
        token = np.full(len(store.code_names), cls.UNK, dtype=np.int64)
        token[kept] = np.arange(2, 2 + len(kept))
        return cls(token, ['<pad>', '<unk>'] + [store.code_names[c] for c in kept])


@dataclass
class ValueScaler:
    """Per-code mean and standard deviation of the values in training subjects; standardizes and clips."""

    mean: np.ndarray               # (n_codes,)
    std: np.ndarray                # (n_codes,)
    clip: float = 5.0

    @classmethod
    def fit(cls, store: EventStore, subjects: Sequence[int], clip: float = 5.0) -> 'ValueScaler':
        starts, stops = store.offsets[np.asarray(subjects)], store.offsets[np.asarray(subjects) + 1]
        index, _ = store.gather(starts, stops)
        codes, values = store.codes[index], store.values[index].astype(np.float64)
        ok = np.isfinite(values)
        n = len(store.code_names)
        count = np.bincount(codes[ok], minlength=n)
        total = np.bincount(codes[ok], weights=values[ok], minlength=n)
        mean = np.divide(total, count, out=np.zeros(n), where=count > 0)
        square = np.bincount(codes[ok], weights=(values[ok] - mean[codes[ok]]) ** 2, minlength=n)
        std = np.sqrt(np.divide(square, np.maximum(count - 1, 1), out=np.ones(n), where=count > 1))
        std[std < 1e-8] = 1.0
        return cls(mean.astype(np.float32), std.astype(np.float32), clip)

    def transform(self, codes: np.ndarray, values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Standardized, clipped values (0 where there is no value) and a has-value mask."""
        has = np.isfinite(values)
        z = np.where(has, (values - self.mean[codes]) / self.std[codes], 0.0)
        return np.clip(z, -self.clip, self.clip).astype(np.float32), has

    def inverse(self, code: int, z: np.ndarray) -> np.ndarray:
        return z * self.std[code] + self.mean[code]
