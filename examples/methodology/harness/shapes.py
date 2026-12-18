"""
The three shapes in which methods take a subject's history (01a of the methods tour), built from one set of
examples so that every method sees exactly the same subjects, landmarks and targets.

Shape 1, ``series``
    The past (time, value) pairs of one code, for example every heart rate before the landmark. What a
    mixed-effects model, a Gaussian process or a Kalman smoother reads.
Shape 2, ``landmark_features``
    One row of summary numbers per example: for each selected code its last value, mean, minimum, maximum,
    spread, count, slope and time since last observation, plus the static features. What gradient-boosted
    trees, a Cox model or a risk equation read.
Shape 3, ``SequenceDataset``
    The ordered list of (time, code, value) before the landmark, as padded tensors. What recurrent networks,
    transformers and continuous-time models read.

All times are relative to the landmark: history times are how long before the landmark the event happened
(so 0 is "at the landmark"), and forecast targets are how long after it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from harness.config import FeatureConfig, SequenceConfig
from harness.store import EventStore, ValueScaler, Vocabulary, concat_ranges
from harness.tasks import Examples

RAGGED_TARGETS = ('target_offsets', 'target_time', 'target_value')


# ------------------------------------------------------------------------------------------------- static
@dataclass
class StaticScaler:
    """Standardizes static features with training means and spreads; missing values become 0 plus a flag."""

    columns: List[str]
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, static: pd.DataFrame, rows: np.ndarray) -> 'StaticScaler':
        values = static.to_numpy(float)[rows]
        mean = np.nanmean(values, axis=0) if len(values) else np.zeros(static.shape[1])
        std = np.nanstd(values, axis=0) if len(values) else np.ones(static.shape[1])
        mean = np.where(np.isfinite(mean), mean, 0.0)
        std = np.where(np.isfinite(std) & (std > 1e-8), std, 1.0)
        return cls(list(static.columns), mean, std)

    def transform(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        missing = ~np.isfinite(values)
        z = np.where(missing, 0.0, (values - self.mean) / self.std)
        return z.astype(np.float32), missing


def static_matrix(store: EventStore, subjects: pd.DataFrame) -> pd.DataFrame:
    """Numeric static features in store order (one row per store subject)."""
    table = subjects.set_index('subject_id').reindex(store.subject_ids)
    return table.select_dtypes(include=[np.number, bool]).astype(float)


# ------------------------------------------------------------------------------------------------- shape 1
def series(store: EventStore, examples: Examples, code: str, include_future: bool = False) -> pd.DataFrame:
    """
    Shape 1: one row per observation of ``code`` before each example's landmark, with columns ``example``,
    ``subject_id``, ``time`` (relative to the landmark, so negative) and ``value``. With ``include_future``,
    the observations after the landmark (to the end of the record) are added with ``future`` = True; they are
    for plotting and checking only, never inputs.
    """
    target = store.code_index(code)
    stops = store.offsets[examples.subject + 1] if include_future else examples.history_end
    index, owner = concat_ranges(examples.history_start, stops)
    hit = store.codes[index] == target
    index, owner = index[hit], owner[hit]
    time = store.times[index] - examples.landmark[owner]
    out = pd.DataFrame({'example': owner, 'subject_id': store.subject_ids[examples.subject[owner]],
                        'time': time.astype(np.float64), 'value': store.values[index].astype(np.float64)})
    if include_future:
        out['future'] = out['time'] > 0
    return out


# ------------------------------------------------------------------------------------------------- shape 2
def select_codes(store: EventStore, examples: Examples, config: FeatureConfig) -> List[str]:
    """The codes to summarize: ``config.codes``, else the ``top_k`` most frequent in training histories."""
    if config.codes is not None:
        return list(config.codes)
    train = examples.of('train')
    index, _ = concat_ranges(train.history_start, train.history_end)
    counts = np.bincount(store.codes[index], minlength=len(store.code_names))
    top = np.argsort(-counts, kind='stable')[:config.top_k]
    return [store.code_names[c] for c in top if counts[c] > 0]


def landmark_features(store: EventStore, examples: Examples, config: FeatureConfig,
                      static: Optional[pd.DataFrame] = None, codes: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """
    Shape 2: one row per example. For each code and aggregation a column ``<code>__<aggregation>``:

    ``last``, ``mean``, ``min``, ``max``, ``std``: of the values before the landmark;
    ``count``: number of events (with or without a value);
    ``slope``: least-squares slope of value against time (per unit of time), missing with fewer than two times;
    ``time_since_last``: how long before the landmark the last event was.

    Static features (raw, missing kept) are appended. Missing summaries stay missing: tree models use that,
    and other models must decide how to fill it.
    """
    codes = list(codes) if codes is not None else select_codes(store, examples, config)
    local = np.full(len(store.code_names), -1, dtype=np.int64)
    for k, name in enumerate(codes):
        local[store.code_index(name)] = k
    starts = examples.history_start
    if config.window is not None:
        starts = store.history_end(examples.subject, examples.landmark - config.window)
    index, owner = concat_ranges(starts, examples.history_end)
    code = local[store.codes[index]]
    keep = code >= 0
    index, owner, code = index[keep], owner[keep], code[keep]
    frame = pd.DataFrame({'key': owner * len(codes) + code,
                          't': (store.times[index] - examples.landmark[owner]).astype(np.float64),
                          'v': store.values[index].astype(np.float64)})
    frame['tt'] = frame['t'] ** 2
    frame['tv'] = frame['t'] * frame['v']
    grouped = frame.groupby('key', sort=True)
    stats = pd.DataFrame({'count': grouped.size(), 'last': grouped['v'].last(), 'mean': grouped['v'].mean(),
                          'min': grouped['v'].min(), 'max': grouped['v'].max(), 'std': grouped['v'].std(),
                          'time_since_last': -grouped['t'].max()})
    if 'slope' in config.aggregations:
        valued = frame.dropna(subset=['v']).groupby('key')
        n, st, sv = valued.size(), valued['t'].sum(), valued['v'].sum()
        stt, stv = valued['tt'].sum(), valued['tv'].sum()
        denominator = n * stt - st ** 2
        stats['slope'] = ((n * stv - st * sv) / denominator.where(denominator > 1e-12)).reindex(stats.index)

    rows = stats.index.to_numpy() // len(codes)
    cols = stats.index.to_numpy() % len(codes)
    out: Dict[str, np.ndarray] = {}
    for aggregation in config.aggregations:
        matrix = np.full((len(examples), len(codes)), np.nan)
        if aggregation == 'count':
            matrix[:] = 0.0
        matrix[rows, cols] = stats[aggregation].to_numpy(float)
        for k, name in enumerate(codes):
            out[f'{name}__{aggregation}'] = matrix[:, k]
    table = pd.DataFrame(out)
    if static is not None:
        table = pd.concat([table, static.iloc[examples.subject].reset_index(drop=True)], axis=1)
    table.insert(0, 'split', examples.split)
    table.insert(0, 'landmark', examples.landmark)
    table.insert(0, 'subject_id', store.subject_ids[examples.subject])
    return table


# ------------------------------------------------------------------------------------------------- shape 3
class SequenceDataset(Dataset):
    """
    Shape 3: example ``k`` is the last ``max_len`` events at or before its landmark, as arrays:

    ``time`` (how long before the landmark, divided by ``time_scale``), ``token`` (vocabulary id), ``value``
    (standardized per code, 0 when absent), ``has_value``; the static features and their missing flags; and
    the task's targets (``label``; ``duration`` and ``event``; or the later observations ``target_time``,
    ``target_value`` and ``target_z``, the value standardized with the target code's training mean and spread).
    ``collate`` pads a batch to its longest sequence.
    """

    def __init__(self, store: EventStore, examples: Examples, vocabulary: Vocabulary, scaler: ValueScaler,
                 static: np.ndarray, static_scaler: StaticScaler, config: SequenceConfig,
                 target_code: Optional[str] = None):
        self.store = store
        self.examples = examples
        self.vocabulary = vocabulary
        self.scaler = scaler
        self.static_z, self.static_missing = static_scaler.transform(static[examples.subject])
        self.config = config
        self.target_code = store.code_index(target_code) if target_code is not None else None

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, k: int) -> Dict[str, np.ndarray]:
        ex, store = self.examples, self.store
        stop = int(ex.history_end[k])
        start = max(int(ex.history_start[k]), stop - self.config.max_len)
        codes = np.asarray(store.codes[start:stop])
        value, has_value = self.scaler.transform(codes, np.asarray(store.values[start:stop]))
        item = {
            'time': ((ex.landmark[k] - np.asarray(store.times[start:stop])) / self.config.time_scale).astype(np.float32),
            'token': self.vocabulary.token_of_code[codes],
            'value': value,
            'has_value': has_value,
            'static': self.static_z[k],
            'static_missing': self.static_missing[k],
            'example': np.int64(k),
        }
        for name, target in ex.targets.items():
            if name not in RAGGED_TARGETS:
                item[name] = target[k]
        if 'target_offsets' in ex.targets:
            a, b = ex.targets['target_offsets'][k], ex.targets['target_offsets'][k + 1]
            y = ex.targets['target_value'][a:b]
            item['target_time'] = (ex.targets['target_time'][a:b] / self.config.time_scale).astype(np.float32)
            item['target_value'] = y
            item['target_z'] = ((y - self.scaler.mean[self.target_code]) / self.scaler.std[self.target_code]
                                ).astype(np.float32)
        return item


def _pad(arrays: Sequence[np.ndarray], dtype: torch.dtype, fill=0) -> torch.Tensor:
    longest = max((len(a) for a in arrays), default=0)
    out = torch.full((len(arrays), max(longest, 1)), fill, dtype=dtype)
    for i, a in enumerate(arrays):
        if len(a):
            out[i, :len(a)] = torch.as_tensor(np.asarray(a))
    return out


def collate(items: List[Dict[str, np.ndarray]]) -> Dict[str, torch.Tensor]:
    """Pad a list of ``SequenceDataset`` items to the longest sequence (and longest target list) in the batch."""
    batch = {
        'time': _pad([i['time'] for i in items], torch.float32),
        'token': _pad([i['token'] for i in items], torch.long, Vocabulary.PAD),
        'value': _pad([i['value'] for i in items], torch.float32),
        'has_value': _pad([i['has_value'] for i in items], torch.bool, False),
        'length': torch.tensor([len(i['token']) for i in items], dtype=torch.long),
        'static': torch.as_tensor(np.stack([i['static'] for i in items])),
        'static_missing': torch.as_tensor(np.stack([i['static_missing'] for i in items])),
        'example': torch.tensor([i['example'] for i in items], dtype=torch.long),
    }
    batch['mask'] = torch.arange(batch['token'].shape[1])[None, :] < batch['length'][:, None]
    first = items[0]
    if 'label' in first:
        batch['label'] = torch.tensor([i['label'] for i in items], dtype=torch.float32)
    if 'duration' in first:
        batch['duration'] = torch.tensor([i['duration'] for i in items], dtype=torch.float32)
        batch['event'] = torch.tensor([i['event'] for i in items], dtype=torch.long)
    if 'target_time' in first:
        for name in ('target_time', 'target_value', 'target_z'):
            batch[name] = _pad([i[name] for i in items], torch.float32)
        lengths = torch.tensor([len(i['target_time']) for i in items])
        batch['target_mask'] = torch.arange(batch['target_time'].shape[1])[None, :] < lengths[:, None]
    return batch
