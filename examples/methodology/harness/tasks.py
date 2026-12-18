"""
Tasks: a question asked of every eligible subject at one or more landmarks, with its answer.

An example is (subject, landmark). Its input is everything the subject's record shows at or before the
landmark (``time <= landmark``); its target comes only from after it. A subject is eligible at a landmark when
it is still under observation after the landmark (``end_time > landmark``), has at least
``min_history_events`` events by then, and, for event tasks, has not had the event yet.

Targets by kind (see ``TaskConfig``):

* ``label``: ``label`` (float), from an outcome column.
* ``event``: ``duration`` (time from the landmark to the event or to censoring) and ``event`` (0 censored,
  ``k`` for the ``k``-th of ``event_columns``, so competing events are numbered 1, 2, ...). Censoring is at
  the end of observation or at ``landmark + horizon``, whichever comes first.
* ``value_forecast``: the later observations of ``target_code`` in ``(landmark, landmark + horizon]``, held
  ragged as ``target_offsets`` into ``target_time`` (time after the landmark) and ``target_value``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np
import pandas as pd

from harness.config import SplitConfig, TaskConfig
from harness.splits import assign_splits
from harness.store import EventStore, concat_ranges


@dataclass
class Examples:
    subject: np.ndarray            # (n,) int, index into the store
    landmark: np.ndarray           # (n,) float
    history_start: np.ndarray      # (n,) int, first event index of the subject
    history_end: np.ndarray        # (n,) int, one past the last event at or before the landmark
    split: np.ndarray              # (n,) 'train' / 'val' / 'test'
    targets: Dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.subject)

    def subset(self, mask: np.ndarray) -> 'Examples':
        """The examples where ``mask`` is true (ragged targets are re-indexed)."""
        mask = np.asarray(mask, dtype=bool)
        targets = {k: v[mask] for k, v in self.targets.items()
                   if k not in ('target_offsets', 'target_time', 'target_value')}
        if 'target_offsets' in self.targets:
            off = self.targets['target_offsets']
            starts, stops = off[:-1][mask], off[1:][mask]
            lengths = stops - starts
            index, _ = concat_ranges(starts, stops)
            targets['target_offsets'] = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
            targets['target_time'] = self.targets['target_time'][index]
            targets['target_value'] = self.targets['target_value'][index]
        return Examples(self.subject[mask], self.landmark[mask], self.history_start[mask],
                        self.history_end[mask], self.split[mask], targets)

    def of(self, split: str) -> 'Examples':
        return self.subset(self.split == split)


def build_examples(store: EventStore, outcomes: pd.DataFrame, task: TaskConfig,
                   split: SplitConfig) -> Examples:
    """Every eligible (subject, landmark) of ``task``, with targets and the subject-level split."""
    outcomes = outcomes.set_index('subject_id').reindex(store.subject_ids)
    n = store.n_subjects
    subject = np.tile(np.arange(n), len(task.landmarks))
    landmark = np.repeat(np.asarray(task.landmarks, dtype=np.float64), n)
    end_time = outcomes['end_time'].to_numpy(float)[subject]
    start = store.offsets[subject]
    stop = store.history_end(subject, landmark)

    keep = (end_time > landmark) & (stop - start >= task.min_history_events)
    targets: Dict[str, np.ndarray] = {}

    if task.kind == 'label':
        label = outcomes[task.label_column].to_numpy(float)[subject]
        keep &= np.isfinite(label)
        targets['label'] = label
    elif task.kind == 'event':
        if not task.event_columns:
            raise ValueError('an event task needs event_columns')
        times = np.column_stack([outcomes[c].to_numpy(float)[subject] for c in task.event_columns])
        times = np.where(np.isfinite(times), times, np.inf)
        first = times.min(axis=1)
        keep &= first > landmark                       # the event has not happened yet
        censor = np.minimum(end_time, landmark + task.horizon)
        happened = first <= censor
        targets['duration'] = np.where(happened, first, censor) - landmark
        targets['event'] = np.where(happened, times.argmin(axis=1) + 1, 0).astype(np.int64)
    elif task.kind == 'value_forecast':
        if task.target_code is None:
            raise ValueError('a value_forecast task needs target_code')
        code = store.code_index(task.target_code)
        stop_future = store.history_end(subject, np.minimum(landmark + task.horizon, end_time))
        index, owner = store.gather(stop, stop_future)
        hit = store.codes[index] == code
        index, owner = index[hit], owner[hit]
        counts = np.bincount(owner, minlength=len(subject))
        keep &= counts > 0                             # nothing to score without a later observation
        targets['_owner'] = owner
        targets['_index'] = index
    else:
        raise ValueError(f'unknown task kind {task.kind!r}')

    splits = assign_splits(store.subject_ids, split)[subject]
    if task.kind == 'value_forecast':
        owner, index = targets.pop('_owner'), targets.pop('_index')
        selected = np.flatnonzero(keep)
        new_id = np.full(len(subject), -1)
        new_id[selected] = np.arange(len(selected))
        own = new_id[owner]
        ok = own >= 0
        own, index = own[ok], index[ok]
        order = np.argsort(own, kind='stable')
        own, index = own[order], index[order]
        counts = np.bincount(own, minlength=len(selected))
        examples = Examples(subject[keep], landmark[keep], start[keep], stop[keep], splits[keep])
        examples.targets['target_offsets'] = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        examples.targets['target_time'] = (store.times[index] - examples.landmark[own]).astype(np.float32)
        examples.targets['target_value'] = store.values[index].astype(np.float32)
        return examples
    return Examples(subject[keep], landmark[keep], start[keep], stop[keep], splits[keep],
                    {k: v[keep] for k, v in targets.items()})
