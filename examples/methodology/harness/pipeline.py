"""
From an experiment configuration to ready inputs: one call that every method script starts with.

``DataBundle.build(config)`` opens the prepared dataset, loads (or builds and caches) the event store, builds
the task's examples with their subject-level split, and fits everything that is learned from data (the
vocabulary, the per-code value scaler, the static-feature scaler) on the training subjects only. The bundle
then hands out any of the three shapes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from harness.canonical import CanonicalDataset
from harness.config import ExperimentConfig
from harness.paths import canonical_dir
from harness.shapes import SequenceDataset, StaticScaler, landmark_features, series, static_matrix
from harness.store import EventStore, ValueScaler, Vocabulary
from harness.tasks import Examples, build_examples


@dataclass
class DataBundle:
    config: ExperimentConfig
    dataset: CanonicalDataset
    store: EventStore
    outcomes: pd.DataFrame
    static: pd.DataFrame
    examples: Examples
    vocabulary: Vocabulary
    scaler: ValueScaler
    static_scaler: StaticScaler

    @classmethod
    def build(cls, config: ExperimentConfig) -> 'DataBundle':
        path = canonical_dir(config.data.dataset, config.data.domain, config.data.root)
        if not (path / 'manifest.json').exists():
            raise FileNotFoundError(f'{path} has no prepared dataset; run prepare_data.py {config.data.dataset}')
        dataset = CanonicalDataset(path)
        store = EventStore.from_canonical(dataset, cache=config.data.cache)
        outcomes = dataset.outcomes()
        static = static_matrix(store, dataset.subjects())
        examples = build_examples(store, outcomes, config.task, config.split)
        train_subjects = np.unique(examples.of('train').subject)
        vocabulary = Vocabulary.fit(store, train_subjects, config.sequence.min_code_count)
        scaler = ValueScaler.fit(store, train_subjects, config.sequence.value_clip)
        static_scaler = StaticScaler.fit(static, train_subjects)
        return cls(config, dataset, store, outcomes, static, examples, vocabulary, scaler, static_scaler)

    @property
    def time_unit(self) -> str:
        return self.dataset.manifest['time_unit']

    def sequences(self, split: str) -> SequenceDataset:
        """Shape 3 for one split."""
        return SequenceDataset(self.store, self.examples.of(split), self.vocabulary, self.scaler,
                               self.static.to_numpy(float), self.static_scaler, self.config.sequence,
                               self.config.task.target_code)

    def features(self, codes: Optional[Sequence[str]] = None) -> pd.DataFrame:
        """Shape 2 for all examples (the ``split`` column says which split each row is in)."""
        return landmark_features(self.store, self.examples, self.config.features, self.static, codes)

    def series(self, code: str, include_future: bool = False) -> pd.DataFrame:
        """Shape 1 for all examples; join on ``example`` to ``self.examples`` for the split and targets."""
        return series(self.store, self.examples, code, include_future)

    def summary(self) -> str:
        counts = {s: int((self.examples.split == s).sum()) for s in ('train', 'val', 'test')}
        return (f'{self.config.data.dataset}: {self.store.n_subjects:,} subjects, {self.store.n_events:,} events, '
                f'{len(self.store.code_names)} codes; task {self.config.task.name}: {len(self.examples):,} '
                f'examples {counts}; vocabulary {self.vocabulary.size} tokens')
