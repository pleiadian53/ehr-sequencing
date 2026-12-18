"""Contracts of the harness: correct indexing, no leakage across the landmark or across splits, right metrics."""

import numpy as np
import pandas as pd
import pytest
import torch

from harness import metrics
from harness.config import (ExperimentConfig, FeatureConfig, SequenceConfig, SplitConfig, TaskConfig,
                            TrainConfig, load_config)
from harness.pipeline import DataBundle
from harness.shapes import collate, landmark_features, series
from harness.splits import assign_splits
from harness.store import EventStore, Vocabulary, concat_ranges
from harness.tasks import build_examples
from harness.training import Trainer


def store_of(canonical, cache=True):
    dataset, _ = canonical
    return EventStore.from_canonical(dataset, cache=cache)


# ------------------------------------------------------------------------------------------------- store
def test_store_offsets_and_cache_roundtrip(canonical):
    built = store_of(canonical, cache=False)
    cached = store_of(canonical, cache=True)          # writes then memory-maps the cache
    again = store_of(canonical, cache=True)           # reads the cache
    for other in (cached, again):
        assert list(other.subject_ids) == list(built.subject_ids)
        for name in ('offsets', 'times', 'codes', 'values'):
            np.testing.assert_array_equal(np.asarray(getattr(other, name)), getattr(built, name))
    events = canonical[0].events()
    assert built.n_events == len(events)
    sizes = events.groupby('subject_id').size().reindex(built.subject_ids).to_numpy()
    np.testing.assert_array_equal(np.diff(built.offsets), sizes)


def test_history_end_matches_brute_force(canonical):
    store = store_of(canonical)
    rng = np.random.default_rng(0)
    subject = rng.integers(0, store.n_subjects, 500)
    landmark = rng.choice([-5.0, 0.0, 1.0, 2.0, 2.5, 5.0, 6.0, 9.99, 10.0, 50.0], 500)
    got = store.history_end(subject, landmark)
    for i, t, end in zip(subject, landmark, got):
        a, b = store.offsets[i], store.offsets[i + 1]
        assert end == a + np.sum(np.asarray(store.times[a:b]) <= t)


def test_concat_ranges():
    index, owner = concat_ranges(np.array([5, 0, 3]), np.array([7, 0, 6]))
    np.testing.assert_array_equal(index, [5, 6, 3, 4, 5])
    np.testing.assert_array_equal(owner, [0, 0, 2, 2, 2])


# ------------------------------------------------------------------------------------------------- tasks
def test_label_task_eligibility_and_no_leakage(canonical):
    store = store_of(canonical)
    outcomes = canonical[0].outcomes()
    task = TaskConfig(name='t', kind='label', landmarks=[4.0, 8.0], label_column='label')
    ex = build_examples(store, outcomes, task, SplitConfig())
    end = outcomes.set_index('subject_id')['end_time'].reindex(store.subject_ids).to_numpy()
    assert np.all(end[ex.subject] > ex.landmark)                  # still observed after the landmark
    assert np.sum(ex.landmark == 8.0) == 20                       # only even subjects (end 10) at hour 8
    for k in range(len(ex)):
        times = np.asarray(store.times[ex.history_start[k]:ex.history_end[k]])
        assert times.max() <= ex.landmark[k]
        nxt = ex.history_end[k]
        if nxt < store.offsets[ex.subject[k] + 1]:
            assert store.times[nxt] > ex.landmark[k]               # the first excluded event is after it
    # the same subject is in the same split at every landmark
    split = pd.Series(ex.split).groupby(ex.subject).nunique()
    assert split.max() == 1


def test_event_task_competing_and_censoring(canonical):
    store = store_of(canonical)
    task = TaskConfig(name='e', kind='event', landmarks=[4.0], horizon=5.0,
                      event_columns=['event_time', 'other_time'])
    ex = build_examples(store, canonical[0].outcomes(), task, SplitConfig())
    for k in range(len(ex)):
        i = int(store.subject_ids[ex.subject[k]][1:])
        end = 10.0 if i % 2 == 0 else 6.0
        ev = 7.0 if i % 3 == 0 else np.inf
        other = 8.0 if i % 5 == 0 else np.inf
        first = min(ev, other)
        censor = min(end, 4.0 + 5.0)
        if first <= censor:
            assert ex.targets['event'][k] == (1 if ev <= other else 2)
            assert ex.targets['duration'][k] == pytest.approx(first - 4.0)
        else:
            assert ex.targets['event'][k] == 0
            assert ex.targets['duration'][k] == pytest.approx(censor - 4.0)


def test_value_forecast_targets(canonical):
    store = store_of(canonical)
    task = TaskConfig(name='f', kind='value_forecast', landmarks=[4.0], horizon=3.0, target_code='A')
    ex = build_examples(store, canonical[0].outcomes(), task, SplitConfig())
    off = ex.targets['target_offsets']
    for k in range(len(ex)):
        i = int(store.subject_ids[ex.subject[k]][1:])
        end = 10.0 if i % 2 == 0 else 6.0
        expected_t = np.arange(5.0, min(4.0 + 3.0, end) + 1)
        got_t = ex.targets['target_time'][off[k]:off[k + 1]] + 4.0
        np.testing.assert_allclose(got_t, expected_t)
        np.testing.assert_allclose(ex.targets['target_value'][off[k]:off[k + 1]], i + expected_t)
    # subsetting keeps ragged targets aligned
    sub = ex.subset(np.arange(len(ex)) % 2 == 0)
    k0 = 1
    np.testing.assert_allclose(sub.targets['target_value'][sub.targets['target_offsets'][k0]:
                                                           sub.targets['target_offsets'][k0 + 1]],
                               ex.targets['target_value'][off[2]:off[3]])


def test_splits_stable_and_proportional():
    ids = [f'id{i}' for i in range(20000)]
    a = assign_splits(ids, SplitConfig())
    b = assign_splits(list(reversed(ids)), SplitConfig())[::-1]
    np.testing.assert_array_equal(a, b)
    share = pd.Series(a).value_counts(normalize=True)
    assert share['train'] == pytest.approx(0.70, abs=0.01)
    assert share['test'] == pytest.approx(0.15, abs=0.01)


# ------------------------------------------------------------------------------------------------- shapes
def bundle_for(canonical, task, **sections):
    dataset, root = canonical
    cfg = ExperimentConfig(task=task, **sections)
    cfg.data.dataset, cfg.data.root = 'toy', str(root)
    return DataBundle.build(cfg)


def test_series_is_history_only(canonical):
    b = bundle_for(canonical, TaskConfig(name='t', kind='label', landmarks=[4.0], label_column='label'))
    s = b.series('A')
    assert (s['time'] <= 0).all()
    assert s.groupby('example').size().eq(4).all()                # hours 1..4
    future = b.series('A', include_future=True)
    assert future['future'].any() and (future.loc[future['future'], 'time'] > 0).all()


def test_landmark_features_match_brute_force(canonical):
    b = bundle_for(canonical, TaskConfig(name='t', kind='label', landmarks=[4.0], label_column='label'))
    table = b.features(codes=['A', 'B'])
    row = table[table['subject_id'] == 's6'].iloc[0]
    values = 6 + np.arange(1, 5.0)
    assert row['A__last'] == pytest.approx(values[-1])
    assert row['A__mean'] == pytest.approx(values.mean())
    assert row['A__slope'] == pytest.approx(1.0)
    assert row['A__count'] == 4 and row['B__count'] == 1          # B at hour 2 only (5 is after the landmark)
    assert row['A__time_since_last'] == pytest.approx(0.0)
    assert row['B__time_since_last'] == pytest.approx(2.0)
    assert np.isnan(row['B__mean'])
    assert row['age'] == 46.0


def test_sequences_keep_most_recent_and_pad(canonical):
    task = TaskConfig(name='t', kind='label', landmarks=[8.0], label_column='label')
    b = bundle_for(canonical, task, sequence=SequenceConfig(max_len=5, min_code_count=1))
    ds = b.sequences('train')
    item = ds[0]
    assert len(item['token']) == 5
    assert np.all(item['time'] >= 0) and item['time'].min() == 0.0  # the event at the landmark is included
    batch = collate([ds[k] for k in range(len(ds))])
    assert batch['token'].shape[1] == 5
    assert torch.equal(batch['mask'].sum(1), batch['length'])
    assert (batch['token'][~batch['mask']] == Vocabulary.PAD).all()


def test_vocabulary_and_scaler_use_training_subjects_only(canonical):
    task = TaskConfig(name='t', kind='label', landmarks=[4.0], label_column='label')
    b = bundle_for(canonical, task, sequence=SequenceConfig(min_code_count=1))
    train_subjects = set(b.store.subject_ids[np.unique(b.examples.of('train').subject)])
    has_rare = {f's{i}' for i in range(0, 40, 4)}
    rare = b.store.code_index('R')
    if has_rare & train_subjects:
        assert b.vocabulary.token_of_code[rare] >= 2
    else:
        assert b.vocabulary.token_of_code[rare] == Vocabulary.UNK
    a = b.store.code_index('A')
    train_values = [i + t for i in range(40) if f's{i}' in train_subjects
                    for t in range(1, (10 if i % 2 == 0 else 6) + 1)]
    assert b.scaler.mean[a] == pytest.approx(np.mean(train_values), rel=1e-5)


def test_forecast_batch_has_targets(canonical):
    task = TaskConfig(name='f', kind='value_forecast', landmarks=[4.0], horizon=4.0, target_code='A')
    b = bundle_for(canonical, task)
    batch = collate([b.sequences('train')[k] for k in range(4)])
    assert batch['target_time'].shape == batch['target_mask'].shape
    assert (batch['target_time'][batch['target_mask']] > 0).all()
    a = b.store.code_index('A')
    z = (batch['target_value'] - b.scaler.mean[a]) / b.scaler.std[a]
    torch.testing.assert_close(z[batch['target_mask']], batch['target_z'][batch['target_mask']])


# ------------------------------------------------------------------------------------------------- metrics
def test_crps_forms_agree():
    rng = np.random.default_rng(1)
    y = rng.normal(size=400)
    mu, sigma = rng.normal(size=400), rng.uniform(0.5, 2.0, 400)
    samples = mu[:, None] + sigma[:, None] * rng.normal(size=(400, 4000))
    assert metrics.crps_samples(y, samples) == pytest.approx(metrics.crps_gaussian(y, mu, sigma), rel=0.02)
    levels = np.linspace(0.01, 0.99, 99)
    from scipy.stats import norm
    q = mu[:, None] + sigma[:, None] * norm.ppf(levels)[None, :]
    assert metrics.crps_quantiles(y, q, levels) == pytest.approx(metrics.crps_gaussian(y, mu, sigma), rel=0.03)
    # a point forecast's CRPS is its absolute error
    assert metrics.crps_samples(y, mu[:, None]) == pytest.approx(metrics.mae(y, mu))


def test_coverage_and_concordance():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert metrics.interval_coverage(y, y - 1, y + 1) == 1.0
    assert metrics.interval_coverage(y, y + 0.5, y + 1) == 0.0
    duration = np.array([1.0, 2.0, 3.0, 4.0])
    event = np.ones(4)
    assert metrics.concordance_index(duration, event, -duration) == pytest.approx(1.0)
    assert metrics.concordance_index(duration, event, duration) == pytest.approx(0.0)


# ------------------------------------------------------------------------------------------------- config
def test_config_overrides(tmp_path):
    path = tmp_path / 'c.yaml'
    path.write_text('task:\n  kind: event\n  event_columns: [x]\nmodel:\n  d_model: 64\n')
    cfg = load_config(path, ['train.batch_size=512', 'model.d_model=128', 'task.landmarks=[12, 24]'])
    assert cfg.train.batch_size == 512 and cfg.model['d_model'] == 128
    assert cfg.task.kind == 'event' and cfg.task.landmarks == [12, 24]
    with pytest.raises(KeyError):
        load_config(path, ['train.no_such_field=1'])


# ------------------------------------------------------------------------------------------------- training
class TinyRegressor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)

    def forward(self, batch):
        return {'loss': torch.nn.functional.mse_loss(self.linear(batch['x']).squeeze(-1), batch['y'])}

    def predict(self, batch):
        return {'y_hat': self.linear(batch['x']).squeeze(-1)}


def test_trainer_learns_and_checkpoints(tmp_path):
    x = torch.linspace(-1, 1, 512)[:, None]
    y = 3 * x[:, 0] + 1
    data = [{'x': x[i], 'y': y[i], 'example': torch.tensor(i)} for i in range(512)]
    stack = lambda items: {k: torch.stack([i[k] for i in items]) for k in items[0]}  # noqa: E731
    cfg = TrainConfig(epochs=60, batch_size=64, lr=0.05, weight_decay=0.0, patience=60, log_every=0)
    trainer = Trainer(cfg, run_dir=tmp_path / 'run', experiment=ExperimentConfig(train=cfg))
    history = trainer.fit(TinyRegressor(), data[:400], data[400:], stack)
    assert history.val_loss[history.best_epoch] < 1e-3
    assert (tmp_path / 'run' / 'best.pt').exists() and (tmp_path / 'run' / 'config.yaml').exists()
    model = TinyRegressor()
    model.load_state_dict(torch.load(tmp_path / 'run' / 'best.pt'))
    out = trainer.predict(model, data[400:], stack)
    assert out['y_hat'].shape == (112,)


def test_task_configs_parse():
    from pathlib import Path
    folder = Path(__file__).resolve().parents[1] / 'configs' / 'tasks'
    paths = sorted(folder.glob('*.yaml'))
    assert paths
    for path in paths:
        cfg = load_config(path)
        assert cfg.name == path.stem
        assert cfg.task.kind in ('label', 'event', 'value_forecast')
        if cfg.task.kind == 'event':
            assert cfg.task.event_columns
        if cfg.task.kind == 'value_forecast':
            assert cfg.task.target_code
