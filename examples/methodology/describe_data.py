"""
Show what a task's examples look like: the counts, one subject's record up to the landmark, its target, and the
same history in each of the three input shapes.

Usage:
    python examples/methodology/describe_data.py --config examples/methodology/configs/tasks/p2019_hr_next_6h.yaml
    python examples/methodology/describe_data.py --config <yaml> --subject A_p000009 --rows 12 [key=value ...]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from harness.config import load_config
from harness.pipeline import DataBundle
from harness.shapes import collate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--subject', help='subject to show (default: a training example of median history length)')
    parser.add_argument('--rows', type=int, default=10, help='events shown at each end of the history')
    parser.add_argument('overrides', nargs='*', help='key=value overrides of the configuration')
    args = parser.parse_args()
    pd.set_option('display.width', 200)
    pd.set_option('display.max_columns', 20)

    config = load_config(args.config, args.overrides)
    bundle = DataBundle.build(config)
    ex, store = bundle.examples, bundle.store
    unit = bundle.time_unit
    print(bundle.summary())
    if 'label' in ex.targets:
        print(f'label rate {ex.targets["label"].mean():.4f}')
    if 'event' in ex.targets:
        print('events by type within the horizon', np.bincount(ex.targets['event']).tolist(), '(0 = censored)')
    if 'target_offsets' in ex.targets:
        print(f'later observations per example: mean {np.diff(ex.targets["target_offsets"]).mean():.1f}')

    if args.subject is not None:
        k = int(np.flatnonzero(store.subject_ids[ex.subject] == args.subject)[0])
    else:
        train = np.flatnonzero(ex.split == 'train')
        lengths = (ex.history_end - ex.history_start)[train]
        k = int(train[np.argsort(lengths)[len(lengths) // 2]])
    subject = store.subject_ids[ex.subject[k]]
    start, stop = int(ex.history_start[k]), int(ex.history_end[k])
    print(f'\n== subject {subject}, landmark {ex.landmark[k]:g} {unit}, split {ex.split[k]}, '
          f'{stop - start} events before the landmark')
    record = pd.DataFrame({'time': np.asarray(store.times[start:stop]),
                           'code': [store.code_names[c] for c in store.codes[start:stop]],
                           'value': np.asarray(store.values[start:stop])})
    shown = record if len(record) <= 2 * args.rows else pd.concat([record.head(args.rows), record.tail(args.rows)])
    print(shown.to_string())
    print('static:', bundle.static.iloc[ex.subject[k]].to_dict())
    for name in ('label', 'duration', 'event'):
        if name in ex.targets:
            print(f'target {name}: {ex.targets[name][k]}')
    if 'target_offsets' in ex.targets:
        a, b = ex.targets['target_offsets'][k], ex.targets['target_offsets'][k + 1]
        print('target (time after landmark, value):',
              list(zip(np.round(ex.targets['target_time'][a:b], 2).tolist(), ex.targets['target_value'][a:b].tolist())))

    code = config.task.target_code or record['code'].value_counts().index[0]
    s1 = bundle.series(code)
    print(f'\n== shape 1 ({code}):')
    print(s1[s1['example'] == k].to_string(index=False))

    table = bundle.features()
    row = table.iloc[k]
    print(f'\n== shape 2: {table.shape[1]} columns; the columns of {code}:')
    print(row[[c for c in table.columns if c.startswith(f'{code}__')]].to_string())

    position = int(np.flatnonzero(np.flatnonzero(ex.split == ex.split[k]) == k)[0])
    item = bundle.sequences(str(ex.split[k]))[position]
    batch = collate([item])
    n = int(batch['length'][0])
    print(f'\n== shape 3: {n} positions (max_len {config.sequence.max_len}); the last {min(args.rows, n)}:')
    last = slice(max(n - args.rows, 0), n)
    print(pd.DataFrame({'time_before_landmark': batch['time'][0, last].numpy(),
                        'token': batch['token'][0, last].numpy(),
                        'code': [bundle.vocabulary.names[t] for t in batch['token'][0, last].tolist()],
                        'value_z': batch['value'][0, last].numpy(),
                        'has_value': batch['has_value'][0, last].numpy()}).to_string(index=False))
    print('static_z:', np.round(batch['static'][0].numpy(), 2).tolist())


if __name__ == '__main__':
    main()
