"""
Configuration: every size, path and switch of an experiment comes from here, never from constants in code.

An experiment is described by an ``ExperimentConfig``: which dataset, how subjects are split, which task (the
landmark and what is predicted), how the input shapes are built, how training runs, and a free ``model``
section that each method reads into its own dataclass. Configurations are YAML files under
``examples/methodology/configs/``; any value can be overridden from the command line as ``section.key=value``,
for example ``train.batch_size=512 sequence.max_len=1024 model.d_model=256``. The same code then runs a small
configuration on a laptop and a large one on a GPU.
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Type, TypeVar

import yaml

T = TypeVar('T')


@dataclass
class DataConfig:
    """Which prepared dataset to read (see ``prepare_data.py``)."""

    dataset: str = 'physionet_challenge_2012'
    root: Optional[str] = None             # data lake root; None means $DATA_LAKE_ROOT or ~/work/data
    domain: str = 'clinical'
    cache: bool = True                     # keep indexed arrays on disk and memory-map them


@dataclass
class SplitConfig:
    """Subject-level split by a hash of the subject id, so it is fixed and needs no stored list."""

    train: float = 0.70
    val: float = 0.15
    test: float = 0.15
    salt: str = 'methodology-v1'


@dataclass
class TaskConfig:
    """
    What is asked, and when.

    ``landmarks`` are the times (in the dataset's unit) at which the question is asked; each eligible subject
    gives one example per landmark. ``kind`` is one of:

    * ``label``: a fixed outcome column, for example ``in_hospital_death``.
    * ``event``: time to the earliest of ``event_columns`` (each a column of event times; competing events
      when there are several), censored at the subject's ``end_time`` and at ``landmark + horizon``.
    * ``value_forecast``: every later observation of ``target_code`` in ``(landmark, landmark + horizon]``.
    """

    name: str = 'in_hospital_death_at_24h'
    kind: str = 'label'
    landmarks: List[float] = field(default_factory=lambda: [24.0])
    horizon: float = float('inf')
    label_column: Optional[str] = 'in_hospital_death'
    event_columns: List[str] = field(default_factory=list)
    target_code: Optional[str] = None
    min_history_events: int = 1


@dataclass
class SequenceConfig:
    """Shape 3: the ordered list of (time, code, value) before the landmark."""

    max_len: int = 512                     # most recent events kept
    min_code_count: int = 10               # codes rarer than this in training subjects become one unknown token
    value_clip: float = 5.0                # standardized values are clipped to [-clip, clip]
    time_scale: float = 1.0                # times are divided by this (e.g. 24 turns hours into days)


@dataclass
class FeatureConfig:
    """Shape 2: one row of summary features per example."""

    codes: Optional[List[str]] = None      # None: the top_k most frequent codes in training subjects
    top_k: int = 40
    aggregations: List[str] = field(default_factory=lambda: ['last', 'mean', 'min', 'max', 'std', 'count',
                                                             'slope', 'time_since_last'])
    window: Optional[float] = None         # only events within this long before the landmark; None: all


@dataclass
class TrainConfig:
    """The shared training loop (``harness.training``)."""

    epochs: int = 20
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    grad_accumulation: int = 1
    amp: bool = True                       # mixed precision, used only on CUDA
    num_workers: int = 0
    patience: int = 5                      # epochs without improvement in validation loss before stopping
    device: str = 'auto'                   # auto: CUDA if present, else CPU; MPS only when asked by name
    seed: int = 0
    log_every: int = 100
    run_dir: str = 'output/methodology/runs'


@dataclass
class ExperimentConfig:
    name: str = 'experiment'
    data: DataConfig = field(default_factory=DataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    sequence: SequenceConfig = field(default_factory=SequenceConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    model: Dict[str, Any] = field(default_factory=dict)


def from_dict(cls: Type[T], values: Dict[str, Any]) -> T:
    """Build dataclass ``cls`` from a dictionary, recursing into nested dataclasses; unknown keys are errors."""
    hints = typing.get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise KeyError(f'{cls.__name__} has no fields {sorted(unknown)}')
    kwargs = {}
    for name, value in values.items():
        kind = hints[name]
        if dataclasses.is_dataclass(kind) and isinstance(value, dict):
            value = from_dict(kind, value)
        kwargs[name] = value
    return cls(**kwargs)


def to_dict(obj: Any) -> Dict[str, Any]:
    return dataclasses.asdict(obj)


def apply_overrides(values: Dict[str, Any], overrides: Sequence[str]) -> Dict[str, Any]:
    """Apply ``a.b.c=value`` strings to a nested dictionary; values are parsed as YAML (numbers, lists, ...)."""
    for item in overrides:
        if '=' not in item:
            raise ValueError(f'override {item!r} is not of the form key=value')
        path, raw = item.split('=', 1)
        keys = path.split('.')
        node = values
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = yaml.safe_load(raw)
    return values


def load_config(path: Optional[str | Path] = None, overrides: Sequence[str] = (),
                cls: Type[T] = ExperimentConfig) -> T:
    """Read a YAML configuration (or start from defaults), apply overrides, and build ``cls``."""
    values: Dict[str, Any] = {}
    if path is not None:
        values = yaml.safe_load(Path(path).read_text()) or {}
    return from_dict(cls, apply_overrides(values, overrides))


def save_config(config: Any, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(to_dict(config), sort_keys=False))
