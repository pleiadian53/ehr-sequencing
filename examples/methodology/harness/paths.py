"""
Where datasets live on disk.

Downloads and prepared tables go to the shared data lake, outside the repository, organized by domain:
``<data lake>/clinical/<dataset>/raw`` for files as published and ``<data lake>/clinical/<dataset>/canonical``
for the prepared event table (see ``harness.canonical``). The data lake root is the environment variable
``DATA_LAKE_ROOT`` (or its older name ``SSLLAB_DATA_ROOT``), and ``~/work/data`` when neither is set.
"""

from __future__ import annotations

import os
from pathlib import Path

DATA_LAKE_VARIABLES = ('DATA_LAKE_ROOT', 'SSLLAB_DATA_ROOT')
DEFAULT_DATA_LAKE = Path.home() / 'work' / 'data'


def data_lake_root() -> Path:
    """The data lake root: the first data lake variable that is set, else ``~/work/data``."""
    for name in DATA_LAKE_VARIABLES:
        value = os.environ.get(name)
        if value:
            return Path(value).expanduser()
    return DEFAULT_DATA_LAKE


def dataset_dir(name: str, domain: str = 'clinical', root: str | Path | None = None) -> Path:
    """The folder of one dataset, ``<root>/<domain>/<name>``; ``root`` defaults to the data lake root."""
    base = Path(root).expanduser() if root is not None else data_lake_root()
    return base / domain / name


def raw_dir(name: str, domain: str = 'clinical', root: str | Path | None = None) -> Path:
    """Files exactly as the source publishes them."""
    return dataset_dir(name, domain, root) / 'raw'


def canonical_dir(name: str, domain: str = 'clinical', root: str | Path | None = None) -> Path:
    """The prepared canonical tables (events, subjects, outcomes, manifest)."""
    return dataset_dir(name, domain, root) / 'canonical'
