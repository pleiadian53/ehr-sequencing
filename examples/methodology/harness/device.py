"""
Choosing the device and seeding every random number generator.

``auto`` means CUDA when a GPU is present and the CPU otherwise. Apple's MPS backend is used only when asked for
by name: several operations these models need are missing or slow on it, so it is not a silent default.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def resolve_device(spec: str = 'auto') -> torch.device:
    """``auto`` → CUDA if available, else CPU. ``cpu``, ``cuda``, ``cuda:1`` and ``mps`` are taken literally."""
    if spec == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = torch.device(spec)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is not available')
    if device.type == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS was requested but is not available')
    return device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
