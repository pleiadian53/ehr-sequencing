"""
One training loop for every PyTorch model in the track.

A model is any ``torch.nn.Module`` whose ``forward(batch)`` takes the dictionary of tensors made by
``harness.shapes.collate`` (or another collate function) and returns a dictionary with at least ``'loss'``, a
scalar. Everything about scale is configuration (``TrainConfig``): batch size, gradient accumulation (so an
effective batch can exceed memory), data-loader workers, gradient clipping, mixed precision on CUDA, the
device, early stopping on validation loss, and where checkpoints go. Each run writes its configuration, the
best weights and the loss history into its own folder, so it can be resumed, compared and reproduced.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import torch
from torch.utils.data import DataLoader, Dataset

from harness.config import ExperimentConfig, TrainConfig, save_config
from harness.device import resolve_device, seed_everything


def to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


@dataclass
class History:
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    best_epoch: int = -1
    best_val_loss: float = math.inf
    seconds: float = 0.0


class Trainer:
    def __init__(self, config: TrainConfig, run_dir: Optional[str | Path] = None,
                 experiment: Optional[ExperimentConfig] = None):
        self.config = config
        self.device = resolve_device(config.device)
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.use_amp = bool(config.amp and self.device.type == 'cuda')
        if self.run_dir is not None:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            if experiment is not None:
                save_config(experiment, self.run_dir / 'config.yaml')

    def loader(self, dataset: Dataset, collate_fn: Callable, shuffle: bool) -> DataLoader:
        return DataLoader(dataset, batch_size=self.config.batch_size, shuffle=shuffle, collate_fn=collate_fn,
                          num_workers=self.config.num_workers, pin_memory=self.device.type == 'cuda',
                          persistent_workers=self.config.num_workers > 0)

    def fit(self, model: torch.nn.Module, train_set: Dataset, val_set: Dataset, collate_fn: Callable,
            optimizer: Optional[torch.optim.Optimizer] = None) -> History:
        """Train with early stopping on validation loss; the best weights are loaded back into ``model``."""
        cfg = self.config
        seed_everything(cfg.seed)
        model.to(self.device)
        optimizer = optimizer or torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)
        train_loader = self.loader(train_set, collate_fn, shuffle=True)
        history = History()
        best_state = None
        stale = 0
        start = time.time()
        for epoch in range(cfg.epochs):
            model.train()
            total, batches = 0.0, 0
            optimizer.zero_grad(set_to_none=True)
            for step, batch in enumerate(train_loader):
                batch = to_device(batch, self.device)
                with torch.autocast(self.device.type, enabled=self.use_amp):
                    loss = model(batch)['loss']
                scaler.scale(loss / cfg.grad_accumulation).backward()
                if (step + 1) % cfg.grad_accumulation == 0 or step + 1 == len(train_loader):
                    if cfg.grad_clip:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                total += float(loss.detach())
                batches += 1
                if cfg.log_every and (step + 1) % cfg.log_every == 0:
                    print(f'  epoch {epoch + 1} step {step + 1}/{len(train_loader)} loss {total / batches:.4f}',
                          flush=True)
            history.train_loss.append(total / max(batches, 1))
            history.val_loss.append(self.evaluate(model, val_set, collate_fn))
            improved = history.val_loss[-1] < history.best_val_loss - 1e-6
            if improved:
                history.best_val_loss, history.best_epoch, stale = history.val_loss[-1], epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if self.run_dir is not None:
                    torch.save(best_state, self.run_dir / 'best.pt')
            else:
                stale += 1
            print(f'epoch {epoch + 1}: train {history.train_loss[-1]:.4f} val {history.val_loss[-1]:.4f}'
                  f'{"  *" if improved else ""}', flush=True)
            if stale >= cfg.patience:
                break
        history.seconds = time.time() - start
        if best_state is not None:
            model.load_state_dict(best_state)
        if self.run_dir is not None:
            (self.run_dir / 'history.json').write_text(json.dumps(history.__dict__, indent=2))
        return history

    @torch.no_grad()
    def evaluate(self, model: torch.nn.Module, dataset: Dataset, collate_fn: Callable) -> float:
        """Mean loss over ``dataset``, weighted by batch size."""
        model.eval()
        total, count = 0.0, 0
        for batch in self.loader(dataset, collate_fn, shuffle=False):
            batch = to_device(batch, self.device)
            with torch.autocast(self.device.type, enabled=self.use_amp):
                loss = model(batch)['loss']
            n = len(batch['example']) if 'example' in batch else 1
            total += float(loss) * n
            count += n
        return total / max(count, 1)

    @torch.no_grad()
    def predict(self, model: torch.nn.Module, dataset: Dataset, collate_fn: Callable,
                method: str = 'predict') -> Dict[str, torch.Tensor]:
        """Call ``model.<method>(batch)`` over ``dataset`` in order and concatenate each returned tensor (on CPU)."""
        model.eval()
        model.to(self.device)
        parts: Dict[str, List[torch.Tensor]] = {}
        for batch in self.loader(dataset, collate_fn, shuffle=False):
            batch = to_device(batch, self.device)
            for key, value in getattr(model, method)(batch).items():
                parts.setdefault(key, []).append(value.detach().float().cpu())
        out = {}
        for key, values in parts.items():
            if values[0].dim() >= 2 and len({v.shape[1] for v in values}) > 1:
                width = max(v.shape[1] for v in values)       # ragged second axis: pad with NaN
                # F.pad lists the last dimension first, so the second axis comes after the trailing ones
                values = [torch.nn.functional.pad(v, (0, 0) * (v.dim() - 2) + (0, width - v.shape[1]),
                                                  value=float('nan')) for v in values]
            out[key] = torch.cat(values)
        return out
