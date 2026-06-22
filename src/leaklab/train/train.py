"""Ordinary training, prediction, and evaluation: the non-private side of the bench.

DP-SGD lives in ``privacy/dp_sgd.py``; this file is its plain counterpart and the
small inference helpers everything else needs. The plain trainer is what produces
the "careless" baseline: a normal model trained normally, with no privacy, which on
a small dataset will happily overfit and memorise individual examples. That
memorisation is not a bug here, it is the thing the attacks are meant to expose, so
the baseline is intentionally trained the way most models are trained in practice.

The prediction helpers exist because two different consumers need two different
things from a trained model: utility evaluation wants the probability of the
positive class (to score AUROC and accuracy), while the membership inference attack
wants the probability the model assigned to each example's *true* label (the signal
it leans on). Keeping both in one place stops the rest of the code from re-deriving
them inconsistently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.dataset import iterate_minibatches
from ..eval.metrics import accuracy, auroc
from ..privacy.dp_sgd import TrainConfig


def train_plain(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    train_idx: np.ndarray,
    train_cfg: TrainConfig,
    seed: int = 0,
    optimizer_name: str = "adam",
    verbose: bool = False,
) -> "tuple[nn.Module, Dict]":
    """Train ``model`` on ``train_idx`` with ordinary mini-batch optimisation.

    Adam by default, because the careless baseline is meant to fit hard (and fit
    fast). Returns (model, info) with a tiny info dict so private and non-private
    runs report in the same shape.
    """
    device = x.device
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    idx = np.asarray(train_idx)

    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    else:
        optimizer = torch.optim.SGD(
            model.parameters(), lr=train_cfg.lr,
            momentum=train_cfg.momentum, weight_decay=train_cfg.weight_decay,
        )

    model.train()
    for epoch in range(train_cfg.epochs):
        running = 0.0
        n_batches = 0
        for batch in iterate_minibatches(len(idx), train_cfg.batch_size, rng, shuffle=True):
            rows = idx[batch]
            xb, yb = x[rows], y[rows]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += float(loss.detach())
            n_batches += 1
        if verbose:
            print(f"  [plain] epoch {epoch + 1:02d}/{train_cfg.epochs}  loss={running / max(n_batches, 1):.4f}")

    model.eval()
    return model, {"private": False, "epsilon": float("inf"), "steps": train_cfg.epochs * max(1, len(idx) // train_cfg.batch_size)}


@torch.no_grad()
def predict_proba(model: nn.Module, x: torch.Tensor, idx: Optional[np.ndarray] = None, batch_size: int = 512) -> np.ndarray:
    """Probability of the positive class (label 1), as a NumPy array, for utility metrics."""
    model.eval()
    rows = np.arange(x.shape[0]) if idx is None else np.asarray(idx)
    out = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        probs = torch.softmax(model(x[chunk]), dim=1)[:, 1]
        out.append(probs.cpu().numpy())
    return np.concatenate(out) if out else np.array([])


@torch.no_grad()
def true_label_confidence(model: nn.Module, x: torch.Tensor, y: torch.Tensor, idx: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Probability the model assigned to each example's TRUE label.

    This is the per-example signal the membership inference attack reads: a model
    that memorised an example is unusually confident in its correct label.
    """
    model.eval()
    rows = np.asarray(idx)
    out = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        probs = torch.softmax(model(x[chunk]), dim=1)
        true = y[chunk]
        p_true = probs[torch.arange(len(chunk)), true]
        out.append(p_true.cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor, idx: np.ndarray) -> Dict[str, float]:
    """Utility on a set of indices: AUROC and accuracy of the positive class."""
    prob = predict_proba(model, x, idx)
    y_true = y[np.asarray(idx)].cpu().numpy()
    return {"auroc": auroc(y_true, prob), "accuracy": accuracy(y_true, prob)}
