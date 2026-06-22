"""DP-SGD from scratch: the mechanism that turns ordinary training into private training.

This is the heart of the "private training" pillar, and I implemented it directly
rather than calling a library because, for a privacy project, the mechanism *is* the
point. DP-SGD changes the gradient step in two ways, and nothing else:

  1. Per-sample gradient clipping. Compute the gradient of *each individual example*,
     and rescale it so its L2 norm is at most a clip value C. This caps how much any
     single patient can move the model, which is the property a privacy guarantee
     needs.
  2. Noise addition. Sum the clipped per-sample gradients, add Gaussian noise with
     standard deviation sigma * C, and divide by the batch size. The noise is what
     makes the update untraceable to any one example; sigma (the noise multiplier)
     is the dial that trades accuracy for privacy.

That is the whole algorithm (Abadi et al., 2016). The cost compared to normal SGD is
that we need per-example gradients, not just the batch-averaged gradient. I get them
with torch.func (vmap over a per-sample grad function), which is the clean modern way
and is exactly what a library like Opacus vectorises under the hood.

The privacy bookkeeping is delegated to ``accountant.py``: after training we hand it
the noise multiplier, the sampling rate, and the number of steps, and it returns the
formal (epsilon, delta) guarantee. That number is what the rest of LeakLab compares
against the actual attack success.

One honest note on sampling: the accountant's bound assumes Poisson subsampling
(each example included independently with probability q). For simplicity the loop
below uses shuffled fixed-size minibatches with q = batch_size / N, which is the
common practical choice; the reported epsilon should be read as the standard
DP-SGD estimate rather than a sampler-exact one.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

from .accountant import compute_epsilon, find_noise_multiplier


@dataclass
class DPConfig:
    """Differential-privacy settings for one training run.

    Provide either ``noise_multiplier`` directly, or a ``target_epsilon`` and let the
    accountant pick the noise multiplier before training starts.
    """

    max_grad_norm: float = 1.0          # the per-sample clip value C
    noise_multiplier: Optional[float] = None  # sigma; if None, derived from target_epsilon
    target_epsilon: Optional[float] = 8.0     # used only when noise_multiplier is None
    delta: float = 1e-5


@dataclass
class TrainConfig:
    """Plain training settings shared by the private and non-private trainers."""

    epochs: int = 15
    batch_size: int = 64
    lr: float = 0.1
    momentum: float = 0.0   # DP-SGD is usually run without momentum; kept simple
    weight_decay: float = 0.0


def _per_sample_grads(
    model: nn.Module, xb: torch.Tensor, yb: torch.Tensor
) -> Dict[str, torch.Tensor]:
    """Gradient of the loss for each example in the batch, as a dict of stacked tensors.

    Returns, per parameter, a tensor whose first axis is the batch: entry i is the
    gradient of example i's loss with respect to that parameter. This is the one
    extra thing DP-SGD needs beyond ordinary training.
    """
    params = {k: v.detach() for k, v in model.named_parameters()}
    buffers = {k: v.detach() for k, v in model.named_buffers()}

    def loss_for_one(p: Dict[str, torch.Tensor], single_x: torch.Tensor, single_y: torch.Tensor) -> torch.Tensor:
        logits = functional_call(model, (p, buffers), (single_x.unsqueeze(0),))
        return F.cross_entropy(logits, single_y.unsqueeze(0))

    grad_of_one = grad(loss_for_one)  # gradient w.r.t. the params dict (first arg)
    # vmap maps over the batch axis of x and y, holding the params fixed.
    return vmap(grad_of_one, in_dims=(None, 0, 0))(params, xb, yb)


def privatize_gradients(
    per_sample: Dict[str, torch.Tensor],
    max_grad_norm: float,
    noise_multiplier: float,
    batch_size: int,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, torch.Tensor]:
    """Clip each example's gradient, sum, add Gaussian noise, average. Returns the step.

    The clip is per example and joint across all parameters (one L2 norm over the
    whole gradient vector), then the Gaussian noise has standard deviation
    sigma * C, which is what the privacy accounting assumes.
    """
    # 1) per-sample L2 norm over all parameters jointly.
    sq = None
    for g in per_sample.values():
        flat = g.reshape(g.shape[0], -1)
        s = (flat * flat).sum(dim=1)
        sq = s if sq is None else sq + s
    per_sample_norm = torch.sqrt(sq + 1e-12)  # (B,)

    # 2) clip factor for each example: scale down anything above C, leave the rest.
    clip_factor = (max_grad_norm / per_sample_norm).clamp(max=1.0)  # (B,)

    privatized: Dict[str, torch.Tensor] = {}
    noise_std = noise_multiplier * max_grad_norm
    for name, g in per_sample.items():
        # broadcast the clip factor over each example's gradient
        shape = [g.shape[0]] + [1] * (g.dim() - 1)
        clipped_sum = (g * clip_factor.reshape(shape)).sum(dim=0)
        if noise_std > 0:
            noise = torch.normal(
                mean=0.0, std=noise_std, size=clipped_sum.shape,
                generator=generator, device=clipped_sum.device,
            )
            clipped_sum = clipped_sum + noise
        privatized[name] = clipped_sum / batch_size
    return privatized


def train_dp(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    train_idx: np.ndarray,
    dp_cfg: DPConfig,
    train_cfg: TrainConfig,
    seed: int = 0,
    verbose: bool = False,
) -> Tuple[nn.Module, Dict]:
    """Train ``model`` on the given indices with DP-SGD; return (model, info).

    ``info`` records the realised privacy guarantee (epsilon, delta), the noise
    multiplier and clip used, and the number of steps, so a run is fully described
    by what it reports.
    """
    device = x.device
    n = len(train_idx)
    batch_size = min(train_cfg.batch_size, n)
    sample_rate = batch_size / n
    steps_per_epoch = max(1, n // batch_size)
    total_steps = steps_per_epoch * train_cfg.epochs

    # Resolve the noise multiplier: either given, or chosen to hit a target epsilon.
    if dp_cfg.noise_multiplier is not None:
        sigma = dp_cfg.noise_multiplier
    else:
        sigma = find_noise_multiplier(
            target_epsilon=float(dp_cfg.target_epsilon),
            steps=total_steps,
            sample_rate=sample_rate,
            delta=dp_cfg.delta,
        )

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)

    optimizer = torch.optim.SGD(
        model.parameters(), lr=train_cfg.lr,
        momentum=train_cfg.momentum, weight_decay=train_cfg.weight_decay,
    )

    model.train()
    idx = np.asarray(train_idx)
    for epoch in range(train_cfg.epochs):
        order = rng.permutation(n)
        running = 0.0
        for step in range(steps_per_epoch):
            batch_rows = idx[order[step * batch_size : (step + 1) * batch_size]]
            xb, yb = x[batch_rows], y[batch_rows]

            per_sample = _per_sample_grads(model, xb, yb)
            priv = privatize_gradients(
                per_sample, dp_cfg.max_grad_norm, sigma, xb.shape[0], generator=gen
            )
            optimizer.zero_grad(set_to_none=True)
            for name, p in model.named_parameters():
                p.grad = priv[name].detach()
            optimizer.step()

            with torch.no_grad():
                running += float(F.cross_entropy(model(xb), yb))
        if verbose:
            print(f"  [dp] epoch {epoch + 1:02d}/{train_cfg.epochs}  loss={running / steps_per_epoch:.4f}")

    model.eval()
    epsilon, best_order = compute_epsilon(total_steps, sample_rate, sigma, dp_cfg.delta)
    info = {
        "private": True,
        "epsilon": epsilon,
        "delta": dp_cfg.delta,
        "noise_multiplier": float(sigma),
        "max_grad_norm": float(dp_cfg.max_grad_norm),
        "sample_rate": float(sample_rate),
        "steps": int(total_steps),
        "best_rdp_order": int(best_order),
    }
    return model, info


def _resolve_sigma(dp_cfg: DPConfig, total_steps: int, sample_rate: float) -> float:
    """Pick the noise multiplier: take it as given, or derive it from a target epsilon."""
    if dp_cfg.noise_multiplier is not None:
        return float(dp_cfg.noise_multiplier)
    return find_noise_multiplier(
        target_epsilon=float(dp_cfg.target_epsilon),
        steps=total_steps,
        sample_rate=sample_rate,
        delta=dp_cfg.delta,
    )


def train_dp_loop(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    train_idx: np.ndarray,
    dp_cfg: DPConfig,
    train_cfg: TrainConfig,
    single_loss_fn: "Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor]",
    seed: int = 0,
    verbose: bool = False,
) -> Tuple[nn.Module, Dict]:
    """General-purpose DP-SGD via an explicit per-sample loop, for any model and loss.

    The vmap trainer above is the fast path for the classifier. This version instead
    loops over each example in the minibatch, runs a normal forward and backward for
    it, then clips and accumulates its gradient by hand. It is slower, but it is the
    general mechanism: it works for models whose forward pass is stochastic (the
    conditional VAE samples latent noise inside ``forward``), which vmap does not
    handle cleanly. ``single_loss_fn(model, single_x, single_y)`` must return the
    scalar loss for one example.

    The privacy maths is identical to the fast path: clip each example's gradient to
    norm C, sum, add Gaussian noise with std sigma * C, divide by the batch size,
    and account for it with the same RDP accountant.
    """
    device = x.device
    n = len(train_idx)
    batch_size = min(train_cfg.batch_size, n)
    sample_rate = batch_size / n
    steps_per_epoch = max(1, n // batch_size)
    total_steps = steps_per_epoch * train_cfg.epochs
    sigma = _resolve_sigma(dp_cfg, total_steps, sample_rate)
    noise_std = sigma * dp_cfg.max_grad_norm

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    optimizer = torch.optim.SGD(model.parameters(), lr=train_cfg.lr, momentum=train_cfg.momentum)
    params = [p for p in model.parameters() if p.requires_grad]
    idx = np.asarray(train_idx)

    model.train()
    for epoch in range(train_cfg.epochs):
        order = rng.permutation(n)
        running = 0.0
        for step in range(steps_per_epoch):
            rows = idx[order[step * batch_size : (step + 1) * batch_size]]
            accum = [torch.zeros_like(p) for p in params]
            for r in rows:
                optimizer.zero_grad(set_to_none=True)
                loss = single_loss_fn(model, x[r : r + 1], y[r : r + 1])
                loss.backward()
                # per-sample joint L2 norm, then clip
                total_norm = torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in params) + 1e-12)
                scale = float(min(1.0, dp_cfg.max_grad_norm / float(total_norm)))
                for a, p in zip(accum, params):
                    a.add_(p.grad.detach() * scale)
                running += float(loss.detach())
            optimizer.zero_grad(set_to_none=True)
            for a, p in zip(accum, params):
                noise = torch.normal(0.0, noise_std, size=a.shape, generator=gen, device=a.device) if noise_std > 0 else 0.0
                p.grad = (a + noise) / len(rows)
            optimizer.step()
        if verbose:
            print(f"  [dp-loop] epoch {epoch + 1:02d}/{train_cfg.epochs}  loss={running / max(1, len(idx)):.4f}")

    model.eval()
    epsilon, best_order = compute_epsilon(total_steps, sample_rate, sigma, dp_cfg.delta)
    info = {
        "private": True, "epsilon": epsilon, "delta": dp_cfg.delta,
        "noise_multiplier": float(sigma), "max_grad_norm": float(dp_cfg.max_grad_norm),
        "sample_rate": float(sample_rate), "steps": int(total_steps), "best_rdp_order": int(best_order),
    }
    return model, info
