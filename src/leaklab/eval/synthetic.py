"""Evaluating synthetic data on the three axes that matter: utility, fidelity, privacy.

This is the measurement side of the synthetic-data pillar. Real synthetic-data work
asks three questions of a generator's output, and so does LeakLab:

  * Utility, via TSTR (train on synthetic, test on real): train a fresh classifier
    using only the generated images, then test it on real held-out patients. If it
    works, the synthetic data carries the real diagnostic signal. This is the number
    that decides whether the synthetic data is actually useful.

  * Fidelity, via a feature distance. The standard metric is FID (Frechet Inception
    Distance), which compares real and generated images in the feature space of a
    large pretrained network. That network is an external download, so offline we
    use a lightweight stand-in: the distance between real and generated feature
    statistics in the feature space of our own trained classifier. It is a proxy,
    not FID, and is labelled as such; lower means the generated images sit closer to
    the real ones.

  * Privacy is handled by the membership attack (reconstruction loss through the
    generator), evaluated in the pipeline. The piece that lives here is the *naive*
    privacy check that the attack is meant to expose as insufficient: the nearest
    real neighbour of each generated image. If generated images are not near-copies
    of training images, the naive check says "looks private", which is exactly the
    false reassurance the real attack can contradict.
"""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np
import torch

from ..eval.metrics import auroc


def tstr_auroc(
    synth_images: torch.Tensor,
    synth_labels: torch.Tensor,
    x_real: torch.Tensor,
    y_real: torch.Tensor,
    test_idx: np.ndarray,
    width: int = 16,
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 0,
) -> float:
    """Train a classifier on synthetic data only, return its AUROC on the real test set.

    Imports are local to avoid a module-load cycle (training imports metrics, and
    this lives under eval). The classifier is the same SmallCNN used everywhere else,
    so utility numbers are comparable across the project.
    """
    from ..models.classifier import build_classifier
    from ..privacy.dp_sgd import TrainConfig
    from ..train.train import train_plain, predict_proba

    model = build_classifier(width=width)
    n = synth_images.shape[0]
    model, _ = train_plain(
        model, synth_images, synth_labels, np.arange(n),
        TrainConfig(epochs=epochs, batch_size=batch_size, lr=lr), seed=seed, optimizer_name="adam",
    )
    prob = predict_proba(model, x_real, test_idx)
    return auroc(y_real[np.asarray(test_idx)].cpu().numpy(), prob)


def fidelity_distance(
    real_images: torch.Tensor,
    fake_images: torch.Tensor,
    feature_fn: Callable[[torch.Tensor], np.ndarray],
) -> float:
    """A lightweight FID-style feature distance (NOT true FID).

    Maps both sets of images through ``feature_fn`` (here, the baseline classifier's
    penultimate features), then compares the two feature distributions by the L2
    distance between their means plus the L2 distance between their per-dimension
    standard deviations. Lower is closer to real.
    """
    fr = feature_fn(real_images)
    fk = feature_fn(fake_images)
    mean_gap = np.linalg.norm(fr.mean(axis=0) - fk.mean(axis=0))
    std_gap = np.linalg.norm(fr.std(axis=0) - fk.std(axis=0))
    return float(mean_gap + std_gap)


def nearest_neighbor_check(
    fake_images: torch.Tensor,
    train_images: torch.Tensor,
    duplicate_threshold: float = 2.0,
    max_fake: int = 200,
) -> Dict[str, float]:
    """The naive 'are these just copies of training images?' privacy check.

    For each generated image we find its nearest real training image (L2 in pixel
    space) and report the mean nearest-neighbour distance and the fraction of
    generated images that fall below a small duplicate threshold. A low duplicate
    fraction is what makes a generator *look* private to a casual check, even when a
    real membership attack can still succeed.
    """
    fake = fake_images.view(fake_images.size(0), -1)[:max_fake]
    train = train_images.view(train_images.size(0), -1)
    dists = torch.cdist(fake, train)  # (n_fake, n_train) pairwise L2
    nn_dist = dists.min(dim=1).values
    return {
        "mean_nn_distance": float(nn_dist.mean()),
        "duplicate_fraction": float((nn_dist < duplicate_threshold).float().mean()),
    }
