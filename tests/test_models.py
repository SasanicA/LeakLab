"""Classifier and generator structure and basic learning behaviour."""

import numpy as np
import torch
import torch.nn as nn

from leaklab.models.classifier import build_classifier, count_parameters
from leaklab.models.generator import ConditionalVAE, sample_synthetic
from leaklab.data.synthetic_images import CohortConfig, generate_cohort
from leaklab.data.dataset import to_tensors
from leaklab.privacy.dp_sgd import TrainConfig
from leaklab.train.train import train_plain, evaluate


def test_classifier_forward_shape_and_params():
    model = build_classifier(width=16)
    out = model(torch.randn(5, 1, 28, 28))
    assert out.shape == (5, 2)
    assert count_parameters(model) > 0


def test_classifier_has_no_batchnorm():
    # DP-SGD needs per-example gradients, which BatchNorm breaks. The model must use
    # GroupNorm only.
    model = build_classifier(width=16)
    assert any(isinstance(m, nn.GroupNorm) for m in model.modules())
    assert not any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) for m in model.modules())


def test_plain_training_overfits_small_set():
    torch.manual_seed(0)
    images, labels, _ = generate_cohort(CohortConfig(n_samples=300, signal_strength=0.31, identity_noise=0.62, seed=0))
    x, y = to_tensors(images, labels)
    model = build_classifier(width=16)
    model, _ = train_plain(model, x, y, np.arange(150), TrainConfig(epochs=40, batch_size=32, lr=1e-3), seed=0)
    train_auroc = evaluate(model, x, y, np.arange(150))["auroc"]
    assert train_auroc > 0.9  # it should be able to fit (and over-fit) the training set


def test_vae_forward_and_sampling():
    vae = ConditionalVAE(latent_dim=16)
    x = torch.rand(4, 1, 28, 28)
    yb = torch.tensor([0, 1, 0, 1])
    recon, mu, logvar = vae(x, yb)
    assert recon.shape == (4, 1, 28, 28)
    assert mu.shape == (4, 16) and logvar.shape == (4, 16)
    sx, sy = sample_synthetic(vae, n_per_class=5, seed=0)
    assert sx.shape == (10, 1, 28, 28)
    assert sx.min() >= 0.0 and sx.max() <= 1.0
    assert set(sy.tolist()) == {0, 1}
