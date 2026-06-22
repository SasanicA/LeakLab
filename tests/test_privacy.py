"""Privacy accounting and DP-SGD behaviour."""

import math

import numpy as np
import torch

from leaklab.privacy.accountant import compute_epsilon, find_noise_multiplier
from leaklab.privacy.dp_sgd import DPConfig, TrainConfig, train_dp
from leaklab.data.synthetic_images import CohortConfig, generate_cohort
from leaklab.data.dataset import to_tensors
from leaklab.models.classifier import build_classifier


def test_epsilon_grows_with_steps():
    e1, _ = compute_epsilon(steps=500, sample_rate=0.02, noise_multiplier=1.0, delta=1e-5)
    e2, _ = compute_epsilon(steps=2000, sample_rate=0.02, noise_multiplier=1.0, delta=1e-5)
    assert e2 > e1


def test_epsilon_shrinks_with_more_noise():
    e_low_noise, _ = compute_epsilon(steps=1000, sample_rate=0.02, noise_multiplier=1.0, delta=1e-5)
    e_high_noise, _ = compute_epsilon(steps=1000, sample_rate=0.02, noise_multiplier=4.0, delta=1e-5)
    assert e_high_noise < e_low_noise


def test_no_privacy_is_infinite():
    eps, _ = compute_epsilon(steps=1000, sample_rate=0.02, noise_multiplier=0.0, delta=1e-5)
    assert math.isinf(eps)


def test_find_noise_multiplier_hits_target():
    for target in (1.0, 3.0, 8.0):
        sigma = find_noise_multiplier(target, steps=500, sample_rate=0.05, delta=1e-5)
        got, _ = compute_epsilon(500, 0.05, sigma, 1e-5)
        assert abs(got - target) < 0.1


def test_train_dp_reports_target_epsilon():
    torch.manual_seed(0)
    images, labels, _ = generate_cohort(CohortConfig(n_samples=200, seed=0))
    x, y = to_tensors(images, labels)
    model = build_classifier(width=8)
    _, info = train_dp(model, x, y, np.arange(150), DPConfig(target_epsilon=8.0, max_grad_norm=1.0),
                       TrainConfig(epochs=2, batch_size=64, lr=0.5), seed=0)
    assert info["private"] is True
    assert abs(info["epsilon"] - 8.0) < 0.5
    assert info["noise_multiplier"] > 0
