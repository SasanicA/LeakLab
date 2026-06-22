"""Synthetic cohort, splits, and the dataset loader fallback."""

import numpy as np

from leaklab.data.synthetic_images import CohortConfig, generate_cohort
from leaklab.data.dataset import make_membership_split, sample_membership_mask
from leaklab.data.medmnist_loader import load_images


def test_cohort_shapes_and_range():
    images, labels, meta = generate_cohort(CohortConfig(n_samples=120, seed=0))
    assert images.shape == (120, 1, 28, 28)
    assert labels.shape == (120,)
    assert images.min() >= 0.0 and images.max() <= 1.0
    assert set(np.unique(labels)).issubset({0, 1})
    assert meta["source"] == "synthetic"


def test_cohort_is_deterministic():
    a, ya, _ = generate_cohort(CohortConfig(n_samples=64, seed=7))
    b, yb, _ = generate_cohort(CohortConfig(n_samples=64, seed=7))
    assert np.allclose(a, b)
    assert np.array_equal(ya, yb)


def test_split_pools_are_disjoint():
    split = make_membership_split(n_total=500, n_audit=100, n_helper=80, n_test=120, seed=0)
    pools = [set(split.audit.tolist()), set(split.helper.tolist()), set(split.test.tolist())]
    assert pools[0].isdisjoint(pools[1])
    assert pools[0].isdisjoint(pools[2])
    assert pools[1].isdisjoint(pools[2])
    assert split.summary() == {"n_audit": 100, "n_helper": 80, "n_test": 120}


def test_membership_mask_is_roughly_balanced():
    rng = np.random.default_rng(0)
    mask = sample_membership_mask(2000, rng)
    assert 0.4 < mask.mean() < 0.6


def test_loader_falls_back_to_synthetic_offline():
    # medmnist is not installed (and cannot download here), so this must fall back
    # to the synthetic cohort rather than raising.
    images, labels, meta = load_images("pneumoniamnist", prefer_real=True,
                                       cohort=CohortConfig(n_samples=80, seed=0))
    assert meta["source"] == "synthetic"
    assert images.shape == (80, 1, 28, 28)
