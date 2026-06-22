"""Attack metrics and the membership attack's relative behaviour (careless vs DP)."""

import numpy as np
import torch

from leaklab.eval.metrics import auroc, tpr_at_fpr, attack_report
from leaklab.data.synthetic_images import CohortConfig, generate_cohort
from leaklab.data.dataset import make_membership_split, sample_membership_mask, to_tensors
from leaklab.models.classifier import build_classifier
from leaklab.privacy.dp_sgd import DPConfig, TrainConfig, train_dp
from leaklab.train.train import train_plain, true_label_confidence
from leaklab.attacks.membership import run_lira, train_shadow_models
from leaklab.eval.metrics import logit_confidence


def test_auroc_on_separable_scores():
    truth = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert auroc(truth, scores) == 1.0
    # a single-class set is undefined
    assert np.isnan(auroc(np.ones(4), np.arange(4)))


def test_tpr_at_fpr_bounds():
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 2, size=400)
    scores = rng.random(400)
    for f in (0.001, 0.01, 0.1):
        v = tpr_at_fpr(truth, scores, f)
        assert 0.0 <= v <= 1.0


def test_attack_report_keys():
    rep = attack_report(np.array([0, 1, 0, 1]), np.array([0.2, 0.8, 0.3, 0.7]))
    assert "attack_auroc" in rep
    assert "tpr_at_fpr_0.01" in rep


def test_dp_reduces_membership_leakage():
    """The core claim: the careless model leaks more than the DP model.

    Kept small so it runs fast. We assert the stable signal (attack AUROC): the
    careless attack should clearly beat chance and clearly beat the DP attack.
    """
    torch.manual_seed(0)
    torch.set_num_threads(1)
    images, labels, _ = generate_cohort(CohortConfig(n_samples=600, signal_strength=0.31, identity_noise=0.62, seed=0))
    x, y = to_tensors(images, labels)
    split = make_membership_split(len(labels), n_audit=120, n_helper=80, n_test=200, seed=0)
    cfg = TrainConfig(epochs=25, batch_size=32, lr=1e-3)

    def train_one(idx, seed):
        m = build_classifier(width=16)
        m, _ = train_plain(m, x, y, idx, cfg, seed=seed, optimizer_name="adam")
        return m

    def conf(model, audit_idx):
        return logit_confidence(true_label_confidence(model, x, y, audit_idx))

    rng = np.random.default_rng(1)
    mask = sample_membership_mask(len(split.audit), rng)
    target_train = np.concatenate([split.audit[mask], split.helper])

    careless = train_one(target_train, seed=100)
    shadows = train_shadow_models(train_one, conf, split.audit, split.helper, n_shadows=4, seed=7)
    _, careless_attack = run_lira(conf(careless, split.audit), shadows, mask)

    dp = build_classifier(width=16)
    dp, _ = train_dp(dp, x, y, target_train, DPConfig(target_epsilon=8.0, max_grad_norm=1.0),
                     TrainConfig(epochs=20, batch_size=64, lr=0.3), seed=100)
    _, dp_attack = run_lira(conf(dp, split.audit), shadows, mask)

    assert careless_attack["attack_auroc"] > 0.62          # the careless model clearly leaks
    assert dp_attack["attack_auroc"] < careless_attack["attack_auroc"] - 0.05  # DP reduces it
