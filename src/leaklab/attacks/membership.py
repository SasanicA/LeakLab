"""Membership inference attacks: can someone tell a patient was in the training set?

This is the "realistic vulnerability" pillar. A membership inference attack looks at
a trained model and a specific example and tries to decide whether that example was
part of the training data. For medical data that is a real privacy harm: confirming
someone was in a pneumonia study reveals that they were a pneumonia patient.

Two attacks live here, weak-to-strong:

  * threshold_attack: the simple, shadow-free baseline (Yeom et al.). A model tends
    to be more confident on its training examples, so we just use the probability it
    assigns to the true label as the membership score. No extra models, easy to
    explain, and it is exactly the attack the rules-only tutorial uses.

  * lira_scores: the likelihood-ratio attack (Carlini et al., "Membership Inference
    Attacks From First Principles"), the current strong method. The idea is per
    example, not global: for each audit point we train many *shadow* models, half of
    which had that point in their training set and half of which did not, and we
    record how confident each shadow was on it. That gives two distributions for the
    point: "confidence when it was a member" and "confidence when it was not". To
    attack a target model, we ask which distribution the target's confidence looks
    more like, via a likelihood ratio. Calibrating per point is what lets the attack
    succeed at a low false-positive rate, where it actually matters.

A note on cost and on the comparison LeakLab makes: the shadow models are trained
once with the careless (non-private) procedure, and the same shadow statistics are
used to attack both the careless target and the DP target. The careless target is
confident on its members, so the attack catches them; the DP target is not confident
on anyone, so its scores collapse toward chance. That is the result we want to show.
A fully matched attack would also train DP shadows; reusing careless shadows is a
deliberate simplification, and it does not flatter the defender, because a less
confident target is genuinely harder to attack however the shadows were trained.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import numpy as np

from ..eval.metrics import attack_report, logit_confidence


@dataclass
class ShadowData:
    """What the shadow models leave behind for the attack to use.

    conf:  (n_shadows, M) logit-scaled confidence of each shadow on each audit point.
    mask:  (n_shadows, M) booleans, True where the audit point was a member of that
           shadow's training set.
    """

    conf: np.ndarray
    mask: np.ndarray


def train_shadow_models(
    train_one: Callable[[np.ndarray, int], "object"],
    confidence_on_audit: Callable[["object", np.ndarray], np.ndarray],
    audit_idx: np.ndarray,
    helper_idx: np.ndarray,
    n_shadows: int,
    seed: int = 0,
    member_fraction: float = 0.5,
) -> ShadowData:
    """Train ``n_shadows`` shadow models and record their confidence on the audit pool.

    ``train_one(train_idx, seed) -> model`` trains a fresh model on the given indices
    (the careless procedure), and ``confidence_on_audit(model, audit_idx)`` returns
    that model's per-point confidence on the audit pool (already logit-scaled). Each
    shadow sees a random half of the audit pool plus the shared helper set.
    """
    rng = np.random.default_rng(seed)
    m = len(audit_idx)
    conf = np.zeros((n_shadows, m), dtype=np.float64)
    mask = np.zeros((n_shadows, m), dtype=bool)

    for s in range(n_shadows):
        is_member = rng.random(m) < member_fraction
        train_idx = np.concatenate([audit_idx[is_member], helper_idx])
        model = train_one(train_idx, seed + 1 + s)
        conf[s] = confidence_on_audit(model, audit_idx)
        mask[s] = is_member
    return ShadowData(conf=conf, mask=mask)


def _gaussian_logpdf(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Log density of a Gaussian, evaluated pointwise. std is floored for stability."""
    std = np.maximum(std, 1e-3)
    return -0.5 * np.log(2.0 * np.pi * std * std) - 0.5 * ((x - mean) / std) ** 2


def lira_scores(target_conf: np.ndarray, shadows: ShadowData) -> np.ndarray:
    """LiRA membership score per audit point: log-likelihood ratio IN vs OUT.

    For each point we fit the member ("IN") and non-member ("OUT") confidence
    distributions from the shadows (a per-point mean, and a pooled global standard
    deviation that is robust when there are only a few shadows), then score the
    target's confidence by how much more likely it is under IN than under OUT. A
    higher score means "more likely a member".
    """
    target_conf = np.asarray(target_conf, dtype=np.float64)
    n_shadows, m = shadows.conf.shape

    in_mean = np.zeros(m)
    out_mean = np.zeros(m)
    in_resid = []   # residuals pooled across points to estimate a shared variance
    out_resid = []
    for j in range(m):
        in_vals = shadows.conf[shadows.mask[:, j], j]
        out_vals = shadows.conf[~shadows.mask[:, j], j]
        # Fall back to the global mean for a point that was always IN or always OUT.
        in_mean[j] = in_vals.mean() if in_vals.size > 0 else shadows.conf[:, j].mean()
        out_mean[j] = out_vals.mean() if out_vals.size > 0 else shadows.conf[:, j].mean()
        if in_vals.size > 1:
            in_resid.append(in_vals - in_mean[j])
        if out_vals.size > 1:
            out_resid.append(out_vals - out_mean[j])

    # Pooled standard deviations (one for IN, one for OUT). With few shadows this is
    # far more stable than a separate variance per point.
    in_std = np.std(np.concatenate(in_resid)) if in_resid else 1.0
    out_std = np.std(np.concatenate(out_resid)) if out_resid else 1.0
    in_std = np.full(m, max(in_std, 1e-3))
    out_std = np.full(m, max(out_std, 1e-3))

    ll_in = _gaussian_logpdf(target_conf, in_mean, in_std)
    ll_out = _gaussian_logpdf(target_conf, out_mean, out_std)
    return ll_in - ll_out


def threshold_attack(target_true_label_prob: np.ndarray) -> np.ndarray:
    """The shadow-free baseline: the membership score is just confidence on the true label."""
    return np.asarray(target_true_label_prob, dtype=np.float64)


def evaluate_attack(membership_truth: np.ndarray, scores: np.ndarray, fprs=(0.001, 0.01, 0.1)) -> Dict[str, float]:
    """Score an attack: AUROC plus TPR at low FPR, the metric that actually matters."""
    return attack_report(membership_truth.astype(int), scores, fprs=fprs)


def run_lira(
    target_conf_audit: np.ndarray,
    shadows: ShadowData,
    membership_truth: np.ndarray,
    fprs=(0.001, 0.01, 0.1),
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Convenience wrapper: compute LiRA scores for a target and score the attack."""
    scores = lira_scores(target_conf_audit, shadows)
    return scores, evaluate_attack(membership_truth, scores, fprs=fprs)
