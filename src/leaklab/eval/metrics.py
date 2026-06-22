"""Metrics, written out by hand so there is no hidden behaviour.

Two groups live here. The first is ordinary classifier quality (accuracy, AUROC):
the "is this still a useful model" numbers. The second is attack quality, and the
important one there is deliberately not accuracy. A membership inference attack is
only meaningful at a *low false-positive rate*: an attacker who flags half the world
as members to catch a few real ones has learned nothing. Following the membership
inference literature (Carlini et al.), LeakLab reports the attacker's true-positive
rate at a small fixed false-positive rate (TPR at, say, 1 percent FPR). That single
number is how the privacy results are judged, so it gets a careful implementation.

Everything is NumPy. No scikit-learn dependency, partly to keep the install light
and partly because writing the ROC out makes the "TPR at low FPR" idea concrete.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np


def accuracy(y_true: Sequence[int], y_prob: Sequence[float], threshold: float = 0.5) -> float:
    """Fraction correct at a probability threshold."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    if y_true.size == 0:
        return float("nan")
    return float((y_pred == y_true).mean())


def auroc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Area under the ROC curve via the rank-sum (Mann-Whitney) identity.

    AUROC is the probability that a random positive scores above a random negative.
    Undefined when only one class is present, in which case we return NaN rather
    than raising.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    # Rank all scores; the average rank of positives gives the U statistic.
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    # Resolve ties by averaging ranks within equal-score groups.
    _assign_tie_ranks(y_score, ranks)
    rank_sum_pos = ranks[y_true == 1].sum()
    u = rank_sum_pos - pos.size * (pos.size + 1) / 2.0
    return float(u / (pos.size * neg.size))


def _assign_tie_ranks(scores: np.ndarray, ranks: np.ndarray) -> None:
    """Replace ranks of equal scores by their average, in place (standard tie handling)."""
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    i = 0
    n = len(scores)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            avg = (ranks[order[i]] + ranks[order[j]]) / 2.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg
        i = j + 1


def roc_curve(y_true: Sequence[int], y_score: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (fpr, tpr, thresholds), sorted by decreasing threshold.

    Higher score is predicted "positive" (member). This is the curve the attack
    metric reads off.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]

    p = max(int((y_true == 1).sum()), 1)
    n = max(int((y_true == 0).sum()), 1)

    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    tpr = tp / p
    fpr = fp / n
    # Prepend the (0, 0) origin so interpolation at very low FPR is well defined.
    fpr = np.concatenate([[0.0], fpr])
    tpr = np.concatenate([[0.0], tpr])
    thresholds = np.concatenate([[np.inf], s_sorted])
    return fpr, tpr, thresholds


def tpr_at_fpr(y_true: Sequence[int], y_score: Sequence[float], target_fpr: float = 0.01) -> float:
    """True-positive rate at (or just below) a target false-positive rate.

    This is the headline attack metric. We take the largest TPR achievable without
    the FPR exceeding the target, interpolating linearly between ROC points so a
    target like 1 percent is meaningful even on a modest number of audit points.
    """
    fpr, tpr, _ = roc_curve(y_true, y_score)
    if target_fpr <= fpr[0]:
        return float(tpr[0])
    if target_fpr >= fpr[-1]:
        return float(tpr[-1])
    # Linear interpolation of TPR as a function of FPR at the target.
    return float(np.interp(target_fpr, fpr, tpr))


def attack_report(y_true: Sequence[int], y_score: Sequence[float], fprs: Sequence[float] = (0.001, 0.01, 0.1)) -> Dict[str, float]:
    """Bundle the attack's quality: AUROC plus TPR at several low FPRs.

    The TPR-at-low-FPR entries are the ones that matter; the attack AUROC is
    included as a coarse summary, not as the verdict.
    """
    report: Dict[str, float] = {"attack_auroc": auroc(y_true, y_score)}
    for f in fprs:
        report[f"tpr_at_fpr_{f}"] = tpr_at_fpr(y_true, y_score, f)
    return report


def logit_confidence(prob_true: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Logit-scale a probability assigned to the true label (the LiRA 'phi' transform).

    Confidences pile up near 1 for memorised examples, which is hard to model as a
    Gaussian. Mapping p -> log(p / (1 - p)) spreads that pile out, so the per-point
    member / non-member distributions the attack fits are roughly Gaussian and far
    easier to separate.
    """
    p = np.clip(np.asarray(prob_true, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))
