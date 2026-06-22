"""Turn a cohort into the splits the privacy experiments need, and into tensors.

Most of this file is one idea: a membership inference attack needs a very specific
data layout, and it is cleaner to build it once here than to scatter it through the
attack code. The layout has three disjoint pools:

  * audit pool   - the points whose membership we will attack. For any one model,
                   a random half of these are members (they were trained on) and
                   the other half are non-members. The attack's whole job is to tell
                   which is which.
  * helper pool  - extra training data every model also sees, so a model trained on
                   "members + helper" has enough examples to actually learn the task.
                   Helper points are never attacked; they just make training realistic.
  * test pool    - never trained on by anyone, used only to measure utility (the test
                   AUROC / accuracy that says whether the model is still a good
                   classifier).

A target model is trained on (its members + helper). Each shadow model gets a fresh
random member/non-member assignment over the same audit pool, which is how the
attack learns, per point, what "trained on this" versus "not trained on this" looks
like. Keeping the audit pool fixed across all models is what makes those per-point
comparisons valid.

The rest is small torch glue. Images are already dense little arrays, so there is no
need for a DataLoader with workers (which is also kinder to a one-core machine); we
just hold tensors and hand out shuffled index batches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class MembershipSplit:
    """Index arrays into the cohort. Everything downstream indexes through these."""

    audit: np.ndarray   # (M,) indices whose membership is attacked
    helper: np.ndarray  # (H,) shared training indices, never attacked
    test: np.ndarray    # (T,) held-out indices, never trained on

    def summary(self) -> dict:
        return {"n_audit": int(self.audit.size), "n_helper": int(self.helper.size), "n_test": int(self.test.size)}


def make_membership_split(
    n_total: int,
    n_audit: int,
    n_helper: int,
    n_test: int,
    seed: int = 0,
) -> MembershipSplit:
    """Partition ``n_total`` example indices into audit / helper / test pools.

    Raises if the requested sizes do not fit, because a silent truncation here would
    quietly change the privacy experiment.
    """
    if n_audit + n_helper + n_test > n_total:
        raise ValueError(
            f"Requested {n_audit}+{n_helper}+{n_test} > {n_total} available examples."
        )
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total)
    audit = perm[:n_audit]
    helper = perm[n_audit : n_audit + n_helper]
    test = perm[n_audit + n_helper : n_audit + n_helper + n_test]
    return MembershipSplit(audit=audit, helper=helper, test=test)


def sample_membership_mask(n_audit: int, rng: np.random.Generator, member_fraction: float = 0.5) -> np.ndarray:
    """A boolean mask over the audit pool: True = this point is a member (IN).

    Each model (target or shadow) draws one of these. On average half the audit
    points are members, which keeps the attack's positive and negative classes
    balanced.
    """
    return rng.random(n_audit) < member_fraction


def to_tensors(images: np.ndarray, labels: np.ndarray, device: torch.device | str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    """NumPy cohort -> (float image tensor, long label tensor) on the given device."""
    x = torch.from_numpy(np.ascontiguousarray(images)).float().to(device)
    y = torch.from_numpy(np.ascontiguousarray(labels)).long().to(device)
    return x, y


def iterate_minibatches(
    n: int, batch_size: int, rng: np.random.Generator, shuffle: bool = True
) -> Iterator[np.ndarray]:
    """Yield arrays of row indices, one minibatch at a time.

    Used by the plain trainer. DP-SGD has its own sampler in ``privacy/dp_sgd.py``
    because the privacy accounting cares exactly how minibatches are drawn.
    """
    order = rng.permutation(n) if shuffle else np.arange(n)
    for start in range(0, n, batch_size):
        yield order[start : start + batch_size]
