"""Tutorial 02: the same idea, now with the real model and the real attack.

Tutorial 01 showed the whole story in NumPy. This one repeats it with the actual
LeakLab building blocks: the GroupNorm CNN, DP-SGD with the RDP accountant, and the
LiRA shadow-model attack, on the synthetic chest-X-ray-like cohort. It is a smaller,
hand-wired version of what ``pipeline.py`` runs, so you can read each step.

It needs PyTorch. It stays small on purpose (a few shadow models, a few epochs) so it
finishes in well under a minute on a CPU. The numbers are noisier than the full
default run; the point is to see the moving parts, not to quote results.

Run it with: python tutorial/02_pipeline_with_models.py
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from leaklab.attacks.membership import run_lira, train_shadow_models  # noqa: E402
from leaklab.data.dataset import make_membership_split, sample_membership_mask, to_tensors  # noqa: E402
from leaklab.data.synthetic_images import CohortConfig, generate_cohort  # noqa: E402
from leaklab.eval.metrics import logit_confidence  # noqa: E402
from leaklab.models.classifier import build_classifier  # noqa: E402
from leaklab.privacy.dp_sgd import DPConfig, TrainConfig, train_dp  # noqa: E402
from leaklab.train.train import evaluate, train_plain, true_label_confidence  # noqa: E402


def main():
    torch.manual_seed(0)
    torch.set_num_threads(1)

    # 1) A small synthetic cohort, and the membership split (audit / helper / test).
    images, labels, _ = generate_cohort(CohortConfig(n_samples=800, signal_strength=0.31, identity_noise=0.62, seed=0))
    x, y = to_tensors(images, labels)
    split = make_membership_split(len(labels), n_audit=150, n_helper=100, n_test=300, seed=0)
    print(f"cohort: {len(labels)} images; split {split.summary()}\n")

    # The careless trainer and the confidence reader, shared by target and shadows.
    careless_cfg = TrainConfig(epochs=30, batch_size=32, lr=1e-3)

    def train_one(train_idx, seed):
        m = build_classifier(width=16)
        m, _ = train_plain(m, x, y, train_idx, careless_cfg, seed=seed, optimizer_name="adam")
        return m

    def conf_on_audit(model, audit_idx):
        return logit_confidence(true_label_confidence(model, x, y, audit_idx))

    # 2) Train the careless target on (its members + helper).
    rng = np.random.default_rng(1)
    mask = sample_membership_mask(len(split.audit), rng)
    target_train = np.concatenate([split.audit[mask], split.helper])
    print("Training careless model ...")
    careless = train_one(target_train, seed=100)
    tr = evaluate(careless, x, y, target_train)["auroc"]
    te = evaluate(careless, x, y, split.test)["auroc"]
    print(f"  train AUROC {tr:.3f}  vs  test AUROC {te:.3f}   (the gap is memorisation)\n")

    # 3) Shadow models + the LiRA attack on the careless model.
    print("Training 6 shadow models for the attack ...")
    shadows = train_shadow_models(train_one, conf_on_audit, split.audit, split.helper, n_shadows=6, seed=7)
    _, careless_attack = run_lira(conf_on_audit(careless, split.audit), shadows, mask)
    print(f"  careless attack AUROC {careless_attack['attack_auroc']:.3f}, "
          f"TPR@10%FPR {careless_attack['tpr_at_fpr_0.1']:.3f}\n")

    # 4) Retrain the same model under DP at epsilon = 8, then re-attack with the same shadows.
    print("Training DP model at epsilon=8 ...")
    dp = build_classifier(width=16)
    dp, info = train_dp(dp, x, y, target_train, DPConfig(max_grad_norm=1.0, target_epsilon=8.0),
                        TrainConfig(epochs=30, batch_size=64, lr=0.3), seed=100)
    dp_te = evaluate(dp, x, y, split.test)["auroc"]
    _, dp_attack = run_lira(conf_on_audit(dp, split.audit), shadows, mask)
    print(f"  DP test AUROC {dp_te:.3f} (epsilon~{info['epsilon']:.1f}, sigma {info['noise_multiplier']:.2f})")
    print(f"  DP attack AUROC {dp_attack['attack_auroc']:.3f}, "
          f"TPR@10%FPR {dp_attack['tpr_at_fpr_0.1']:.3f}\n")

    print("Summary")
    print(f"  attack AUROC: {careless_attack['attack_auroc']:.3f} (careless) -> {dp_attack['attack_auroc']:.3f} (DP)")
    print(f"  utility:      {te:.3f} (careless) -> {dp_te:.3f} (DP)")
    print("  DP trades some utility to pull the attack toward chance. The full pipeline sweeps")
    print("  several epsilon values and adds the synthetic-data pillar on top of this.")


if __name__ == "__main__":
    main()
