"""The pipeline: run all four pillars end to end and return one results object.

This ties the pieces together in the order the project's story runs:

  1. Train a careless baseline classifier and measure its utility.
  2. Train shadow models and run the membership inference attack on the baseline.
     This is the "what does a real attacker get" number.
  3. Re-train the same model with DP-SGD at a sweep of privacy budgets (epsilon),
     measuring utility and re-running the attack each time. This is the spine: the
     formal guarantee next to the measured leakage.
  4. (Optionally) train a non-private and a DP generator, and evaluate the synthetic
     data on utility, fidelity, and a generator membership attack, including the
     naive nearest-neighbour check that the attack is meant to expose.

Everything is driven by a Settings object, so the same code runs the tiny smoke
profile and the full default profile. The return value is a plain nested dict of
numbers (with NumPy scalars cast to float), which ``report.py`` turns into the
figure and which the tests assert against.
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np
import torch

from .attacks.membership import evaluate_attack, run_lira, threshold_attack, train_shadow_models
from .config import Settings
from .data.dataset import make_membership_split, sample_membership_mask, to_tensors
from .data.medmnist_loader import load_images
from .eval.metrics import logit_confidence
from .eval.synthetic import fidelity_distance, nearest_neighbor_check, tstr_auroc
from .models.classifier import build_classifier, count_parameters
from .models.generator import (
    ConditionalVAE, reconstruction_loss_per_example, sample_synthetic, train_vae_plain, vae_single_loss,
)
from .privacy.dp_sgd import DPConfig, train_dp, train_dp_loop
from .train.train import evaluate, predict_proba, train_plain, true_label_confidence


def _f(x) -> float:
    """Cast a possibly-NumPy scalar to a plain float, so results are JSON-friendly."""
    return float(x)


def _clean(report: Dict[str, float]) -> Dict[str, float]:
    return {k: _f(v) for k, v in report.items()}


def _build_closures(
    x: torch.Tensor, y: torch.Tensor, settings: Settings
) -> Tuple[Callable, Callable]:
    """Return (train_one, conf_on_audit): a careless trainer and a confidence reader.

    ``train_one(train_idx, seed)`` trains a fresh careless model on the given indices.
    ``conf_on_audit(model, audit_idx)`` returns that model's logit-scaled confidence
    on the audit points, the per-point signal the attack consumes. Both shadows and
    the target use these, which is what keeps the attack's comparisons valid.
    """
    def train_one(train_idx: np.ndarray, seed: int):
        model = build_classifier(width=settings.width).to(settings.device)
        model, _ = train_plain(model, x, y, train_idx, settings.careless, seed=seed, optimizer_name="adam")
        return model

    def conf_on_audit(model, audit_idx: np.ndarray) -> np.ndarray:
        return logit_confidence(true_label_confidence(model, x, y, audit_idx))

    return train_one, conf_on_audit


def _feature_fn(model) -> Callable[[torch.Tensor], np.ndarray]:
    """Penultimate features of the baseline classifier, used for the fidelity proxy."""
    @torch.no_grad()
    def f(images: torch.Tensor) -> np.ndarray:
        model.eval()
        h = model.features(images)
        feat = model.head[:3](h)  # Flatten, Linear, ReLU -> 64-dim penultimate features
        return feat.cpu().numpy()
    return f


def run_pipeline(settings: Settings, verbose: bool = True) -> Dict:
    """Run all configured pillars and return the full results dictionary."""
    torch.manual_seed(settings.seed)
    if settings.device == "cpu":
        torch.set_num_threads(1)

    # ---- data ----
    images, labels, meta = load_images(settings.dataset, prefer_real=settings.prefer_real, cohort=settings.cohort)
    x, y = to_tensors(images, labels, device=settings.device)
    split = make_membership_split(len(labels), settings.n_audit, settings.n_helper, settings.n_test, seed=settings.seed)
    if verbose:
        print(f"[pipeline] data: {meta['source']} ({len(labels)} images); split {split.summary()}")

    train_one, conf_on_audit = _build_closures(x, y, settings)

    # one membership assignment, shared by the careless and every DP target so the
    # ground truth is identical and the comparison is apples to apples.
    rng = np.random.default_rng(settings.seed + 1)
    target_mask = sample_membership_mask(len(split.audit), rng)
    target_train = np.concatenate([split.audit[target_mask], split.helper])

    results: Dict = {
        "profile": settings.profile,
        "device": settings.device,
        "dataset_meta": meta,
        "split": split.summary(),
        "headline_fpr": settings.headline_fpr,
        "epsilons": list(settings.epsilons),
    }

    # ---- pillar 1: careless baseline ----
    if verbose:
        print("[pipeline] training careless baseline ...")
    careless = train_one(target_train, seed=settings.seed + 100)
    results["n_params"] = count_parameters(careless)
    careless_util = evaluate(careless, x, y, split.test)
    careless_train = evaluate(careless, x, y, target_train)

    # ---- pillar 2: shadow models + attack on the baseline ----
    if verbose:
        print(f"[pipeline] training {settings.n_shadows} shadow models ...")
    shadows = train_shadow_models(
        train_one, conf_on_audit, split.audit, split.helper, n_shadows=settings.n_shadows, seed=settings.seed + 7
    )
    careless_conf = conf_on_audit(careless, split.audit)
    _, careless_attack = run_lira(careless_conf, shadows, target_mask, fprs=settings.fpr_grid)
    careless_thresh = evaluate_attack(
        target_mask, threshold_attack(true_label_confidence(careless, x, y, split.audit)), fprs=settings.fpr_grid
    )
    results["careless"] = {
        "train_auroc": _f(careless_train["auroc"]),
        "test_auroc": _f(careless_util["auroc"]),
        "test_accuracy": _f(careless_util["accuracy"]),
        "attack": _clean(careless_attack),
        "threshold_attack": _clean(careless_thresh),
    }
    if verbose:
        print(f"           careless: test AUROC {careless_util['auroc']:.3f}, "
              f"attack TPR@{settings.headline_fpr:.0%}FPR {careless_attack[f'tpr_at_fpr_{settings.headline_fpr}']:.3f}")

    # ---- pillar 3: DP sweep ----
    results["dp"] = []
    for eps in settings.epsilons:
        if verbose:
            print(f"[pipeline] training DP model at epsilon={eps} ...")
        model = build_classifier(width=settings.width).to(settings.device)
        model, info = train_dp(
            model, x, y, target_train,
            DPConfig(max_grad_norm=settings.max_grad_norm, target_epsilon=eps, delta=settings.delta),
            settings.dp_train, seed=settings.seed + 100,
        )
        util = evaluate(model, x, y, split.test)
        _, attack = run_lira(conf_on_audit(model, split.audit), shadows, target_mask, fprs=settings.fpr_grid)
        results["dp"].append({
            "epsilon_target": _f(eps),
            "epsilon": _f(info["epsilon"]),
            "noise_multiplier": _f(info["noise_multiplier"]),
            "test_auroc": _f(util["auroc"]),
            "test_accuracy": _f(util["accuracy"]),
            "attack": _clean(attack),
        })
        if verbose:
            print(f"           eps={eps}: test AUROC {util['auroc']:.3f}, "
                  f"attack TPR@{settings.headline_fpr:.0%}FPR {attack[f'tpr_at_fpr_{settings.headline_fpr}']:.3f}")

    # ---- pillar 4: DP synthetic data ----
    if settings.run_generator:
        results["generator"] = _run_generator_pillar(x, y, split, target_mask, target_train, careless, settings, verbose)
    else:
        results["generator"] = None

    return results


def _run_generator_pillar(
    x: torch.Tensor, y: torch.Tensor, split, target_mask: np.ndarray, target_train: np.ndarray,
    baseline_model, settings: Settings, verbose: bool,
) -> Dict:
    """Train non-private and DP generators; evaluate utility, fidelity, and leakage."""
    feature_fn = _feature_fn(baseline_model)
    real_for_fid = x[split.test]

    # non-private generator
    if verbose:
        print("[pipeline] training non-private generator ...")
    vae = ConditionalVAE().to(settings.device)
    vae = train_vae_plain(vae, x, y, target_train, epochs=settings.gen_epochs, lr=settings.gen_lr, beta=settings.gen_beta, seed=settings.seed + 1)
    sx, sy = sample_synthetic(vae, settings.gen_samples_per_class, seed=settings.seed + 2, device=settings.device)
    plain = {
        "tstr": _f(tstr_auroc(sx, sy, x, y, split.test, width=settings.width, seed=settings.seed + 3)),
        "fidelity": _f(fidelity_distance(real_for_fid, sx, feature_fn)),
        "nn_check": {k: _f(v) for k, v in nearest_neighbor_check(sx, x[target_train]).items()},
        "gen_mia": _clean(evaluate_attack(
            target_mask, -reconstruction_loss_per_example(vae, x, y, split.audit), fprs=settings.fpr_grid)),
    }

    # DP generator
    if verbose:
        print(f"[pipeline] training DP generator at epsilon={settings.gen_epsilon} ...")
    dvae = ConditionalVAE().to(settings.device)
    from .privacy.dp_sgd import TrainConfig
    dvae, info = train_dp_loop(
        dvae, x, y, target_train,
        DPConfig(max_grad_norm=settings.max_grad_norm, target_epsilon=settings.gen_epsilon, delta=settings.delta),
        TrainConfig(epochs=settings.gen_dp_epochs, batch_size=64, lr=settings.gen_dp_lr),
        vae_single_loss, seed=settings.seed + 1,
    )
    dsx, dsy = sample_synthetic(dvae, settings.gen_samples_per_class, seed=settings.seed + 2, device=settings.device)
    dp = {
        "epsilon": _f(info["epsilon"]),
        "tstr": _f(tstr_auroc(dsx, dsy, x, y, split.test, width=settings.width, seed=settings.seed + 3)),
        "fidelity": _f(fidelity_distance(real_for_fid, dsx, feature_fn)),
        "gen_mia": _clean(evaluate_attack(
            target_mask, -reconstruction_loss_per_example(dvae, x, y, split.audit), fprs=settings.fpr_grid)),
    }
    if verbose:
        print(f"           non-private generator: TSTR {plain['tstr']:.3f}, "
              f"gen-MIA AUROC {plain['gen_mia']['attack_auroc']:.3f}; "
              f"DP: TSTR {dp['tstr']:.3f}, gen-MIA AUROC {dp['gen_mia']['attack_auroc']:.3f}")
    return {"epsilon_target": settings.gen_epsilon, "plain": plain, "dp": dp}
