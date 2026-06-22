"""Turn a results dict into the figure and the short text summary.

The figure is the one the README shows, and it is built to make the project's whole
point legible at a glance: as the privacy budget gets stronger (epsilon smaller, and
finally "no DP" on the right), the model's utility changes one way and the attacker's
success changes the other. Two panels, optionally three:

  * left  - utility (test AUROC) across the privacy budgets and the no-privacy
            baseline.
  * middle- the membership attacker's true-positive rate at a 1 percent
            false-positive rate, as bars, with the chance line marked. This is the
            measured leakage that the formal epsilon is supposed to bound.
  * right - (only when the generator pillar ran) the synthetic-data story: utility of
            synthetic data (TSTR) and how much the generator leaks, non-private
            versus DP.

Matplotlib runs on the Agg backend so this works with no display, on a server or in
CI. Nothing here computes results; it only renders what the pipeline produced.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_BLUE = "#2b6cb0"
_RED = "#c0392b"
_GREY = "#718096"
_GREEN = "#2f855a"


def _ordered_dp(results: Dict) -> List[Dict]:
    """DP entries sorted by epsilon ascending (strongest privacy first)."""
    return sorted(results["dp"], key=lambda d: d["epsilon_target"])


def _utility_and_attack_series(results: Dict, fpr: float) -> Tuple[List[str], List[float], List[float]]:
    """Build aligned (labels, utility, attack-TPR) lists: DP points then the baseline."""
    dp = _ordered_dp(results)
    labels = [f"\u03b5={int(d['epsilon_target']) if float(d['epsilon_target']).is_integer() else d['epsilon_target']}" for d in dp]
    util = [d["test_auroc"] for d in dp]
    attack = [d["attack"][f"tpr_at_fpr_{fpr}"] for d in dp]
    # the no-privacy baseline on the far right
    labels.append("no DP")
    util.append(results["careless"]["test_auroc"])
    attack.append(results["careless"]["attack"][f"tpr_at_fpr_{fpr}"])
    return labels, util, attack


def make_figure(results: Dict, out_path: str) -> str:
    """Render the headline figure to ``out_path`` (PNG). Returns the path written."""
    fpr = results.get("headline_fpr", 0.1)
    labels, util, _ = _utility_and_attack_series(results, fpr)
    # stable leakage summaries for the figure: attack AUROC and TPR at 10% FPR.
    dp = _ordered_dp(results)
    auroc_series = [d["attack"]["attack_auroc"] for d in dp] + [results["careless"]["attack"]["attack_auroc"]]
    tpr10_series = [d["attack"]["tpr_at_fpr_0.1"] for d in dp] + [results["careless"]["attack"]["tpr_at_fpr_0.1"]]
    has_gen = results.get("generator") is not None
    n_panels = 3 if has_gen else 2

    fig, axes = plt.subplots(1, n_panels, figsize=(5.2 * n_panels, 4.4))
    xs = list(range(len(labels)))

    # ---- panel 1: utility ----
    ax = axes[0]
    ax.plot(xs, util, "-o", color=_BLUE, linewidth=2, markersize=7)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.45, 1.0)
    ax.axhline(0.5, color=_GREY, linestyle=":", linewidth=1)
    ax.set_ylabel("test AUROC (higher = more useful)")
    ax.set_xlabel("privacy budget  (stronger \u2190    \u2192 weaker)")
    ax.set_title("Utility vs privacy budget")
    for xi, v in zip(xs, util):
        ax.annotate(f"{v:.2f}", (xi, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax.grid(True, alpha=0.25)

    # ---- panel 2: attack leakage (two stable summaries) ----
    ax = axes[1]
    ax.plot(xs, auroc_series, "-o", color=_RED, linewidth=2, markersize=7, label="attack AUROC")
    ax.plot(xs, tpr10_series, "-s", color="#d98c00", linewidth=2, markersize=7, label="attacker TPR @ 10% FPR")
    ax.axhline(0.5, color=_RED, linestyle=":", linewidth=1, alpha=0.6)
    ax.axhline(0.1, color="#d98c00", linestyle=":", linewidth=1, alpha=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("membership leakage (lower = more private)")
    ax.set_xlabel("privacy budget  (stronger \u2190    \u2192 weaker)")
    ax.set_title("What the attack achieves")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.25)

    # ---- panel 3: synthetic data ----
    if has_gen:
        ax = axes[2]
        gen = results["generator"]
        groups = ["TSTR\n(utility)", "gen-MIA AUROC\n(leakage)"]
        plain_vals = [gen["plain"]["tstr"], gen["plain"]["gen_mia"]["attack_auroc"]]
        dp_vals = [gen["dp"]["tstr"], gen["dp"]["gen_mia"]["attack_auroc"]]
        gx = range(len(groups))
        w = 0.36
        ax.bar([i - w / 2 for i in gx], plain_vals, width=w, color=_RED, alpha=0.85, label="non-private generator")
        ax.bar([i + w / 2 for i in gx], dp_vals, width=w, color=_GREEN, alpha=0.85, label=f"DP generator (\u03b5={int(gen['epsilon_target'])})")
        ax.axhline(0.5, color=_GREY, linestyle=":", linewidth=1)
        ax.set_xticks(list(gx))
        ax.set_xticklabels(groups)
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel("AUROC")
        ax.set_title("DP synthetic data: utility (TSTR) and leakage (gen-MIA)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("LeakLab: the gap between the privacy guarantee and the real attack", fontsize=13, y=1.02)
    fig.tight_layout()

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def summarize(results: Dict) -> str:
    """A compact text summary of the headline numbers, printed by the demo."""
    c = results["careless"]
    ca = c["attack"]
    lines = [
        "LeakLab results",
        "===============",
        f"data: {results['dataset_meta']['source']}  |  profile: {results['profile']}  |  device: {results['device']}",
        f"model parameters: {results.get('n_params', 'n/a')}",
        "",
        "Pillar 1+2  careless baseline and the attack on it",
        f"  utility (test AUROC):     {c['test_auroc']:.3f}   (train AUROC {c['train_auroc']:.3f})",
        f"  attack AUROC:             {ca['attack_auroc']:.3f}",
        f"  attack TPR @ 10% FPR:     {ca['tpr_at_fpr_0.1']:.3f}   (chance = 0.10)",
        f"  attack TPR @ 1% FPR:      {ca['tpr_at_fpr_0.01']:.3f}   (chance = 0.01, high variance at this scale)",
        "",
        "Pillar 3  the same model under differential privacy",
    ]
    for d in _ordered_dp(results):
        a = d["attack"]
        lines.append(
            f"  eps~{d['epsilon']:.1f} (sigma={d['noise_multiplier']:.2f}): "
            f"utility {d['test_auroc']:.3f}, attack AUROC {a['attack_auroc']:.3f}, TPR@10%FPR {a['tpr_at_fpr_0.1']:.3f}"
        )
    if results.get("generator") is not None:
        g = results["generator"]
        dup = g["plain"]["nn_check"]["duplicate_fraction"]
        gmia = g["plain"]["gen_mia"]["attack_auroc"]
        if gmia >= 0.6 and dup < 0.1:
            note = ("the non-private generator looks private by the duplicate check "
                    "(few near-duplicates) yet leaks under the membership attack")
        elif gmia < 0.55 and dup >= 0.3:
            note = ("the duplicate check flags many near-duplicates, yet the membership "
                    "attack finds no per-patient leak: a single naive check is not a "
                    "reliable privacy signal")
        elif gmia >= 0.6:
            note = "the non-private generator leaks under the membership attack"
        else:
            note = ("the duplicate check and the membership attack can disagree, so "
                    "neither one alone is a reliable privacy signal")
        lines += [
            "",
            "Pillar 4  DP synthetic data",
            f"  non-private generator: TSTR {g['plain']['tstr']:.3f}, "
            f"gen-MIA AUROC {g['plain']['gen_mia']['attack_auroc']:.3f}, "
            f"duplicate fraction {g['plain']['nn_check']['duplicate_fraction']:.2f}",
            f"  DP generator (eps~{g['dp']['epsilon']:.1f}): TSTR {g['dp']['tstr']:.3f}, "
            f"gen-MIA AUROC {g['dp']['gen_mia']['attack_auroc']:.3f}",
            f"  (note: {note})",
        ]
    return "\n".join(lines)


def save_results_json(results: Dict, path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        json.dump(results, fh, indent=2)
    return path
