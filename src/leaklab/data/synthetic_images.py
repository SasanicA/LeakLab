"""Generate a synthetic, chest-X-ray-like image cohort.

LeakLab is about privacy, not about a particular disease, so the default data is a
toy cohort I generate here. It exists for the same reason MiniTwinLab and
OncoTimeline ship synthetic data: the whole project then runs offline, with no
download, and the tests are fast and reproducible. The real target dataset is
PneumoniaMNIST (see ``medmnist_loader.py``); this is the fallback that always
works, and the place to understand what the pipeline expects.

The cohort is designed to make the privacy questions *visible*, which needs two
ingredients pulling in opposite directions:

  * A class signal, so a model can actually learn the task. Each image has a hidden
    label (0 = "normal", 1 = "abnormal"). Abnormal images get a soft bright patch
    in a region plus a bit more texture, on top of a lung-like base template shared
    by everyone. The signal is deliberately moderate, so the task is non-trivial
    (accuracy lands well below 100 percent) and a model has to genuinely work.

  * A per-image identity, so a model can *memorize* an individual example. Every
    image carries its own random speckle pattern. A model trained too hard on a
    small set will latch onto those idiosyncratic patterns, which is exactly the
    over-confidence a membership inference attack later detects.

That tension is the point: a careless model picks up both the signal (good) and the
identities (a privacy leak), and the rest of LeakLab measures the second part and
shows differential privacy suppressing it.

Everything is plain NumPy, deterministic given a seed, and returns images as float
arrays in [0, 1] with shape (N, 1, 28, 28) and integer labels in {0, 1}.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

IMG_SIZE = 28
N_CHANNELS = 1
N_CLASSES = 2
CLASS_NAMES = ("normal", "abnormal")


@dataclass(frozen=True)
class CohortConfig:
    """Knobs for the synthetic cohort. The defaults give a moderately hard task."""

    n_samples: int = 1200
    prevalence: float = 0.5          # fraction of abnormal (label 1) images
    signal_strength: float = 0.55    # how bright the class patch is (task difficulty)
    identity_noise: float = 0.45     # per-image speckle the model can memorize
    base_noise: float = 0.08         # small shared sensor-like noise
    seed: int = 42


def _lung_template(size: int) -> np.ndarray:
    """A smooth, vaguely thorax-shaped base image shared by every patient.

    Two soft dark ovals (the "lung fields") on a lighter background. It is only here
    so the images look like something and so the class patch has a plausible place
    to sit; the model cannot use the template to tell the classes apart because it
    is identical for everyone.
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    cy = (size - 1) / 2.0
    base = np.full((size, size), 0.55, dtype=np.float64)
    for cx in (size * 0.32, size * 0.68):
        oval = ((xx - cx) / (size * 0.16)) ** 2 + ((yy - cy) / (size * 0.30)) ** 2
        base -= 0.35 * np.exp(-oval)
    return np.clip(base, 0.0, 1.0)


def _class_patch(size: int, strength: float) -> np.ndarray:
    """The abnormal-class signal: a soft bright patch low in the right lung field.

    Only abnormal images get this added, scaled by ``strength``. It is the one thing
    that genuinely separates the classes, so a model that learns the task is learning
    to detect this patch (plus, unfortunately, the per-image speckle).
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    cx, cy = size * 0.66, size * 0.64
    patch = np.exp(-(((xx - cx) / (size * 0.13)) ** 2 + ((yy - cy) / (size * 0.13)) ** 2))
    return strength * patch


def generate_cohort(cfg: CohortConfig | None = None) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Generate (images, labels, meta).

    images: float32 array (N, 1, 28, 28) in [0, 1].
    labels: int64 array (N,) in {0, 1}.
    meta:   small dict describing the cohort, carried alongside the data like the
            other projects do, so loaders and the app never have to guess shapes.
    """
    cfg = cfg or CohortConfig()
    rng = np.random.default_rng(cfg.seed)

    template = _lung_template(IMG_SIZE)
    patch = _class_patch(IMG_SIZE, cfg.signal_strength)

    labels = (rng.random(cfg.n_samples) < cfg.prevalence).astype(np.int64)
    images = np.empty((cfg.n_samples, N_CHANNELS, IMG_SIZE, IMG_SIZE), dtype=np.float32)

    for i in range(cfg.n_samples):
        img = template.copy()
        if labels[i] == 1:
            # Abnormal: add the class patch, with a little per-image jitter in how
            # strong it is, so the signal is not pixel-identical every time. This
            # patch is the ONLY thing that generalises, so its strength sets the
            # ceiling on test accuracy.
            jitter = 1.0 + rng.normal(0.0, 0.15)
            img = img + np.clip(jitter, 0.4, 1.6) * patch
        # Per-image speckle: the memorizable "identity" of this example, applied to
        # every image equally so it carries no class information and can only be used
        # by a model that overfits individual examples.
        img += rng.normal(0.0, cfg.identity_noise, size=img.shape)
        # Small shared sensor-like noise on top.
        img += rng.normal(0.0, cfg.base_noise, size=img.shape)
        images[i, 0] = np.clip(img, 0.0, 1.0).astype(np.float32)

    meta = {
        "source": "synthetic",
        "n_samples": int(cfg.n_samples),
        "image_size": IMG_SIZE,
        "n_channels": N_CHANNELS,
        "n_classes": N_CLASSES,
        "class_names": list(CLASS_NAMES),
        "prevalence": float(labels.mean()),
        "seed": int(cfg.seed),
    }
    return images, labels, meta
