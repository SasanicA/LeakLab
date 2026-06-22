"""Load the real dataset (PneumoniaMNIST) when it is available, fall back otherwise.

The target dataset for LeakLab is PneumoniaMNIST from the MedMNIST v2 collection:
real pediatric chest X-rays, downsized to 28x28 grayscale, labelled pneumonia vs
normal. It is small enough to run on a laptop and has a published baseline (about
0.95 AUC), which makes it a fair, recognisable benchmark for a privacy study on
genuine medical images.

But MedMNIST has to download its weights, and a fresh checkout (or an offline
machine, or CI) may not have them. So this loader mirrors the fallback pattern used
across my other projects: it tries the real thing first and quietly drops to the
synthetic cohort if the package or the download is unavailable, printing one line so
you always know which data you are looking at. Either way the rest of the pipeline
sees the same shapes, so nothing downstream cares where the images came from.

To force the synthetic cohort (for a fast, deterministic run) pass
``prefer_real=False`` or set the dataset name to "synthetic".
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from .synthetic_images import CohortConfig, generate_cohort

# MedMNIST dataset flags we know how to read. PneumoniaMNIST is the headline one;
# BreastMNIST is a useful second binary task on real images.
_BINARY_FLAGS = {"pneumoniamnist", "breastmnist"}


def _try_load_medmnist(flag: str) -> Optional[Tuple[np.ndarray, np.ndarray, Dict]]:
    """Attempt to load a real MedMNIST binary dataset; return None on any failure."""
    try:
        import medmnist  # type: ignore
        from medmnist import INFO  # type: ignore
    except Exception as exc:  # noqa: BLE001 - any import problem -> fall back
        print(f"[data] medmnist not available ({exc}); using the synthetic cohort.")
        return None

    try:
        info = INFO[flag]
        DataClass = getattr(medmnist, info["python_class"])
        # Pull all three official splits and concatenate; LeakLab makes its own
        # splits downstream so the membership-inference setup is under our control.
        parts_x, parts_y = [], []
        for split in ("train", "val", "test"):
            ds = DataClass(split=split, download=True)
            # imgs: (N, 28, 28) uint8 in [0, 255]; labels: (N, 1)
            parts_x.append(ds.imgs.astype(np.float32) / 255.0)
            parts_y.append(ds.labels.reshape(-1).astype(np.int64))
        images = np.concatenate(parts_x, axis=0)[:, None, :, :]  # (N, 1, 28, 28)
        labels = np.concatenate(parts_y, axis=0)
        meta = {
            "source": flag,
            "n_samples": int(images.shape[0]),
            "image_size": int(images.shape[-1]),
            "n_channels": 1,
            "n_classes": 2,
            "class_names": list(info["label"].values()),
            "prevalence": float(labels.mean()),
        }
        print(f"[data] loaded {flag}: {images.shape[0]} images from MedMNIST.")
        return images, labels, meta
    except Exception as exc:  # noqa: BLE001 - download/parse failure -> fall back
        print(f"[data] could not load {flag} ({exc}); using the synthetic cohort.")
        return None


def load_images(
    dataset: str = "synthetic",
    prefer_real: bool = True,
    cohort: CohortConfig | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Return (images, labels, meta) for the requested dataset, with a safe fallback.

    dataset: "synthetic" for the built-in cohort, or a MedMNIST flag such as
             "pneumoniamnist" / "breastmnist".
    prefer_real: if False, always use the synthetic cohort even for a MedMNIST name.

    images are float32 (N, 1, 28, 28) in [0, 1]; labels are int64 in {0, 1}.
    """
    name = dataset.strip().lower()
    if name != "synthetic" and prefer_real:
        if name not in _BINARY_FLAGS:
            print(f"[data] '{dataset}' is not a known binary MedMNIST flag; using synthetic.")
        else:
            real = _try_load_medmnist(name)
            if real is not None:
                return real
    return generate_cohort(cohort)
