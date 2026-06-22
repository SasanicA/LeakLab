"""One place for every knob: data sizes, training, privacy budgets, and the attack.

I keep configuration in a single module so a run is fully described by one Settings
object, and so the smoke profile (tiny, for tests and a quick look) and the default
profile (the one that produces the README figure) differ in data, not in code. The
device is resolved here too, including the CPU-or-GPU prompt the demo uses, because
which device you are on is just another setting.

Two profiles:
  * "default" - the configuration the headline results and the figure come from.
  * "smoke"   - deliberately tiny, so the whole pipeline and the test suite run in a
                minute on one CPU core. Numbers from the smoke profile are noisy by
                design; it exists to prove the machinery runs, not to be quoted.

Environment overrides, handy for CI and quick experiments:
  LEAKLAB_PROFILE = smoke | default
  LEAKLAB_DEVICE  = cpu | cuda
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

from .data.synthetic_images import CohortConfig
from .privacy.dp_sgd import DPConfig, TrainConfig

__version__ = "0.1.0"

# The project root is two levels up from this file: src/leaklab/config.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Settings:
    """Everything the pipeline needs for one end-to-end run."""

    profile: str = "default"
    device: str = "cpu"
    seed: int = 0

    # ---- data ----
    dataset: str = "synthetic"        # "synthetic" or a MedMNIST flag ("pneumoniamnist")
    prefer_real: bool = True          # if dataset is a MedMNIST flag, try to download it
    cohort: CohortConfig = field(default_factory=lambda: CohortConfig(
        n_samples=1500, signal_strength=0.31, identity_noise=0.62, seed=0))
    n_audit: int = 300
    n_helper: int = 200
    n_test: int = 500

    # ---- classifier + careless baseline ----
    width: int = 16
    careless: TrainConfig = field(default_factory=lambda: TrainConfig(epochs=60, batch_size=64, lr=1e-3))

    # ---- differential privacy sweep ----
    epsilons: Tuple[float, ...] = (8.0, 3.0, 1.0)
    max_grad_norm: float = 1.0
    delta: float = 1e-5
    dp_train: TrainConfig = field(default_factory=lambda: TrainConfig(epochs=40, batch_size=128, lr=0.3))

    # ---- membership inference attack ----
    n_shadows: int = 8
    fpr_grid: Tuple[float, ...] = (0.001, 0.01, 0.1)
    headline_fpr: float = 0.1

    # ---- synthetic-data pillar ----
    run_generator: bool = True
    gen_epsilon: float = 8.0
    gen_epochs: int = 40
    gen_lr: float = 1e-3
    gen_beta: float = 0.5
    gen_dp_epochs: int = 30
    gen_dp_lr: float = 0.5
    gen_samples_per_class: int = 400

    # ---- output ----
    # Generated run artifacts (the figure and results.json) go here. This folder
    # is git-ignored; the committed README image lives separately at
    # docs/screenshot.png, the same split OncoTimeline uses.
    output_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "examples" / "output")

    def ensure_dirs(self) -> None:
        """Create the output directory if it does not exist yet."""
        self.output_dir.mkdir(parents=True, exist_ok=True)


def default_settings() -> Settings:
    """The configuration the documented results and the figure come from."""
    return Settings(profile="default")


def smoke_settings() -> Settings:
    """A tiny configuration so the whole pipeline runs in about a minute on one core."""
    return Settings(
        profile="smoke",
        cohort=CohortConfig(n_samples=400, signal_strength=0.31, identity_noise=0.62, seed=0),
        n_audit=80, n_helper=50, n_test=120,
        careless=TrainConfig(epochs=20, batch_size=32, lr=1e-3),
        epsilons=(8.0,),
        dp_train=TrainConfig(epochs=15, batch_size=64, lr=0.3),
        n_shadows=4,
        run_generator=False,   # the generator pillar is skipped in the fast profile
    )


def resolve_device(preferred: str | None = None, interactive: bool = False) -> str:
    """Decide whether to run on CPU or GPU.

    Order of precedence: an explicit ``preferred`` argument, then the LEAKLAB_DEVICE
    environment variable, then (if ``interactive`` and we are at a real terminal) a
    prompt, then a sensible default based on what is available. GPU requests fall
    back to CPU with a notice if CUDA is not present, rather than failing.
    """
    import torch

    has_cuda = torch.cuda.is_available()

    def _validate(choice: str) -> str:
        choice = choice.strip().lower()
        if choice.startswith("g") or choice == "cuda":
            if has_cuda:
                return "cuda"
            print("[config] GPU requested but CUDA is not available; using CPU.")
            return "cpu"
        return "cpu"

    if preferred:
        return _validate(preferred)
    env = os.environ.get("LEAKLAB_DEVICE")
    if env:
        return _validate(env)
    if interactive and sys.stdin.isatty():
        avail = "available" if has_cuda else "not available"
        answer = input(f"Run on [c]pu or [g]pu? (CUDA is {avail}) [c/g]: ")
        return _validate(answer or "c")
    return "cuda" if has_cuda else "cpu"


def get_settings(profile: str | None = None, device: str | None = None, interactive: bool = False) -> Settings:
    """Build a Settings object, honouring the profile/device arguments and env vars."""
    profile = profile or os.environ.get("LEAKLAB_PROFILE", "default")
    settings = smoke_settings() if profile == "smoke" else default_settings()
    settings.device = resolve_device(device, interactive=interactive)
    return settings
