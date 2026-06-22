"""LeakLab: privacy-preserving medical imaging, audited with real attacks.

A small research project that trains a medical-image classifier, measures how much
it leaks about its training patients with a membership inference attack, retrains it
under differential privacy, and extends the same audit to synthetic data. The point
is the gap between the formal privacy guarantee (epsilon) and what an attacker
actually achieves.

Quick start:
    from leaklab import get_settings, run_pipeline
    results = run_pipeline(get_settings(profile="smoke"))
"""

from .config import Settings, __version__, default_settings, get_settings, smoke_settings
from .pipeline import run_pipeline

__all__ = [
    "Settings",
    "get_settings",
    "default_settings",
    "smoke_settings",
    "run_pipeline",
    "__version__",
]
