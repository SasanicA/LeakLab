"""Console entry point for `leaklab-demo` (installed via pyproject scripts).

This mirrors demo.py, but as an importable module so it works after
`pip install -e .`. demo.py stays at the repo root for running straight from a
checkout without installing.
"""

from __future__ import annotations

import argparse

from .config import get_settings
from .pipeline import run_pipeline
from .report import make_figure, save_results_json, summarize


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LeakLab privacy audit pipeline.")
    parser.add_argument("--smoke", action="store_true", help="use the tiny, fast profile")
    parser.add_argument("--cpu", action="store_true", help="force CPU and skip the device prompt")
    parser.add_argument("--gpu", action="store_true", help="force GPU and skip the device prompt")
    parser.add_argument("--dataset", default=None, help="dataset name, e.g. pneumoniamnist (default: synthetic)")
    args = parser.parse_args()

    device = "cpu" if args.cpu else ("cuda" if args.gpu else None)
    profile = "smoke" if args.smoke else "default"
    settings = get_settings(profile=profile, device=device, interactive=(device is None))
    if args.dataset:
        settings.dataset = args.dataset
    settings.ensure_dirs()

    print(f"\nRunning LeakLab ({settings.profile} profile) on {settings.device}.\n")
    results = run_pipeline(settings, verbose=True)
    print("\n" + summarize(results) + "\n")

    out = settings.output_dir
    fig_path = make_figure(results, str(out / "screenshot.png"))
    json_path = save_results_json(results, str(out / "results.json"))
    print(f"figure written to:  {fig_path}")
    print(f"results written to: {json_path}")
    print(f"(to update the image shown in the README, copy {fig_path} over docs/screenshot.png)")


if __name__ == "__main__":
    main()
