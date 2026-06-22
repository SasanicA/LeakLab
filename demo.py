"""One-click demo: run the whole LeakLab pipeline and write the results figure.

This is the file to run first. It asks whether to use CPU or GPU, runs all the
configured pillars, prints the headline numbers, and saves the figure the README
shows. By default it runs the full ("default") profile; pass --smoke for the tiny,
fast version, which is also what the tests use.

    python demo.py            # full run (a few minutes on CPU)
    python demo.py --smoke    # quick run (about a minute on CPU)
    python demo.py --cpu      # skip the prompt and force CPU
"""

from __future__ import annotations

import argparse
import os
import sys

# Make `leaklab` importable when running this file directly from the repo root.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from leaklab.config import get_settings  # noqa: E402
from leaklab.pipeline import run_pipeline  # noqa: E402
from leaklab.report import make_figure, save_results_json, summarize  # noqa: E402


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
