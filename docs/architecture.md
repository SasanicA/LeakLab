# Architecture

A short map of how LeakLab is put together, for anyone reading or extending the code.

## Layout

```
LeakLab/
  demo.py                  one-click entry point (CPU/GPU prompt, runs the pipeline, writes the figure)
  pyproject.toml           packaging and config; puts src/ on the path for pytest (pythonpath)
  src/leaklab/
    cli.py                 console entry point (leaklab-demo), mirrors demo.py
    config.py              Settings dataclass, smoke/default profiles, device resolution, output_dir
    pipeline.py            orchestrates the four pillars, returns one results dict
    report.py              builds the figure and the text summary from results
    data/
      synthetic_images.py  the offline synthetic cohort generator
      medmnist_loader.py   loads PneumoniaMNIST, falls back to synthetic
      dataset.py           membership split (audit/helper/test) and tensor helpers
    models/
      classifier.py        small GroupNorm CNN (no BatchNorm)
      generator.py         conditional VAE + plain training + sampling
    privacy/
      accountant.py        RDP accountant for the subsampled Gaussian mechanism
      dp_sgd.py            DP-SGD from scratch (vmap fast path + per-sample loop)
    attacks/
      membership.py        LiRA shadow-model attack + threshold baseline
    eval/
      metrics.py           AUROC, ROC, TPR@FPR, logit confidence (NumPy)
      synthetic.py         TSTR, fidelity proxy, nearest-neighbour check
    train/
      train.py             plain trainer + prediction/evaluation helpers
  tutorial/                01 (NumPy) and 02 (torch) walkthroughs
  tests/                   pytest suite (runs offline on the smoke profile)
  examples/
    output/                generated run artifacts (results.json, screenshot.png); git-ignored
  docs/
    architecture.md        this file
    screenshot.png         the committed image shown in the README
```

## Data flow

1. **Load.** `data/medmnist_loader.load_images` returns images `(N, 1, 28, 28)` in `[0, 1]` and integer labels, either from PneumoniaMNIST or from `data/synthetic_images.generate_cohort`. The shapes are identical either way, so nothing downstream cares about the source.

2. **Split.** `data/dataset.make_membership_split` partitions example indices into three disjoint pools: `audit` (the points whose membership is attacked), `helper` (shared training data, never attacked), and `test` (held out, for utility only).

3. **Baseline + attack.** `pipeline` trains a careless classifier on `audit-members + helper`, measures utility on `test`, trains shadow models (`attacks/membership.train_shadow_models`), and runs LiRA (`attacks/membership.run_lira`). The membership ground truth is one shared mask, reused for the careless and every DP target so the comparison is apples to apples.

4. **DP sweep.** For each epsilon, `privacy/dp_sgd.train_dp` retrains the same model with DP-SGD; `privacy/accountant.compute_epsilon` reports the realised guarantee. The same shadows attack each DP target.

5. **Generator.** `models/generator` trains a non-private and a DP conditional VAE (the DP one via `privacy/dp_sgd.train_dp_loop`, the general per-sample-loop trainer that tolerates the VAE's stochastic forward pass). `eval/synthetic` scores TSTR, fidelity, and the naive nearest-neighbour check; the reconstruction-loss membership attack reuses `attacks/membership.evaluate_attack`.

6. **Report.** `report.make_figure` and `report.summarize` turn the results dict into the PNG and the printed summary; `report.save_results_json` writes the raw numbers. The demo writes both into `examples/output/` (git-ignored); the image shown in the README is a committed copy at `docs/screenshot.png`.

## Two DP-SGD paths, one mechanism

`privacy/dp_sgd.py` has two trainers that implement the same algorithm:

- `train_dp` uses `torch.func` (`vmap` over a per-sample gradient function) for the classifier. It is the fast path.
- `train_dp_loop` loops over each example with an ordinary backward pass, clipping and accumulating by hand. It is slower but general, and it is what trains the VAE, whose forward pass samples latent noise (which `vmap` does not handle cleanly).

Both clip each example's gradient to norm `C`, sum, add Gaussian noise with std `sigma * C`, divide by the batch size, and account for the run with the same accountant.

## Configuration and profiles

`config.Settings` holds every knob. `smoke_settings()` is a tiny configuration (small cohort, few epochs, few shadow models, generator off) so the pipeline and the tests run in about a minute on one CPU core. `default_settings()` is the configuration the documented results and the figure come from. `LEAKLAB_PROFILE` and `LEAKLAB_DEVICE` override the profile and device from the environment.

## Why these choices

- **GroupNorm, not BatchNorm:** BatchNorm mixes statistics across the batch, which breaks the per-example gradients DP needs.
- **DP-SGD from scratch, not a library:** for a privacy project the mechanism is the content, and writing it removes a fragile dependency.
- **TPR at low FPR, not accuracy:** a membership attack only matters where it is confident; average accuracy hides that.
- **Synthetic fallback data:** the project stays runnable and the tests stay fast and deterministic with no download.
