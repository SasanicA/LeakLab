# LeakLab

**Privacy-preserving medical imaging, audited with real attacks.** LeakLab trains a chest-X-ray classifier, measures how much it leaks about its training patients with a membership inference attack, retrains it under differential privacy across a budget sweep, and extends the same audit to synthetic data. The thread running through all of it is one question: how big is the gap between the formal privacy guarantee (epsilon) and what an attacker actually gets?

> [!WARNING]
>
> ## NOT FOR CLINICAL USE
>
> **This is a research and educational project. I built it to learn, end to end, the methods involved in auditing the privacy of a medical-imaging model.**
>
> **Nothing here is a medical device. It runs on a synthetic cohort by default and on the public PneumoniaMNIST dataset when asked. None of the numbers should be used to make decisions about real patients or about real privacy guarantees.**

---

## What it does

A privacy claim like "we trained with differential privacy at epsilon = 8" is only meaningful if you also know what it buys you against a real attacker. LeakLab puts both halves on the same screen. It runs four pillars end to end:

1. **A careless baseline.** Train a small CNN normally, with no privacy. On a small training set it overfits and quietly memorises individual patients.
2. **A real attack.** Run a likelihood-ratio membership inference attack (LiRA) with shadow models, and report it the way the literature insists on: the attacker's true-positive rate at a low false-positive rate, not average accuracy. This is the measured leakage.
3. **Differential privacy.** Retrain the same model with DP-SGD (written from scratch: per-sample gradient clipping plus Gaussian noise, with a Renyi-DP accountant) across a sweep of privacy budgets, and re-run the attack at each one. This is the formal guarantee next to the real number.
4. **DP synthetic data.** Train a generator (non-private and DP), then check its output on utility (train-on-synthetic, test-on-real), fidelity, and a generator membership attack, plus a naive "are these just copies?" duplicate check, because a single naive check turns out not to be a reliable privacy signal.

Here is the result on real PneumoniaMNIST chest X-rays:

![LeakLab results](docs/screenshot.png)

The careless model is an excellent classifier (test AUROC 0.976) and it overfits hard (train AUROC 1.000), which is exactly what the attack feeds on. Under differential privacy at epsilon = 8 the model keeps almost all of its utility (0.948) while the attack falls to chance (AUROC 0.49, and the true-positive rate at 10 percent false-positive rate drops from 0.27 to 0.07). Tightening to epsilon = 3 still holds 0.924 AUROC; only at epsilon = 1 does the noise bite and utility fall to 0.590. That is the point of the project: a model can be both useful and private, and the only way to know is to run the attack.

The classifier numbers:

| privacy budget | utility (test AUROC) | attack AUROC | attacker TPR @ 10% FPR |
| --- | --- | --- | --- |
| no DP (careless) | 0.976 | 0.693 | 0.268 |
| epsilon = 8 | 0.948 | 0.494 | 0.065 |
| epsilon = 3 | 0.924 | 0.472 | 0.039 |
| epsilon = 1 | 0.590 | 0.436 | 0.033 |

And the synthetic-data pillar:

| generator | utility (TSTR AUROC) | duplicate fraction (naive check) | generator-MIA AUROC |
| --- | --- | --- | --- |
| non-private | 0.955 | 0.56 | 0.489 |
| DP (epsilon = 8) | 0.771 | n/a | 0.527 |

Two things to read in that table. First, the synthetic data is useful: a classifier trained only on the generator's output reaches 0.955 AUROC on real held-out patients. Second, the privacy picture is more subtle than any single number. The membership attack finds no per-patient leakage in this small generator (AUROC 0.49, at chance), yet the naive duplicate check flags more than half the samples as near a training image. On a dataset as visually uniform as downsized chest X-rays, that high duplicate count mostly reflects how tightly the real images cluster (a generated image lands near some real image whether or not it was a training member), so it is a false alarm rather than evidence of memorising individuals. The lesson is the one the whole project makes: a naive check is not a privacy guarantee, in either direction. On the built-in synthetic cohort the same pipeline shows the opposite failure, zero duplicates but a membership attack at AUROC 0.83, which is exactly why the audit, not the eyeball, is what settles it. DP removes any residual signal and costs synthetic-data utility here (TSTR 0.96 to 0.77).

A note on reproducibility: exact values shift by a few points across hardware, because neural-network training is not bit-identical across CPUs. The AUROC numbers are stable; the low-FPR TPR and the TSTR are the noisier ones.

## How to run it

You need Python 3.10 or newer. The default run uses a built-in synthetic cohort, so it works on a CPU with no download. There are two setups below. **Pick one and use only that setup's commands.** Do not mix uv and pip in the same environment, or packages can end up in the wrong Python.

### Setup A: uv (recommended)

[uv](https://github.com/astral-sh/uv) is a fast Python package manager. Inside a uv environment, use `uv pip` to install and `uv run` to run.

```
uv venv
# activate it (optional with uv, since "uv run" already uses .venv):
#   Windows:         .venv\Scripts\activate
#   macOS / Linux:   source .venv/bin/activate
uv pip install -e .
uv run python demo.py            # full run (a few minutes on CPU); writes the figure
uv run python demo.py --smoke    # quick run (about a minute on CPU)
```

Optional tests:

```
uv pip install -e ".[dev]"
uv run pytest
```

### Setup B: pip and venv

Use `python -m pip` (not a bare `pip`) so packages always go into the active virtual environment.

```
python -m venv .venv
# activate it:
#   Windows:         .venv\Scripts\activate
#   macOS / Linux:   source .venv/bin/activate
python -m pip install -e .
python demo.py
```

### Run on the real dataset (this is what the results and the figure above come from)

```
uv pip install medmnist          # or: python -m pip install medmnist
python demo.py --dataset pneumoniamnist
```

The first time it downloads PneumoniaMNIST (a few MB) from MedMNIST. If the download or the package is unavailable, LeakLab prints a notice and falls back to the synthetic cohort, so a run never fails for lack of data. A bare `python demo.py` uses the synthetic cohort and gives a similar picture (with a stronger membership attack, since the synthetic task overfits more).

### What the run does

`demo.py` resolves the device (it asks CPU or GPU), runs all four pillars, prints the headline numbers, and writes `results.json` and `screenshot.png` into `examples/output/`. That folder is git-ignored. The image shown above is a committed copy at `docs/screenshot.png`; to refresh it, copy `examples/output/screenshot.png` over it.

---

## How the pipeline works

```mermaid
flowchart TD
    A[Load data: PneumoniaMNIST<br/>or synthetic fallback] --> B[Membership split:<br/>audit / helper / test]
    B --> C[Train careless baseline CNN]
    B --> D[Train shadow models]
    C --> E[Utility: test AUROC]
    C --> F[LiRA membership attack<br/>TPR @ low FPR]
    D --> F
    C --> G[DP-SGD sweep<br/>epsilon = 8, 3, 1]
    G --> H[Utility + attack<br/>at each epsilon]
    D --> H
    B --> I[Train generator:<br/>non-private and DP VAE]
    I --> J[Synthetic data audit:<br/>TSTR, fidelity,<br/>generator-MIA, duplicate check]
    E --> K[Report: figure + results.json]
    F --> K
    H --> K
    J --> K
```

Everything is driven by one `Settings` object, so the tiny smoke profile (for tests and a quick look) and the full default profile differ only in data sizes, not in code. Design notes for each stage are in [`docs/architecture.md`](docs/architecture.md).

---

## Methods and tools used

- **Differential privacy from scratch.** DP-SGD implemented directly (per-sample gradient clipping with `torch.func`, Gaussian noise, no Opacus dependency), plus a Renyi-DP accountant for the subsampled Gaussian mechanism that turns (noise multiplier, sampling rate, steps) into a formal (epsilon, delta).
- **Membership inference.** A LiRA-style likelihood-ratio attack with shadow models (per-point IN/OUT confidence distributions, logit-scaled), evaluated as TPR at low FPR, plus a simple threshold attack as a baseline.
- **DP-friendly model.** A small CNN with GroupNorm (not BatchNorm, which DP per-sample gradients break).
- **Generative modelling.** A conditional VAE, trained non-privately and with the same DP-SGD mechanism, evaluated with train-on-synthetic-test-on-real, a feature-distance fidelity proxy, and a reconstruction-loss membership attack.
- **Stack.** Python 3.10+, PyTorch (CPU is fine), NumPy, matplotlib. Data: PneumoniaMNIST from MedMNIST, with a synthetic offline cohort as the always-available fallback. uv (environment), pytest (tests).

---

## Want to understand the logic first?

The `tutorial/` folder has two single-file scripts that walk through the same idea with the simplest possible code. They are for learning only.

- `tutorial/01_pipeline_rules_only.py`: the whole idea (memorisation, the attack, DP, and the privacy budget) in plain NumPy on a toy dataset, no PyTorch.
- `tutorial/02_pipeline_with_models.py`: the same idea with the real CNN, DP-SGD, and the LiRA attack on the synthetic images.

See `tutorial/README.md` for the suggested reading order and a table that maps each step to the module that implements it.

---

## Honest limitations (and what a real version would change)

I would rather state these plainly than have them found.

- **One small dataset, downsized.** The headline numbers are from PneumoniaMNIST (real chest X-rays at 28x28 from MedMNIST), and the built-in synthetic cohort is the zero-setup fallback. A stronger study would use several datasets at full resolution.
- **The accountant is conservative.** It uses integer Renyi orders and a known upper bound for the subsampled Gaussian mechanism, so the reported epsilon errs on the strict side. A production accountant (Opacus) uses fractional orders for a tighter bound. The training loop also uses shuffled minibatches with sampling rate batch/N, while the bound assumes Poisson sampling, so epsilon should be read as the standard DP-SGD estimate, not a sampler-exact value.
- **Fidelity is a proxy, not FID.** True FID needs a pretrained InceptionV3 (an external download). I compare real and generated feature statistics in the trained classifier's feature space and label it as a proxy.
- **The duplicate check is a blunt instrument.** It uses one fixed pixel-space distance threshold, which is not calibrated per dataset; on a low-diversity dataset like PneumoniaMNIST it over-flags near-duplicates. It is there to be contrasted with the membership attack, not trusted on its own.
- **The attack reuses careless shadows.** The shadow models are trained non-privately and reused to attack both the careless and the DP targets. A fully matched attack would also train DP shadows; the simplification does not flatter the defender, since a less confident model is harder to attack regardless.
- **No reconstruction attack yet.** LeakLab focuses on membership inference, which is the cleaner, more defensible audit. Reconstruction and gradient-inversion attacks are a natural next pillar.
- **Small and CPU-scale.** The CNN and the generator are deliberately tiny so the whole thing runs on a laptop; nothing here is tuned for state-of-the-art accuracy.

A larger version would swap in several real datasets at higher resolution, a tighter accountant (or Opacus) with Poisson sampling, a stronger generator (diffusion), matched DP shadow models, and a reconstruction attack, on a GPU.

---

## Sample data and disclaimer (again)

By default the cohort is fully synthetic and generated on the fly; it contains no real patient data. With `--dataset pneumoniamnist` it uses the public MedMNIST PneumoniaMNIST dataset. Either way, this project is a research demonstration of privacy auditing, not a clinical tool and not a source of real privacy guarantees. **NOT FOR CLINICAL USE.**

## Author

Sasan Ardaneh

Portfolio (other projects): [sasanica.com](https://sasanica.com)

## License

MIT. See [LICENSE](LICENSE). The software is provided as is, without warranty of any kind, and the author is not liable for any use of it.
