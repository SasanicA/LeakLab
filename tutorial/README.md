# LeakLab tutorials

Two small scripts that build up to the full project. Read them in order. They are
here so you can understand the *logic* of LeakLab before reading the package.

## `01_pipeline_rules_only.py`

The whole idea in plain NumPy, on a toy dataset of numbers. No images, no neural
network, no PyTorch. A logistic-regression model stands in for the classifier. It
walks through all five ideas the project is built on: make a cohort with a
memorizable quirk, train a careless model, attack it by thresholding confidence,
retrain with differential privacy done by hand (clip plus noise), and print the
formal privacy budget (epsilon) from the accountant.

Run it:

```bash
python tutorial/01_pipeline_rules_only.py
```

It only uses NumPy and the two pure-NumPy helpers from the package (the metrics and
the privacy accountant), so it runs instantly.

## `02_pipeline_with_models.py`

The same story, now with the real building blocks: the GroupNorm CNN, DP-SGD with
the RDP accountant, and the LiRA shadow-model attack, on the synthetic
chest-X-ray-like cohort. It is a small, hand-wired version of what `pipeline.py`
runs, so each step is visible. Needs PyTorch; stays tiny so it finishes in under a
minute on a CPU.

```bash
python tutorial/02_pipeline_with_models.py
```

## How the tutorials map to the full project

| Tutorial step | Full project module |
| --- | --- |
| toy cohort / synthetic images | `leaklab/data/synthetic_images.py`, `leaklab/data/medmnist_loader.py` |
| logistic regression / `SmallCNN` | `leaklab/models/classifier.py` |
| careless training | `leaklab/train/train.py` (`train_plain`) |
| clip + noise by hand / DP-SGD | `leaklab/privacy/dp_sgd.py` |
| `compute_epsilon` | `leaklab/privacy/accountant.py` |
| threshold attack / LiRA | `leaklab/attacks/membership.py` |
| confidence, AUROC, TPR@FPR | `leaklab/eval/metrics.py` |
| (not in tutorials) DP synthetic data | `leaklab/models/generator.py`, `leaklab/eval/synthetic.py` |
| running everything together | `leaklab/pipeline.py`, `demo.py` |

Once these two scripts make sense, the full pipeline is just the same steps at a
larger scale, with a sweep over several privacy budgets and the synthetic-data
pillar added on top.
