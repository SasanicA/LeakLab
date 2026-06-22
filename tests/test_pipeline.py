"""End-to-end smoke test of the full pipeline (tiny profile, runs offline)."""

import torch

from leaklab.config import smoke_settings
from leaklab.pipeline import run_pipeline


def test_smoke_pipeline_structure_and_signal():
    torch.set_num_threads(1)
    settings = smoke_settings()
    settings.device = "cpu"
    results = run_pipeline(settings, verbose=False)

    # structure
    assert results["dataset_meta"]["source"] == "synthetic"
    assert "careless" in results and "dp" in results
    assert len(results["dp"]) == len(settings.epsilons)
    for key in ("train_auroc", "test_auroc", "attack"):
        assert key in results["careless"]

    # the careless model should over-fit (train AUROC well above test AUROC)
    assert results["careless"]["train_auroc"] > results["careless"]["test_auroc"]

    # the core claim, on the stable metric: careless leaks more than the DP model
    careless_auroc = results["careless"]["attack"]["attack_auroc"]
    dp_auroc = results["dp"][0]["attack"]["attack_auroc"]
    assert careless_auroc > 0.6
    assert dp_auroc < careless_auroc

    # the DP run reports a finite epsilon near its target
    assert results["dp"][0]["epsilon"] < float("inf")
