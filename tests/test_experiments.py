"""Adding a robustness transform to a stored fold, without its trained model."""

from __future__ import annotations

import json
from pathlib import Path

from src import experiments, metrics, robustness

NAME, HELD_OUT = "baseline-v1", "110535"


def scores(error: float) -> dict:
    return {"overall": {"mean_error_px": error}, "orientation_accuracy": 1.0}


def stored_fold(results_dir: Path) -> Path:
    out = results_dir / NAME
    (out / HELD_OUT).mkdir(parents=True)
    record = {"name": NAME, "config": "/trained/config.yaml"}
    (out / experiments.EXPERIMENT_FILE).write_text(json.dumps(record), encoding="utf-8")
    fold = {
        "experiment": NAME,
        "condition": "no-aug",
        "held_out": HELD_OUT,
        "shuffle": 3,
        "trainingsetindex": 1,
        "snapshot": "snapshot-best-040.pt",
        "robustness": {"original": scores(10.0)},
    }
    path = out / HELD_OUT / experiments.METRICS_FILE
    metrics.save_metrics(fold, path)
    return path


def test_add_transforms_keeps_the_fold_and_adds_the_new_scores(tmp_path, monkeypatch):
    path = stored_fold(tmp_path)
    calls = []

    def evaluate(config, shuffle, trainingsetindex, transforms, device):
        calls.append((config, shuffle, trainingsetindex, list(transforms), device))
        swap = scores(30.0)
        swap["overall"]["follows_eye_rate"] = 0.25
        return {"swap": swap}

    monkeypatch.setattr(robustness, "evaluate_robustness", evaluate)
    assert experiments.add_transforms(NAME, HELD_OUT, results_dir=tmp_path) == path
    assert calls == [("/trained/config.yaml", 3, 1, ["swap"], None)]

    fold = metrics.load_metrics(path)
    assert fold["snapshot"] == "snapshot-best-040.pt"
    assert set(fold["robustness"]) == {"original", "swap"}
    results = experiments.load_results(tmp_path)
    assert results.loc[(NAME, HELD_OUT, "swap"), "follows_eye_rate"] == 0.25
    assert results.loc[(NAME, HELD_OUT, "original"), "mean_error_px"] == 10.0


def test_add_transforms_takes_a_moved_project(tmp_path, monkeypatch):
    stored_fold(tmp_path)
    configs = []
    monkeypatch.setattr(
        robustness,
        "evaluate_robustness",
        lambda config, *args: configs.append(config) or {"swap": scores(1.0)},
    )
    experiments.add_transforms(
        NAME, HELD_OUT, config="/copied/config.yaml", results_dir=tmp_path
    )
    assert configs == ["/copied/config.yaml"]
