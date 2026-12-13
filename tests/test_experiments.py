"""Adding to a stored fold without retraining it: robustness transforms and attention."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import experiments, gradcam, metrics, robustness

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


def test_load_fold_model_uses_the_snapshot_the_fold_was_scored_with(
    tmp_path, monkeypatch
):
    stored_fold(tmp_path)
    calls = []
    monkeypatch.setattr(
        robustness, "train_folder", lambda config, shuffle: Path(f"/models/{shuffle}")
    )
    monkeypatch.setattr(
        gradcam, "load_model", lambda *args: calls.append(args) or "model"
    )
    assert experiments.load_fold_model(NAME, HELD_OUT, results_dir=tmp_path) == "model"
    snapshot = Path("/models/3/snapshot-best-040.pt")
    assert calls == [("/trained/config.yaml", 3, snapshot, None)]


def test_add_attention_stores_shares_that_compare_per_experiment(tmp_path, monkeypatch):
    stored_fold(tmp_path)
    table = pd.DataFrame(
        {
            "session": [HELD_OUT] * 4,
            "image": ["img1.png", "img1.png", "img2.png", "img2.png"],
            "bodypart": ["eye-anterior", gradcam.ALL] * 2,
            "eye_share": [0.9, 0.8, 0.5, 0.4],
            "chance": [0.1] * 4,
            "likelihood": [0.9, np.nan, 0.8, np.nan],
        }
    )
    models = []
    monkeypatch.setattr(
        experiments, "load_fold_model", lambda *args: models.append(args) or "model"
    )
    monkeypatch.setattr(gradcam, "attention_on_eye", lambda model, max_frames: table)

    path = experiments.add_attention(NAME, HELD_OUT, results_dir=tmp_path)
    assert path == tmp_path / NAME / HELD_OUT / experiments.ATTENTION_FILE
    assert models == [(NAME, HELD_OUT, None, tmp_path, None)]

    attention = experiments.load_attention(tmp_path)
    assert attention.loc[(NAME, HELD_OUT, "img1.png", gradcam.ALL), "eye_share"] == 0.8
    compared = experiments.compare_attention(attention)
    assert compared.loc[NAME, HELD_OUT] == pytest.approx(0.6)
    assert compared.loc[NAME, "mean"] == pytest.approx(0.6)
    one = experiments.compare_attention(attention, bodypart="eye-anterior")
    assert one.loc[NAME, HELD_OUT] == pytest.approx(0.7)
    assert experiments.compare_attention(attention, "chance").loc[NAME, "mean"] == 0.1


def test_load_attention_needs_a_stored_table(tmp_path):
    with pytest.raises(FileNotFoundError, match="attention.csv"):
        experiments.load_attention(tmp_path)


def test_configure_training_sets_the_seed_and_records_it(tmp_path, monkeypatch):
    from deeplabcut.utils import auxiliaryfunctions

    path = tmp_path / "pytorch_config.yaml"
    cfg = {
        "net_type": "hrnet_w32",
        "runner": {"optimizer": {"params": {"lr": 1e-4}}},
        "train_settings": {"batch_size": 8, "seed": 42},
    }
    auxiliaryfunctions.write_plainconfig(str(path), cfg)
    monkeypatch.setattr(robustness, "train_folder", lambda config, shuffle: tmp_path)

    assert experiments.configure_training("config.yaml", 1)["seed"] == 42
    training = experiments.configure_training("config.yaml", 1, seed=1)
    assert training == {"net_type": "hrnet_w32", "lr": 1e-4, "batch_size": 8, "seed": 1}
    assert auxiliaryfunctions.read_plainconfig(str(path))["train_settings"]["seed"] == 1
