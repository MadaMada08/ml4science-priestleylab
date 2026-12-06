"""Run a named experiment: one comparison condition over the LOSO folds, keeping every result.

    run_experiment("augmented-v1", "augmented")

builds the condition's DLC project (`data.build_project`), creates one shuffle per held-out
session (`splits`), applies the condition's augmentations (`augmentation`), trains each fold,
and scores the held-out session at the snapshot chosen on validation, under every robustness
transform (`robustness`). The held-out session is never used to choose anything.

Results go to `results/<name>/`: `experiment.json` (the condition) and one
`<held_out>/metrics.json` per fold. Models stay in the DLC project under `dlc/`.
Differently named experiments coexist; an existing name is never overwritten.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import augmentation as aug
from . import data, metrics, robustness, splits

LABELED_DIR = Path("data") / "labeled-data"
WORK_DIR = Path("dlc")
RESULTS_DIR = Path("results")
EXPERIMENT_FILE = "experiment.json"
METRICS_FILE = "metrics.json"
EPOCHS = 100
# Snapshots kept per fold besides the best one; the final epoch is always saved.
MAX_SNAPSHOTS = 1


@dataclass(frozen=True)
class Condition:
    """How the project is built (canonical or not) and which augmentations train it."""

    canonical: bool
    augmentations: tuple[aug.Augmentation, ...] = ()

    def to_record(self) -> dict:
        return {
            "canonical": self.canonical,
            "augmentations": [a.to_record() for a in self.augmentations],
        }


AUGMENTED = (aug.hflip(), aug.hist_eq(), aug.brightness_contrast(), aug.gamma())

CONDITIONS = {
    "no-aug": Condition(canonical=False),
    "canonical": Condition(canonical=True),
    "augmented": Condition(canonical=False, augmentations=AUGMENTED),
    # Canonical frames all face one way, so no flip here: it would undo the canonicalization.
    "both": Condition(
        canonical=True,
        augmentations=tuple(a for a in AUGMENTED if a.name != "hflip"),
    ),
}


def run_experiment(
    name: str,
    condition: str,
    labeled_dir: str | Path = LABELED_DIR,
    work_dir: str | Path = WORK_DIR,
    results_dir: str | Path = RESULTS_DIR,
    held_out_sessions: Iterable[str] = splits.HELD_OUT_SESSIONS,
    epochs: int = EPOCHS,
    device: str | None = None,
    **train_kwargs,
) -> Path:
    """Run one condition over every held-out session and store the results.

    Args:
        name: experiment name; also the DLC project's name and the results folder.
        condition: a key of `CONDITIONS`.
        epochs: training epochs per fold.
        device: e.g. "cuda" or "cpu"; DLC picks one when None.
        train_kwargs: passed on to `augmentation.train_network` (e.g. batch_size).

    Returns:
        The experiment's results folder.
    """
    if condition not in CONDITIONS:
        raise ValueError(
            f"Unknown condition {condition!r}; choose from {list(CONDITIONS)}."
        )
    chosen = CONDITIONS[condition]
    out = Path(results_dir) / name
    if out.exists():
        raise FileExistsError(
            f"Results for experiment '{name}' already exist in {out}; pick another name."
        )

    config = data.build_project(
        str(labeled_dir), name, str(work_dir), canonical=chosen.canonical
    )
    folds = splits.loso(splits.merged_frames(config), held_out_sessions)
    out.mkdir(parents=True)
    record = {
        "name": name,
        "condition": condition,
        **chosen.to_record(),
        "config": str(Path(config).resolve()),
        "epochs": epochs,
        "held_out_sessions": list(folds),
    }
    (out / EXPERIMENT_FILE).write_text(json.dumps(record, indent=2), encoding="utf-8")

    for shuffle, (held_out, fold) in enumerate(folds.items(), start=1):
        index = splits.create_shuffle(config, shuffle, fold, held_out)
        aug.apply(config, shuffle, chosen.augmentations)
        aug.train_network(
            config,
            shuffle,
            index,
            epochs=epochs,
            save_epochs=epochs,
            max_snapshots_to_keep=MAX_SNAPSHOTS,
            device=device,
            **train_kwargs,
        )
        aug.check_training_log(config, shuffle)
        snapshot = robustness.selected_snapshot(config, shuffle)
        breakdown = robustness.evaluate_robustness(
            config, shuffle, index, device=device
        )
        fold_record = {
            "experiment": name,
            "condition": condition,
            "held_out": held_out,
            "shuffle": shuffle,
            "trainingsetindex": index,
            "snapshot": snapshot.name,
            "snapshot_path": str(snapshot.resolve()),
            "metrics": breakdown["original"],
            "robustness": breakdown,
        }
        (out / held_out).mkdir()
        metrics.save_metrics(fold_record, out / held_out / METRICS_FILE)
        print(f"{name} | held out {held_out} | done ({snapshot.name})")
    return out


def load_results(results_dir: str | Path = RESULTS_DIR) -> pd.DataFrame:
    """Read every stored fold back: one row per (experiment, held-out session, transform)."""
    rows = []
    for path in sorted(Path(results_dir).glob(f"*/*/{METRICS_FILE}")):
        fold = metrics.load_metrics(path)
        for transform, result in fold["robustness"].items():
            rows.append(
                {
                    "experiment": fold["experiment"],
                    "condition": fold["condition"],
                    "held_out": fold["held_out"],
                    "transform": transform,
                    "snapshot": fold["snapshot"],
                    **result["overall"],
                    "orientation_accuracy": result["orientation_accuracy"],
                }
            )
    if not rows:
        raise FileNotFoundError(f"No {METRICS_FILE} found under {results_dir}.")
    return pd.DataFrame(rows).set_index(["experiment", "held_out", "transform"])


def compare(
    results: pd.DataFrame, metric: str = "mean_error_px", transform: str = "original"
) -> pd.DataFrame:
    """One row per experiment, one column per held-out session (plus their mean)."""
    table = results.xs(transform, level="transform")[metric].unstack("held_out")
    table["mean"] = table.mean(axis=1)
    return table
