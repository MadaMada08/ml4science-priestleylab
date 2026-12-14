"""Run a named experiment: one comparison condition over the LOSO folds, keeping every result.

    run_experiment("augmented-v1", "augmented")

builds the condition's DLC project (`data.build_project`), creates one shuffle per held-out
session (`splits`), applies the condition's augmentations (`augmentation`), trains each fold,
and scores the held-out session at the snapshot chosen on validation, under every robustness
transform (`robustness`). The held-out session is never used to choose anything.

The backbone (`net_type`), learning rate, batch size and training seed can be set per run;
they are recorded with the results, so `load_results` / `compare` stay self-describing.

Results go to `results/<name>/`: `experiment.json` (the condition) and, per fold,
`<held_out>/metrics.json` (scores) and `<held_out>/predictions.h5` (the held-out predictions,
for `viz.py`). Models stay in the DLC project under `dlc/`.
`add_attention` later adds `<held_out>/attention.csv`: how much of the model's Grad-CAM
attention sits on the eye (`gradcam`).
Differently named experiments coexist; an existing name is never overwritten.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import augmentation as aug
from . import data, gradcam, metrics, robustness, splits

# Paths from the repository root, wherever the command is run from.
ROOT = Path(__file__).resolve().parents[1]
LABELED_DIR = ROOT / "data" / "labeled-data"
WORK_DIR = ROOT / "dlc"
RESULTS_DIR = ROOT / "results"
EXPERIMENT_FILE = "experiment.json"
METRICS_FILE = "metrics.json"
PREDICTIONS_FILE = "predictions.h5"
ATTENTION_FILE = "attention.csv"
FINAL_FILE = "final.json"
EPOCHS = 100
NET_TYPE = "resnet_50"
# Single-animal backbones DLC 3.0 trains without a separate detector.
NET_TYPES = (
    "resnet_50",
    "resnet_101",
    "hrnet_w18",
    "hrnet_w32",
    "hrnet_w48",
    "cspnext_s",
    "cspnext_m",
    "cspnext_x",
)
# DLC's default training seed (`train_settings.seed` in pytorch_config.yaml).
DLC_SEED = 42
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
    # Ablations of "augmented": orientation alone, lighting alone, milder lighting.
    "flip-only": Condition(canonical=False, augmentations=(aug.hflip(),)),
    "light-only": Condition(
        canonical=False,
        augmentations=tuple(a for a in AUGMENTED if a.name != "hflip"),
    ),
    "soft-light": Condition(
        canonical=False,
        augmentations=(
            aug.hflip(),
            aug.brightness_contrast(brightness=(0.8, 1.3), contrast=(0.85, 1.2)),
            aug.gamma(0.7, 1.4),
        ),
    ),
}


def configure_training(
    config_path: str | Path,
    shuffle: int,
    lr: float | None = None,
    batch_size: int | None = None,
    seed: int | None = None,
) -> dict:
    """Set a shuffle's learning rate, batch size and seed, and return what it will train with.

    DLC lowers the learning rate at fixed epochs; when `lr` is given, those later values are
    scaled by the same factor, so the whole schedule moves, not only its start.
    The seed fixes the weight init, the batch order and the random augmentations; it does
    not change which frames are validation (`splits.SEED`).
    """
    from deeplabcut.utils import auxiliaryfunctions

    path = robustness.train_folder(config_path, shuffle) / "pytorch_config.yaml"
    cfg = auxiliaryfunctions.read_plainconfig(str(path))
    optimizer = cfg["runner"]["optimizer"]["params"]
    if lr is not None:
        factor = lr / optimizer["lr"]
        optimizer["lr"] = lr
        schedule = (cfg["runner"].get("scheduler") or {}).get("params", {})
        if "lr_list" in schedule:
            schedule["lr_list"] = [
                [value * factor for value in step] for step in schedule["lr_list"]
            ]
    if batch_size is not None:
        cfg["train_settings"]["batch_size"] = batch_size
    if seed is not None:
        cfg["train_settings"]["seed"] = seed
    auxiliaryfunctions.write_plainconfig(str(path), cfg)
    return {
        "net_type": cfg["net_type"],
        "lr": optimizer["lr"],
        "batch_size": cfg["train_settings"]["batch_size"],
        "seed": cfg["train_settings"].get("seed", DLC_SEED),
    }


def save_predictions(
    config_path: str | Path,
    shuffle: int,
    trainingsetindex: int,
    held_out: str,
    dest: Path,
    device: str | None = None,
) -> Path:
    """Predict the held-out session with the selected snapshot and save it for `viz.py`.

    Saved as a DLC table with rows ("labeled-data", session, image), like the label files,
    so `viz.py` and `metrics.load_predictions` can both read it. Coordinates are in the
    project's frames: mirrored ones for canonical projects.
    """
    import deeplabcut
    from deeplabcut.utils import auxiliaryfunctions

    cfg = auxiliaryfunctions.read_config(str(config_path))
    session_dir = Path(cfg["project_path"]) / "labeled-data" / held_out
    images = [str(p) for p in sorted(session_dir.glob(robustness.FRAME_PATTERN))]
    with tempfile.TemporaryDirectory(prefix="predictions-") as tmp:
        deeplabcut.analyze_images(
            str(config_path),
            images,
            shuffle=shuffle,
            trainingsetindex=trainingsetindex,
            snapshot_index=-1,
            destfolder=tmp,
            device=device,
            progress_bar=False,
        )
        (raw_file,) = Path(tmp).glob("image_predictions_*.h5")
        raw = pd.read_hdf(raw_file)
    if not isinstance(raw, pd.DataFrame):
        raise TypeError(
            f"Expected a DataFrame in {raw_file}, got {type(raw).__name__}."
        )
    raw.index = pd.MultiIndex.from_tuples(
        [("labeled-data", held_out, Path(str(image)).name) for image in raw.index]
    )
    path = dest / PREDICTIONS_FILE
    raw.to_hdf(path, key="df_with_missing", mode="w")
    return path


def run_experiment(
    name: str,
    condition: str,
    labeled_dir: str | Path = LABELED_DIR,
    work_dir: str | Path = WORK_DIR,
    results_dir: str | Path = RESULTS_DIR,
    held_out_sessions: Iterable[str] = splits.HELD_OUT_SESSIONS,
    epochs: int = EPOCHS,
    net_type: str = NET_TYPE,
    lr: float | None = None,
    batch_size: int | None = None,
    seed: int | None = None,
    device: str | None = None,
    **train_kwargs,
) -> Path:
    """Run one condition over every held-out session and store the results.

    Args:
        name: experiment name; also the DLC project's name and the results folder.
        condition: a key of `CONDITIONS`.
        epochs: training epochs per fold.
        net_type: the backbone, one of `NET_TYPES`.
        lr: starting learning rate; DLC's default (and schedule) when None.
        batch_size: training batch size; DLC's default when None.
        seed: training seed; DLC's default (42) when None. Repeat a run with other seeds
            to see how much it varies.
        device: e.g. "cuda" or "cpu"; DLC picks one when None.
        train_kwargs: passed on to `augmentation.train_network` (e.g. batch_size).

    Returns:
        The experiment's results folder.
    """
    if condition not in CONDITIONS:
        raise ValueError(
            f"Unknown condition {condition!r}; choose from {list(CONDITIONS)}."
        )
    if net_type not in NET_TYPES:
        raise ValueError(f"Unknown net_type {net_type!r}; choose from {NET_TYPES}.")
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
    experiment_file = out / EXPERIMENT_FILE
    experiment_file.write_text(json.dumps(record, indent=2), encoding="utf-8")

    for shuffle, (held_out, fold) in enumerate(folds.items(), start=1):
        index = splits.create_shuffle(config, shuffle, fold, held_out, net_type)
        aug.apply(config, shuffle, chosen.augmentations)
        training = configure_training(config, shuffle, lr, batch_size, seed)
        if shuffle == 1:
            record["training"] = training
            experiment_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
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
        (out / held_out).mkdir()
        predictions = save_predictions(
            config, shuffle, index, held_out, out / held_out, device
        )
        fold_record = {
            "experiment": name,
            "condition": condition,
            "held_out": held_out,
            "shuffle": shuffle,
            "trainingsetindex": index,
            "training": training,
            "snapshot": snapshot.name,
            "snapshot_path": str(snapshot.resolve()),
            "predictions": str(predictions.resolve()),
            "metrics": breakdown["original"],
            "robustness": breakdown,
        }
        metrics.save_metrics(fold_record, out / held_out / METRICS_FILE)
        print(f"{name} | held out {held_out} | done ({snapshot.name})")
    return out


def train_final(
    name: str,
    condition: str = "augmented",
    net_type: str = "hrnet_w32",
    labeled_dir: str | Path = LABELED_DIR,
    work_dir: str | Path = WORK_DIR,
    results_dir: str | Path = RESULTS_DIR,
    epochs: int = EPOCHS,
    lr: float | None = None,
    batch_size: int | None = None,
    device: str | None = None,
    **train_kwargs,
) -> Path:
    """Train the final model on every labelled session and export it for the lab.

    Same build, augmentations and training settings as `run_experiment`, but no session is
    held out: validation (the usual 15 % of each session's frames) only picks the snapshot.
    Its expected error on new sessions is the one the LOSO folds measured for this setup.
    A canonical condition would need new videos mirrored the same way before inference.

    The exported model goes to the DLC project's `exported-models-pytorch/`, and what it
    was trained with to `results/<name>/final.json`.

    Returns:
        The final.json path.
    """
    import deeplabcut

    if condition not in CONDITIONS:
        raise ValueError(
            f"Unknown condition {condition!r}; choose from {list(CONDITIONS)}."
        )
    if net_type not in NET_TYPES:
        raise ValueError(f"Unknown net_type {net_type!r}; choose from {NET_TYPES}.")
    chosen = CONDITIONS[condition]
    out = Path(results_dir) / name
    if out.exists():
        raise FileExistsError(
            f"Results for '{name}' already exist in {out}; pick another name."
        )

    config = data.build_project(
        str(labeled_dir), name, str(work_dir), canonical=chosen.canonical
    )
    frames = splits.merged_frames(config)
    fold = splits.all_sessions_fold(frames)
    shuffle = 1
    index = splits.create_shuffle(config, shuffle, fold, None, net_type)
    aug.apply(config, shuffle, chosen.augmentations)
    training = configure_training(config, shuffle, lr, batch_size)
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
    # snapshotindex=-1 is the snapshot above: DLC lists the best one last.
    deeplabcut.export_model(
        str(config),
        shuffle=shuffle,
        trainingsetindex=index,
        snapshotindex=-1,
        overwrite=True,
        wipepaths=True,
    )
    project = Path(config).parent
    (exported,) = sorted((project / "exported-models-pytorch").glob("*/*.pt"))

    out.mkdir(parents=True)
    record = {
        "name": name,
        "condition": condition,
        **chosen.to_record(),
        "config": str(Path(config).resolve()),
        "epochs": epochs,
        "training": training,
        "sessions": sorted(set(splits.frame_sessions(frames))),
        "train_frames": len(fold.train),
        "val_frames": len(fold.val),
        "snapshot": snapshot.name,
        "snapshot_path": str(snapshot.resolve()),
        "exported_model": str(exported.resolve()),
    }
    path = out / FINAL_FILE
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"{name} | final model exported to {exported}")
    return path


def load_results(results_dir: str | Path = RESULTS_DIR) -> pd.DataFrame:
    """Read every stored fold back: one row per (experiment, held-out session, transform)."""
    rows = []
    for path in sorted(Path(results_dir).glob(f"*/*/{METRICS_FILE}")):
        fold = metrics.load_metrics(path)
        # Runs from before backbones could be chosen all trained resnet_50.
        training = fold.get("training", {"net_type": NET_TYPE})
        for transform, result in fold["robustness"].items():
            rows.append(
                {
                    "experiment": fold["experiment"],
                    "condition": fold["condition"],
                    "held_out": fold["held_out"],
                    "transform": transform,
                    "net_type": training.get("net_type"),
                    "lr": training.get("lr"),
                    "batch_size": training.get("batch_size"),
                    # Runs from before --seed all trained with DLC's default.
                    "seed": training.get("seed", DLC_SEED),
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


def _stored_fold(
    name: str, held_out: str, config: str | Path | None, results_dir: str | Path
) -> tuple[str | Path, dict]:
    """A stored fold's DLC config (from `experiment.json` unless given) and its record."""
    out = Path(results_dir) / name
    if config is None:
        record = json.loads((out / EXPERIMENT_FILE).read_text(encoding="utf-8"))
        config = record["config"]
    return config, metrics.load_metrics(out / held_out / METRICS_FILE)


def add_transforms(
    name: str,
    held_out: str,
    transforms: Iterable[str] = ("swap",),
    config: str | Path | None = None,
    results_dir: str | Path = RESULTS_DIR,
    device: str | None = None,
) -> Path:
    """Score a stored fold under more robustness transforms, without retraining it.

    For folds that predate a transform, e.g. "swap". The fold's trained model must be on
    disk: by default where `experiment.json` says its DLC project is; pass `config` (the
    project's config.yaml) if the project was moved or copied from another machine.

    Returns:
        The updated metrics.json.
    """
    config, fold = _stored_fold(name, held_out, config, results_dir)
    path = Path(results_dir) / name / held_out / METRICS_FILE
    fold["robustness"].update(
        robustness.evaluate_robustness(
            config, fold["shuffle"], fold["trainingsetindex"], transforms, device
        )
    )
    metrics.save_metrics(fold, path)
    return path


def load_fold_model(
    name: str,
    held_out: str,
    config: str | Path | None = None,
    results_dir: str | Path = RESULTS_DIR,
    device: str | None = None,
) -> gradcam.Model:
    """Load a stored fold's trained model, at the snapshot it was scored with, for Grad-CAM.

    As for `add_transforms`, pass `config` if the DLC project was moved or copied.
    """
    config, fold = _stored_fold(name, held_out, config, results_dir)
    snapshot = robustness.train_folder(config, fold["shuffle"]) / fold["snapshot"]
    return gradcam.load_model(config, fold["shuffle"], snapshot, device)


def add_attention(
    name: str,
    held_out: str,
    config: str | Path | None = None,
    results_dir: str | Path = RESULTS_DIR,
    max_frames: int | None = None,
    device: str | None = None,
) -> Path:
    """Store how much of a fold's Grad-CAM attention sits on the eye, without retraining.

    Runs `gradcam.attention_on_eye` on the held-out frames and writes it to the fold's
    `attention.csv`, which `load_attention` reads back.

    Returns:
        The attention.csv path.
    """
    model = load_fold_model(name, held_out, config, results_dir, device)
    path = Path(results_dir) / name / held_out / ATTENTION_FILE
    gradcam.attention_on_eye(model, max_frames).to_csv(path, index=False)
    return path


def load_attention(results_dir: str | Path = RESULTS_DIR) -> pd.DataFrame:
    """Read every stored attention.csv: one row per (experiment, held-out, image, bodypart)."""
    tables = []
    for path in sorted(Path(results_dir).glob(f"*/*/{ATTENTION_FILE}")):
        table = pd.read_csv(path, dtype={"session": str, "image": str})
        table.insert(0, "experiment", path.parent.parent.name)
        table.insert(1, "held_out", path.parent.name)
        tables.append(table.drop(columns="session"))
    if not tables:
        raise FileNotFoundError(f"No {ATTENTION_FILE} found under {results_dir}.")
    return pd.concat(tables).set_index(["experiment", "held_out", "image", "bodypart"])


def compare_attention(
    attention: pd.DataFrame, metric: str = "eye_share", bodypart: str = gradcam.ALL
) -> pd.DataFrame:
    """Mean `metric` over frames: one row per experiment, one column per held-out session.

    Read `eye_share` against `chance`, the share attention spread evenly would get.
    """
    frames = attention.xs(bodypart, level="bodypart")[metric]
    table = frames.groupby(level=["experiment", "held_out"]).mean().unstack("held_out")
    table["mean"] = table.mean(axis=1)
    return table
