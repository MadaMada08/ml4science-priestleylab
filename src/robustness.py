"""Robustness test: score a trained fold on transformed copies of its held-out session.

Each transform is applied to the held-out frames (and to their labels when it moves pixels),
the fold's model predicts them, and `metrics.evaluate_run` scores the predictions. Comparing
each transform's scores with the original's shows how invariant the model is. Mirroring
keeps pixel distances, so errors under every transform are directly comparable.

DLC's image inference reads files, so each transformed copy is written to a temporary folder
that is deleted as soon as its predictions are read: at most one copy of one session exists
at a time, and nothing is left on disk.
"""

from __future__ import annotations

import math
import shutil
import tempfile
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import metrics, splits
from .data import mirror_session

TRANSFORMS = ("original", "mirror", "bright", "dark", "noise")
BRIGHT_FACTOR = 1.5
DARK_FACTOR = 0.5
NOISE_STD = 10.0  # 0-255 pixel units
NOISE_SEED = 0
FRAME_PATTERN = "img*.png"  # the frames `data.py` copies and mirrors


def scale_brightness(image: np.ndarray, factor: float) -> np.ndarray:
    """Multiply every pixel by `factor`, clipped to 0-255."""
    return cv2.convertScaleAbs(image, alpha=factor, beta=0)


def add_noise(image: np.ndarray, std: float, seed: int) -> np.ndarray:
    """Add Gaussian noise with standard deviation `std`, clipped to 0-255."""
    noise = np.random.default_rng(seed).normal(0.0, std, image.shape)
    return np.clip(image.astype(np.float64) + noise, 0, 255).astype(np.uint8)


def transform_image(
    image: np.ndarray, transform: str, seed: int = NOISE_SEED
) -> np.ndarray:
    """Apply one intensity transform; the labels are unchanged by these."""
    if transform == "bright":
        return scale_brightness(image, BRIGHT_FACTOR)
    if transform == "dark":
        return scale_brightness(image, DARK_FACTOR)
    if transform == "noise":
        return add_noise(image, NOISE_STD, seed)
    raise ValueError(f"{transform!r} is not an intensity transform.")


def _read_frame(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(f"Could not read the image {path}.")
    return np.asarray(image)


def write_transformed_session(src: Path, dst: Path, transform: str) -> None:
    """Write a transformed copy of a session folder: frames and `CollectedData_dani.h5`.

    "mirror" uses `data.mirror_session` (frames and x-coordinates mirrored, names kept), with
    the width read from the frames. The intensity transforms keep the labels as they are.
    """
    frames = sorted(src.glob(FRAME_PATTERN))
    if not frames:
        raise FileNotFoundError(f"No {FRAME_PATTERN} frames in {src}.")
    if transform == "mirror":
        width = _read_frame(frames[0]).shape[1]
        mirror_session(src, dst, width)
        return
    dst.mkdir(parents=True)
    for i, frame in enumerate(frames):
        image = _read_frame(frame)
        cv2.imwrite(
            str(dst / frame.name), transform_image(image, transform, NOISE_SEED + i)
        )
    shutil.copy2(src / metrics.LABEL_FILE, dst / metrics.LABEL_FILE)


def train_folder(config_path: str | Path, shuffle: int) -> Path:
    """The `train` folder of a shuffle's model, where its snapshots are."""
    from deeplabcut.utils import auxiliaryfunctions

    cfg = auxiliaryfunctions.read_config(str(config_path))
    models = (
        Path(cfg["project_path"])
        / "dlc-models-pytorch"
        / f"iteration-{cfg['iteration']}"
    )
    folders = sorted(models.glob(f"*shuffle{shuffle}"))
    if len(folders) != 1:
        raise FileNotFoundError(
            f"Expected one model folder for shuffle {shuffle} in {models}, found {len(folders)}."
        )
    return folders[0] / "train"


def selected_snapshot(config_path: str | Path, shuffle: int) -> Path:
    """The snapshot inference uses: the best one on validation, else the last one.

    This is DLC's own default (`snapshotindex: -1`, with the best snapshot listed last).
    """
    folder = train_folder(config_path, shuffle)
    best = sorted(folder.glob("snapshot-best-*.pt"))
    if best:
        return best[-1]
    snapshots = sorted(
        folder.glob("snapshot-*.pt"), key=lambda p: int(p.stem.rsplit("-", 1)[-1])
    )
    if not snapshots:
        raise FileNotFoundError(
            f"No snapshot in {folder}: train shuffle {shuffle} first."
        )
    return snapshots[-1]


def _predict(
    config_path: str | Path,
    shuffle: int,
    trainingsetindex: int,
    session_dir: Path,
    output_dir: Path,
    device: str | None,
) -> pd.DataFrame:
    """Run the shuffle's selected snapshot on a session's frames and read the predictions."""
    import deeplabcut

    images = [str(p) for p in sorted(session_dir.glob(FRAME_PATTERN))]
    deeplabcut.analyze_images(
        str(config_path),
        images,
        shuffle=shuffle,
        trainingsetindex=trainingsetindex,
        snapshot_index=-1,
        destfolder=str(output_dir),
        device=device,
        progress_bar=False,
    )
    (predictions_file,) = output_dir.glob("image_predictions_*.h5")
    return metrics.load_predictions(predictions_file)


def evaluate_robustness(
    config_path: str | Path,
    shuffle: int,
    trainingsetindex: int,
    transforms: Iterable[str] = TRANSFORMS,
    device: str | None = None,
) -> dict[str, dict]:
    """Score a fold's model on its held-out session under each transform.

    The held-out session is read from the shuffle's `fold.json` (`splits.create_shuffle`) and
    its frames from the project, so canonical projects are tested on their canonical frames.

    Returns:
        {transform: `metrics.evaluate_run` result}; "original" is the held-out score itself.
    """
    from deeplabcut.utils import auxiliaryfunctions

    cfg = auxiliaryfunctions.read_config(str(config_path))
    labeled_dir = Path(cfg["project_path"]) / "labeled-data"
    held_out = splits.read_fold(config_path, shuffle)["held_out"]
    results = {}
    for transform in transforms:
        if transform not in TRANSFORMS:
            raise ValueError(
                f"Unknown transform {transform!r}; choose from {TRANSFORMS}."
            )
        with tempfile.TemporaryDirectory(prefix=f"robustness-{transform}-") as tmp:
            tmp_dir = Path(tmp)
            if transform == "original":
                session_labeled_dir = labeled_dir
            else:
                session_labeled_dir = tmp_dir / "labeled-data"
                write_transformed_session(
                    labeled_dir / held_out, session_labeled_dir / held_out, transform
                )
            predictions = _predict(
                config_path,
                shuffle,
                trainingsetindex,
                session_labeled_dir / held_out,
                tmp_dir,
                device,
            )
            labels = metrics.load_labels(session_labeled_dir)
            results[transform] = metrics.evaluate_run(predictions, labels)
    return results


def robustness_table(results: dict[str, dict]) -> pd.DataFrame:
    """One row per transform, with the change in error relative to the original."""
    rows = {
        transform: {
            **result["overall"],
            "orientation_accuracy": result["orientation_accuracy"],
        }
        for transform, result in results.items()
    }
    if "original" in rows:
        base = rows["original"]["mean_error_px"]
        for row in rows.values():
            error = row["mean_error_px"]
            row["error_change_px"] = (
                math.nan if error is None or base is None else error - base
            )
    return pd.DataFrame.from_dict(rows, orient="index")
