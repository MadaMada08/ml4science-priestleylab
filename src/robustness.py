"""Robustness test: score a trained fold on transformed copies of its held-out session.

Each transform is applied to the held-out frames (and to their labels when it moves pixels),
the fold's model predicts them, and `metrics.evaluate_run` scores the predictions. Comparing
each transform's scores with the original's shows how invariant the model is. Mirroring
keeps pixel distances, so errors under every transform are directly comparable.

DLC's image inference reads files, so each transformed copy is written to a temporary folder
that is deleted as soon as its predictions are read: at most one copy of one session exists
at a time, and nothing is left on disk.

"swap" tests whether the model uses the eye or its surroundings: the box around the eye's
keypoints is swapped with a random same-size patch elsewhere in the frame, and the labels
move with the eye. A model that uses the eye follows it (low error, high
`follows_eye_rate`); one that uses the context keeps predicting where the eye was (low
`context_error_px`); one that is lost without either loses confidence (`detection_rate`).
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
from .data import BODYPARTS, mirror_session

TRANSFORMS = ("original", "mirror", "bright", "dark", "noise", "swap")
BRIGHT_FACTOR = 1.5
DARK_FACTOR = 0.5
NOISE_STD = 10.0  # 0-255 pixel units
NOISE_SEED = 0
SWAP_MARGIN = 0.25  # of the eye box's longer side, added on every side
SWAP_SEED = 0
SWAP_TRIES = 10_000
FRAME_PATTERN = "img*.png"  # the frames `data.py` copies and mirrors

Box = tuple[int, int, int, int]  # x0, y0, x1, y1 in pixels, x1 and y1 excluded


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


def eye_box(
    points: np.ndarray, shape: tuple[int, ...], margin: float = SWAP_MARGIN
) -> Box | None:
    """Box around the labeled keypoints, grown by `margin` of its longer side, in the frame.

    `points` is (keypoints, 2) with NaN for unlabeled keypoints; None when none is labeled.
    """
    labeled = points[~np.isnan(points).any(axis=1)]
    if not len(labeled):
        return None
    height, width = shape[:2]
    (x0, y0), (x1, y1) = labeled.min(axis=0), labeled.max(axis=0)
    pad = margin * max(x1 - x0, y1 - y0)
    return (
        max(0, math.floor(x0 - pad)),
        max(0, math.floor(y0 - pad)),
        min(width, math.floor(x1 + pad) + 1),
        min(height, math.floor(y1 + pad) + 1),
    )


def _overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def swap_eye(image: np.ndarray, box: Box, seed: int) -> tuple[np.ndarray, Box]:
    """Swap `box` with a random same-size patch inside the frame that does not overlap it.

    Returns the new image and the patch box, which is where the eye now is.
    """
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    height, width = image.shape[:2]
    rng = np.random.default_rng(seed)
    for _ in range(SWAP_TRIES):
        px = int(rng.integers(0, width - w + 1))
        py = int(rng.integers(0, height - h + 1))
        patch = (px, py, px + w, py + h)
        if not _overlap(box, patch):
            break
    else:
        raise ValueError(
            f"No room for a {w}x{h} patch outside the eye box in a {width}x{height} frame."
        )
    swapped = image.copy()
    swapped[py : py + h, px : px + w] = image[y0:y1, x0:x1]
    swapped[y0:y1, x0:x1] = image[py : py + h, px : px + w]
    return swapped, patch


def swap_frame(
    image: np.ndarray, points: np.ndarray, seed: int
) -> tuple[np.ndarray, Box | None, Box | None]:
    """Swap the eye around `points` with a random patch: (image, eye box, patch box).

    A frame without labeled keypoints is returned unchanged, without boxes.
    """
    box = eye_box(points, image.shape)
    if box is None:
        return image, None, None
    swapped, patch = swap_eye(image, box, seed)
    return swapped, box, patch


def swap_seed(session_dir: Path, image: str) -> int:
    """The seed a frame is swapped with, so the same swap can be drawn again (`viz`)."""
    names = [p.name for p in sorted(Path(session_dir).glob(FRAME_PATTERN))]
    return SWAP_SEED + names.index(image)


def _read_frame(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(f"Could not read the image {path}.")
    return np.asarray(image)


def _write_swapped_session(src: Path, dst: Path, frames: list[Path]) -> None:
    """Write every frame with its eye swapped, and its labels moved with the eye."""
    labels = pd.read_hdf(src / metrics.LABEL_FILE)
    if not isinstance(labels, pd.DataFrame):
        raise TypeError(f"Expected a DataFrame in {src / metrics.LABEL_FILE}.")
    x_cols = [i for i, c in enumerate(labels.columns) if c[-1] == "x"]
    y_cols = [labels.columns.get_loc((*labels.columns[i][:-1], "y")) for i in x_cols]
    rows = {
        idx[-1] if isinstance(idx, tuple) else Path(str(idx)).name: i
        for i, idx in enumerate(labels.index)
    }
    dst.mkdir(parents=True)
    for frame in frames:
        image = _read_frame(frame)
        row = rows.get(frame.name)
        if row is not None:
            points = np.column_stack(
                [
                    labels.iloc[row, x_cols].to_numpy(float),
                    labels.iloc[row, y_cols].to_numpy(float),
                ]
            )
            image, box, patch = swap_frame(image, points, swap_seed(src, frame.name))
            if box is not None and patch is not None:
                labels.iloc[row, x_cols] += patch[0] - box[0]
                labels.iloc[row, y_cols] += patch[1] - box[1]
        cv2.imwrite(str(dst / frame.name), image)
    labels.to_hdf(dst / metrics.LABEL_FILE, key="df_with_missing", mode="w")


def write_transformed_session(src: Path, dst: Path, transform: str) -> None:
    """Write a transformed copy of a session folder: frames and `CollectedData_dani.h5`.

    "mirror" uses `data.mirror_session` (frames and x-coordinates mirrored, names kept), with
    the width read from the frames. "swap" moves each frame's labels with its eye
    (`swap_frame`). The intensity transforms keep the labels as they are.
    """
    frames = sorted(src.glob(FRAME_PATTERN))
    if not frames:
        raise FileNotFoundError(f"No {FRAME_PATTERN} frames in {src}.")
    if transform == "mirror":
        width = _read_frame(frames[0]).shape[1]
        mirror_session(src, dst, width)
        return
    if transform == "swap":
        _write_swapped_session(src, dst, frames)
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


def _project_labeled_dir(config_path: str | Path) -> Path:
    from deeplabcut.utils import auxiliaryfunctions

    cfg = auxiliaryfunctions.read_config(str(config_path))
    return Path(cfg["project_path"]) / "labeled-data"


def predict_transformed(
    config_path: str | Path,
    shuffle: int,
    trainingsetindex: int,
    transform: str,
    device: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predict a fold's held-out session under one transform: (predictions, labels).

    The labels are those of the transformed frames, e.g. moved with the eye for "swap".
    The held-out session is read from the shuffle's `fold.json` (`splits.create_shuffle`)
    and its frames from the project, so canonical projects are tested on their canonical
    frames.
    """
    if transform not in TRANSFORMS:
        raise ValueError(f"Unknown transform {transform!r}; choose from {TRANSFORMS}.")
    labeled_dir = _project_labeled_dir(config_path)
    held_out = splits.read_fold(config_path, shuffle)["held_out"]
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
    return predictions, labels


def eye_dependence(
    predictions: pd.DataFrame, swapped_labels: pd.DataFrame, labels: pd.DataFrame
) -> dict[str, dict]:
    """Whether predictions on swapped frames follow the eye or stay where it was.

    Per labeled keypoint:
    - follows_eye_rate: share predicted closer to the moved eye than to where it was;
    - context_error_px: mean distance to where the eye was before the swap.

    Returns:
        {"overall": scores, "per_keypoint": {bodypart: scores}}
    """
    keys = ["session", "image", "bodypart"]
    to_eye = metrics.keypoint_table(predictions, swapped_labels)
    to_context = metrics.keypoint_table(predictions, labels)[keys + ["error_px"]]
    table = to_eye.merge(to_context, on=keys, suffixes=("", "_context"))
    table = table[table["visible"]]

    def scores(rows: pd.DataFrame) -> dict[str, float]:
        if rows.empty:
            return {"follows_eye_rate": math.nan, "context_error_px": math.nan}
        return {
            "follows_eye_rate": float(
                (rows["error_px"] < rows["error_px_context"]).mean()
            ),
            "context_error_px": float(rows["error_px_context"].mean()),
        }

    return {
        "overall": scores(table),
        "per_keypoint": {
            bp: scores(table[table["bodypart"] == bp]) for bp in BODYPARTS
        },
    }


def evaluate_robustness(
    config_path: str | Path,
    shuffle: int,
    trainingsetindex: int,
    transforms: Iterable[str] = TRANSFORMS,
    device: str | None = None,
) -> dict[str, dict]:
    """Score a fold's model on its held-out session under each transform.

    The "swap" result also holds `eye_dependence` scores, in "overall" and "per_keypoint".

    Returns:
        {transform: `metrics.evaluate_run` result}; "original" is the held-out score itself.
    """
    results = {}
    for transform in transforms:
        predictions, labels = predict_transformed(
            config_path, shuffle, trainingsetindex, transform, device
        )
        results[transform] = metrics.evaluate_run(predictions, labels)
        if transform == "swap":
            original = metrics.load_labels(_project_labeled_dir(config_path))
            dependence = eye_dependence(predictions, labels, original)
            results[transform]["overall"].update(dependence["overall"])
            for bodypart, scores in dependence["per_keypoint"].items():
                results[transform]["per_keypoint"][bodypart].update(scores)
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
