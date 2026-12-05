"""Score keypoint predictions against the labels, the same way for every experiment.

Errors are given in pixels and in eye widths (the session's median anterior-posterior eye
distance), so close-up and wide-shot sessions can be compared. A keypoint counts as detected
when its likelihood reaches `PCUTOFF`, the lab's threshold.

Typical use, once an experiment has predicted the held-out frames:

    labels = load_labels("data/labeled-data")
    predictions = load_predictions("path/to/predictions.h5")
    metrics = evaluate_run(predictions, labels)
    save_metrics(metrics, "path/to/metrics.json")
"""

from __future__ import annotations

import json
import math
from collections.abc import Hashable
from pathlib import Path

import numpy as np
import pandas as pd

from .data import BODYPARTS

LABEL_FILE = "CollectedData_dani.h5"
PCUTOFF = 0.6
PCK_THRESHOLD = 0.1  # fraction of the eye width
FAR_THRESHOLD = 0.25  # fraction of the eye width
LABEL_COORDS = ["x", "y"]
PREDICTION_COORDS = ["x", "y", "likelihood"]


def _session_image_index(index: pd.Index) -> pd.MultiIndex:
    """Turn DLC's row index into (session, image).

    DLC writes either tuples ("labeled-data", session, image) or path strings
    "labeled-data/session/image"; both end with the session folder and the image name.
    """
    sessions, images = [], []
    for idx in index:
        parts = idx if isinstance(idx, tuple) else Path(str(idx)).parts
        if len(parts) < 2:
            raise ValueError(f"Cannot read a session and an image from row {idx!r}.")
        sessions.append(str(parts[-2]))
        images.append(str(parts[-1]))
    return pd.MultiIndex.from_arrays([sessions, images], names=["session", "image"])


def _read_dlc_table(h5_path: Path, coords: list[str]) -> pd.DataFrame:
    """Read a DLC .h5 table as (session, image) rows and (bodypart, coord) columns."""
    raw = pd.read_hdf(h5_path)
    if not isinstance(raw, pd.DataFrame):
        raise TypeError(f"Expected a DataFrame in {h5_path}, got {type(raw).__name__}.")
    extra_levels: list[Hashable] = [
        level for level in ("scorer", "individuals") if level in raw.columns.names
    ]
    table = raw.droplevel(extra_levels, axis=1)
    table = table.reindex(
        columns=pd.MultiIndex.from_product(
            [BODYPARTS, coords], names=["bodyparts", "coords"]
        )
    )
    table.index = _session_image_index(raw.index)
    return table.astype(float)


def load_labels(labeled_dir: str | Path) -> pd.DataFrame:
    """Load every session's labels under `labeled_dir`; sessions without labels are skipped.

    Only `CollectedData_dani.h5` is read, so leftover label files in a session folder are
    ignored.
    """
    sessions = [
        _read_dlc_table(path, LABEL_COORDS)
        for path in sorted(Path(labeled_dir).glob(f"*/{LABEL_FILE}"))
    ]
    if not sessions:
        raise FileNotFoundError(f"No {LABEL_FILE} found under {labeled_dir}.")
    return pd.concat(sessions).sort_index()


def load_predictions(h5_path: str | Path) -> pd.DataFrame:
    """Load DLC predictions as (session, image) rows and (bodypart, x/y/likelihood) columns."""
    return _read_dlc_table(Path(h5_path), PREDICTION_COORDS)


def eye_width(labels: pd.DataFrame) -> pd.Series:
    """Anterior-posterior eye distance per frame, in pixels."""
    dx = labels[("eye-anterior", "x")] - labels[("eye-posterior", "x")]
    dy = labels[("eye-anterior", "y")] - labels[("eye-posterior", "y")]
    return pd.Series(np.hypot(dx, dy), index=labels.index, name="eye_width_px")


def keypoint_table(
    predictions: pd.DataFrame, labels: pd.DataFrame, pcutoff: float = PCUTOFF
) -> pd.DataFrame:
    """One row per (frame, keypoint): error in pixels and in eye widths, likelihood, visibility.

    Only frames with both a prediction and a label row are kept. Errors are divided by the
    session's median eye width, so frames with a missing eye corner are still scored.
    """
    frames = predictions.index.intersection(labels.index)
    if frames.empty:
        raise ValueError("No frame has both a prediction and a label.")
    preds = predictions.loc[frames]
    truth = labels.loc[frames]
    sessions = frames.get_level_values("session")
    session_width = eye_width(labels).groupby(level="session").median()
    width = session_width.reindex(sessions).to_numpy()

    parts = []
    for bodypart in BODYPARTS:
        dx = (preds[(bodypart, "x")] - truth[(bodypart, "x")]).to_numpy()
        dy = (preds[(bodypart, "y")] - truth[(bodypart, "y")]).to_numpy()
        error = np.hypot(dx, dy)
        parts.append(
            pd.DataFrame(
                {
                    "session": sessions,
                    "image": frames.get_level_values("image"),
                    "bodypart": bodypart,
                    "error_px": error,
                    "error_norm": error / width,
                    "likelihood": preds[(bodypart, "likelihood")].to_numpy(),
                    "visible": truth[(bodypart, "x")].notna().to_numpy(),
                }
            )
        )
    table = pd.concat(parts, ignore_index=True)
    table["detected"] = table["likelihood"] >= pcutoff
    return table


def _mean(values: pd.Series) -> float:
    return float(values.mean()) if len(values) else math.nan


def score(table: pd.DataFrame) -> dict[str, float | int]:
    """Summary scores of a keypoint table, or of any subset of its rows.

    - error and PCK use every labeled keypoint, whatever its likelihood;
    - detection_rate: share of labeled keypoints with likelihood >= pcutoff;
    - confident_wrong_rate: share of detected keypoints further than FAR_THRESHOLD eye widths;
    - false_detection_rate: share of unlabeled (not visible) keypoints that are detected.
    """
    visible = table[table["visible"]]
    detected = visible[visible["detected"]]
    hidden = table[~table["visible"]]
    return {
        "keypoints": len(visible),
        "mean_error_px": _mean(visible["error_px"]),
        "median_error_px": (
            float(visible["error_px"].median()) if len(visible) else math.nan
        ),
        "mean_error_norm": _mean(visible["error_norm"]),
        "pck": _mean(visible["error_norm"] < PCK_THRESHOLD),
        "detection_rate": _mean(visible["detected"]),
        "detected_error_px": _mean(detected["error_px"]),
        "confident_wrong_rate": _mean(detected["error_norm"] > FAR_THRESHOLD),
        "false_detection_rate": _mean(hidden["detected"]),
    }


def score_by(table: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Summary scores per group, e.g. by=["session"] or by=["session", "bodypart"]."""
    records = []
    for key, group in table.groupby(by, sort=True):
        keys = key if isinstance(key, tuple) else (key,)
        records.append({**dict(zip(by, keys)), **score(group)})
    scores = pd.DataFrame(records).set_index(by)
    if by == ["bodypart"]:
        scores = scores.reindex(BODYPARTS)
    return scores


def orientation_accuracy(predictions: pd.DataFrame, labels: pd.DataFrame) -> pd.Series:
    """Per session, the share of frames where the predicted pupil anterior/posterior order is right."""
    frames = predictions.index.intersection(labels.index)
    preds = predictions.loc[frames]
    truth = labels.loc[frames]
    pred_left = preds[("pupil-anterior", "x")] < preds[("pupil-posterior", "x")]
    true_left = truth[("pupil-anterior", "x")] < truth[("pupil-posterior", "x")]
    labeled = (
        truth[("pupil-anterior", "x")].notna() & truth[("pupil-posterior", "x")].notna()
    )
    correct = (pred_left == true_left)[labeled]
    return correct.groupby(level="session").mean().rename("orientation_accuracy")


def evaluate_run(
    predictions: pd.DataFrame, labels: pd.DataFrame, pcutoff: float = PCUTOFF
) -> dict:
    """All scores of one experiment on the frames it predicted, ready for `save_metrics`."""
    table = keypoint_table(predictions, labels, pcutoff)
    orientation = orientation_accuracy(predictions, labels)
    return {
        "pcutoff": pcutoff,
        "sessions": sorted(table["session"].unique().tolist()),
        "overall": score(table),
        "orientation_accuracy": _mean(orientation),
        "per_session": score_by(table, ["session"])
        .join(orientation)
        .to_dict(orient="index"),
        "per_keypoint": score_by(table, ["bodypart"]).to_dict(orient="index"),
    }


def _json_ready(value: object) -> object:
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_ready(v) for v in value]
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return None if math.isnan(value) else round(float(value), 4)
    return value


def save_metrics(metrics: dict, path: str | Path) -> None:
    """Write metrics as JSON; NaN (nothing to score) becomes null."""
    Path(path).write_text(json.dumps(_json_ready(metrics), indent=2), encoding="utf-8")


def load_metrics(path: str | Path) -> dict:
    """Read metrics written by `save_metrics`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compare_runs(runs: dict[str, dict]) -> pd.DataFrame:
    """One row per experiment with its overall scores, for side-by-side comparison."""
    rows = {
        name: {
            "sessions": ", ".join(metrics["sessions"]),
            **metrics["overall"],
            "orientation_accuracy": metrics["orientation_accuracy"],
        }
        for name, metrics in runs.items()
    }
    return pd.DataFrame.from_dict(rows, orient="index")
