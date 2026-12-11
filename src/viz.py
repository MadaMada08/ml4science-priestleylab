"""Visualization for the eye/pupil pipeline.

Display only: it draws what the other modules load and compute (`metrics`,
`augmentation`, `robustness`, `experiments`) and never re-reads an `.h5` or
re-scores. Every plotting function takes an optional `ax` (so panels compose)
and an optional `output_path` folder; a function saves only the figure it owns
(i.e. when `ax` is None, or for the multi-panel views).

Overlays need predictions, which the pipeline does not keep. `predict_session`
regenerates them from a trained fold by reusing `robustness`'s inference:

    preds  = predict_session(config, shuffle=1, trainingsetindex=1, session="110535")
    labels = metrics.load_labels(project_labeled_dir(config))
    compare_frame(project_labeled_dir(config), labels, preds, "110535")
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

from . import augmentation as aug
from . import data, gradcam, metrics, robustness

KEYPOINTS = data.BODYPARTS
_COLORS = {
    bp: plt.cm.rainbow(i / (len(KEYPOINTS) - 1)) for i, bp in enumerate(KEYPOINTS)
}


# ----- shared helpers ---------------------------------------------------------


def _imread(path: Path) -> np.ndarray:
    p = str(Path(path).resolve())
    if len(p) > 250:  # Windows MAX_PATH
        p = "\\\\?\\" + p
    return np.asarray(Image.open(p).convert("RGB"))


def _save(fig: plt.Figure, output_path: str | Path | None, filename: str) -> None:
    if output_path is None:
        return
    folder = Path(output_path)
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / filename, bbox_inches="tight", dpi=150)


def _legend(ax: plt.Axes) -> None:
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=_COLORS[bp],
            markersize=8,
            label=bp,
        )
        for bp in KEYPOINTS
    ]
    ax.legend(handles=handles, fontsize=7, loc="upper right", framealpha=0.6)


def _frame(df: pd.DataFrame, session: str, image: str | None) -> tuple[str, str]:
    images = [idx[1] for idx in df.index if idx[0] == session]
    if not images:
        raise ValueError(f"No frame for session {session!r} in the table.")
    return session, image or images[0]


def _draw(
    ax: plt.Axes,
    df: pd.DataFrame,
    frame: tuple[str, str],
    marker: str,
    size: float,
    pcutoff: float | None = None,
) -> None:
    row = df.loc[frame]
    for bp in KEYPOINTS:
        x, y = row.get((bp, "x")), row.get((bp, "y"))
        if pd.isna(x) or pd.isna(y):
            continue
        like = row.get((bp, "likelihood"))
        faded = (
            pcutoff is not None
            and like is not None
            and not pd.isna(like)
            and like < pcutoff
        )
        ax.scatter(
            x,
            y,
            marker=marker,
            s=size,
            facecolors="none" if faded else [_COLORS[bp]],
            edgecolors=[_COLORS[bp]] if faded else "black",
            linewidths=1.6 if faded else 0.4,
            alpha=0.9,
        )


def project_labeled_dir(config_path: str | Path) -> Path:
    """The labeled-data folder inside a DLC project (where its frames live)."""
    from deeplabcut.utils import auxiliaryfunctions

    cfg = auxiliaryfunctions.read_config(str(config_path))
    return Path(cfg["project_path"]) / "labeled-data"


# ----- per-frame overlays -----------------------------------------------------


def show_labels(
    labeled_dir: str | Path,
    labels: pd.DataFrame,
    session: str,
    image: str | None = None,
    ax: plt.Axes | None = None,
    output_path: str | Path | None = None,
) -> plt.Axes:
    """Draw the human labels (dots) on one frame."""
    frame = _frame(labels, session, image)
    own = ax is None
    if own:
        _, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(_imread(Path(labeled_dir) / session / frame[1]))
    _draw(ax, labels, frame, marker="o", size=45)
    ax.set_title(f"ground truth — {session}/{frame[1]}", fontsize=9)
    ax.axis("off")
    if own:
        _legend(ax)
        _save(ax.figure, output_path, f"labels_{session}.png")
    return ax


def show_predictions(
    labeled_dir: str | Path,
    predictions: pd.DataFrame,
    session: str,
    image: str | None = None,
    pcutoff: float = metrics.PCUTOFF,
    ax: plt.Axes | None = None,
    output_path: str | Path | None = None,
) -> plt.Axes:
    """Draw predictions (filled triangles; hollow when below `pcutoff`) on one frame."""
    frame = _frame(predictions, session, image)
    own = ax is None
    if own:
        _, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(_imread(Path(labeled_dir) / session / frame[1]))
    _draw(ax, predictions, frame, marker="^", size=60, pcutoff=pcutoff)
    ax.set_title(f"predictions — {session}/{frame[1]}", fontsize=9)
    ax.axis("off")
    if own:
        _legend(ax)
        _save(ax.figure, output_path, f"predictions_{session}.png")
    return ax


def compare_frame(
    labeled_dir: str | Path,
    labels: pd.DataFrame,
    predictions: pd.DataFrame,
    session: str,
    image: str | None = None,
    pcutoff: float = metrics.PCUTOFF,
    output_path: str | Path | None = None,
) -> plt.Figure:
    """Ground truth vs predictions on the same frame, side by side."""
    _, image = _frame(predictions, session, image)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6))
    show_labels(labeled_dir, labels, session, image, ax=a1)
    show_predictions(labeled_dir, predictions, session, image, pcutoff=pcutoff, ax=a2)
    _legend(a2)
    fig.tight_layout()
    _save(fig, output_path, f"compare_frame_{session}.png")
    return fig


def compare_models(
    labeled_dir: str | Path,
    labels: pd.DataFrame,
    predictions_by_name: Mapping[str, pd.DataFrame],
    session: str,
    image: str | None = None,
    pcutoff: float = metrics.PCUTOFF,
    output_path: str | Path | None = None,
) -> plt.Figure:
    """Ground truth + several models' predictions on the same frame, side by side."""
    names = list(predictions_by_name)
    _, image = _frame(labels, session, image)
    fig, axes = plt.subplots(1, len(names) + 1, figsize=(6.5 * (len(names) + 1), 6))
    show_labels(labeled_dir, labels, session, image, ax=axes[0])
    for ax, name in zip(axes[1:], names):
        show_predictions(
            labeled_dir,
            predictions_by_name[name],
            session,
            image,
            pcutoff=pcutoff,
            ax=ax,
        )
        ax.set_title(name, fontsize=10)
    _legend(axes[-1])
    fig.tight_layout()
    _save(fig, output_path, f"compare_models_{session}.png")
    return fig


# ----- augmentation preview ---------------------------------------------------


def show_augmentation(
    labeled_dir: str | Path,
    session: str,
    augmentations: Iterable[aug.Augmentation],
    image: str | None = None,
    n: int = 4,
    output_path: str | Path | None = None,
) -> plt.Figure:
    """Show a frame and `n` augmented versions, to see what the model trains on.

    Uses `augmentation.preview_transform`; labels are drawn so geometric transforms
    (e.g. hflip) can be checked to move the keypoints with the pixels.
    """
    labels = metrics.load_labels(labeled_dir)
    frame = _frame(labels, session, image)
    img = _imread(Path(labeled_dir) / session / frame[1])
    row = labels.loc[frame]
    named = [
        (bp, float(row[(bp, "x")]), float(row[(bp, "y")]))
        for bp in KEYPOINTS
        if not pd.isna(row.get((bp, "x")))
    ]
    names = [bp for bp, _, _ in named]
    keypoints = [(x, y) for _, x, y in named]
    transform = aug.preview_transform(augmentations)
    h, w = img.shape[:2]

    fig, axes = plt.subplots(1, n + 1, figsize=(5 * (n + 1), 5))
    for i, ax in enumerate(axes):
        if i == 0:
            frame_img, points, title = img, keypoints, "original"
        else:
            out = transform(
                image=img,
                keypoints=keypoints,
                class_labels=names,
                bboxes=[[0, 0, w, h]],
                bbox_labels=[0],
            )
            frame_img, points, title = out["image"], out["keypoints"], f"aug {i}"
        ax.imshow(frame_img)
        for bp, (x, y) in zip(names, points):
            ax.scatter(
                x, y, s=45, color=[_COLORS[bp]], edgecolors="black", linewidths=0.4
            )
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle(
        f"{session}/{frame[1]} | {[a.name for a in augmentations] or 'none'}",
        fontsize=10,
    )
    fig.tight_layout()
    _save(fig, output_path, f"augmentation_{session}.png")
    return fig


# ----- eye-swap test ----------------------------------------------------------


def _outline(ax: plt.Axes, box: robustness.Box, style: str, label: str) -> None:
    x0, y0, x1, y1 = box
    ax.add_patch(
        Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            fill=False,
            edgecolor="white",
            linestyle=style,
            linewidth=1.2,
            label=label,
        )
    )


def show_swap(
    labeled_dir: str | Path,
    labels: pd.DataFrame,
    session: str,
    image: str | None = None,
    predictions: pd.DataFrame | None = None,
    pcutoff: float = metrics.PCUTOFF,
    output_path: str | Path | None = None,
) -> plt.Figure:
    """The eye-swap test on one frame: the original with its eye box, then the swapped frame.

    The swap is drawn again exactly as `robustness` builds it, with the labels moved along
    with the eye. Pass the model's predictions on the swapped session
    (`robustness.predict_transformed(..., "swap")`) to see whether they follow the eye or
    stay where it was. For a canonical project, pass its own labeled-data folder
    (`project_labeled_dir`) and labels, whose frames are the ones its model saw.
    """
    frame = _frame(labels, session, image)
    session_dir = Path(labeled_dir) / session
    img = _imread(session_dir / frame[1])
    row = labels.loc[frame]
    points = np.array([[row[(bp, "x")], row[(bp, "y")]] for bp in KEYPOINTS], float)
    swapped, box, patch = robustness.swap_frame(
        img, points, robustness.swap_seed(session_dir, frame[1])
    )
    if box is None or patch is None:
        raise ValueError(f"{session}/{frame[1]} has no labeled keypoint to swap.")
    moved = labels.loc[[frame]].copy()
    moved[[(bp, "x") for bp in KEYPOINTS]] += patch[0] - box[0]
    moved[[(bp, "y") for bp in KEYPOINTS]] += patch[1] - box[1]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6))
    a1.imshow(img)
    _draw(a1, labels, frame, marker="o", size=45)
    _outline(a1, box, "-", "eye box")
    _outline(a1, patch, "--", "swapped with")
    a1.set_title(f"original — {session}/{frame[1]}", fontsize=9)
    a2.imshow(swapped)
    _draw(a2, moved, frame, marker="o", size=45)
    if predictions is not None:
        _draw(a2, predictions, frame, marker="^", size=60, pcutoff=pcutoff)
    _outline(a2, box, "--", "where the eye was")
    _outline(a2, patch, "-", "where the eye is")
    a2.set_title("swapped — labels moved with the eye", fontsize=9)
    for ax in (a1, a2):
        ax.axis("off")
        ax.legend(fontsize=7, loc="lower right", framealpha=0.6)
    fig.tight_layout()
    _save(fig, output_path, f"swap_{session}.png")
    return fig


# ----- attention (Grad-CAM, from gradcam) ------------------------------------


def show_gradcam(
    model: gradcam.Model,
    session: str | None = None,
    image: str | None = None,
    bodypart: str | None = None,
    layer: str = gradcam.TARGET_LAYER,
    pcutoff: float = metrics.PCUTOFF,
    ax: plt.Axes | None = None,
    output_path: str | Path | None = None,
) -> plt.Axes:
    """Where `model` looked on one frame: its Grad-CAM map over the frame.

    The map is `bodypart`'s, or the mean over keypoints when None; the triangles are the
    predictions it explains (hollow below `pcutoff`) and the white box is the eye box the
    swap test moves. The map fades out where attention is low. The frame is the model's own (mirrored for a canonical project) and
    the session defaults to its held-out one.
    """
    labels = metrics.load_labels(model.labeled_dir)
    frame = _frame(labels, session or model.held_out, image)
    path = model.labeled_dir / frame[0] / frame[1]
    attention = gradcam.gradcam(model, path, layer)
    cam = attention.map(bodypart)
    predictions = pd.DataFrame(
        [attention.predictions.ravel()],
        index=pd.MultiIndex.from_tuples([frame]),
        columns=pd.MultiIndex.from_product(
            [attention.bodyparts, metrics.PREDICTION_COORDS]
        ),
    )
    if bodypart is not None:
        predictions = predictions[[bodypart]]

    own = ax is None
    if own:
        _, ax = plt.subplots(figsize=(8, 6.5))
    ax.imshow(_imread(path))
    ax.imshow(cam, cmap="jet", alpha=0.6 * cam, vmin=0, vmax=1)
    _draw(ax, predictions, frame, marker="^", size=60, pcutoff=pcutoff)
    title = f"{frame[0]}/{frame[1]} | {bodypart or 'all keypoints'}"
    box = robustness.eye_box(gradcam.label_points(labels.loc[frame]), cam.shape)
    if box is not None:
        _outline(ax, box, "-", "eye box")
        share, level = gradcam.eye_share(cam, box), gradcam.chance(box, cam.shape)
        title += f" | {share:.0%} on the eye (chance {level:.0%})"
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    if own:
        ax.figure.tight_layout()
        stem = Path(frame[1]).stem
        _save(ax.figure, output_path, f"gradcam_{frame[0]}_{stem}.png")
    return ax


def compare_gradcam(
    models: Mapping[str, gradcam.Model],
    session: str | None = None,
    image: str | None = None,
    bodypart: str | None = None,
    layer: str = gradcam.TARGET_LAYER,
    output_path: str | Path | None = None,
) -> plt.Figure:
    """The same frame's Grad-CAM under each model, side by side (e.g. no-aug vs augmented).

    `models` maps a name to a loaded fold (`experiments.load_fold_model`). The session
    defaults to the first model's held-out one; each model sees its own project's frame.
    """
    names = list(models)
    first = models[names[0]]
    frame = _frame(
        metrics.load_labels(first.labeled_dir), session or first.held_out, image
    )
    fig, axes = plt.subplots(1, len(names), figsize=(7 * len(names), 6), squeeze=False)
    for ax, name in zip(axes[0], names, strict=True):
        show_gradcam(models[name], *frame, bodypart=bodypart, layer=layer, ax=ax)
        ax.set_title(f"{name}\n{ax.get_title()}", fontsize=9)
    fig.tight_layout()
    _save(fig, output_path, f"gradcam_{frame[0]}_{Path(frame[1]).stem}_compare.png")
    return fig


def plot_attention(
    attention: pd.DataFrame,
    bodypart: str = gradcam.ALL,
    ax: plt.Axes | None = None,
    output_path: str | Path | None = None,
) -> plt.Axes:
    """Share of attention on the eye per experiment and held-out session.

    From `experiments.load_attention`. The black tick on each bar is chance: the share
    attention spread evenly over the frame would get.
    """
    frames = attention.xs(bodypart, level="bodypart")
    means = frames.groupby(level=["experiment", "held_out"])[["eye_share", "chance"]]
    table = means.mean()
    shares = table["eye_share"].unstack("held_out")
    chance = table["chance"].unstack("held_out")
    own = ax is None
    if own:
        _, ax = plt.subplots(figsize=(10, 6))
    shares.plot.bar(ax=ax)
    for bars, held_out in zip(ax.containers, shares.columns, strict=True):
        for bar, experiment in zip(bars, shares.index, strict=True):
            level = chance.loc[experiment, held_out]
            if not pd.isna(level):
                ax.hlines(
                    level, bar.get_x(), bar.get_x() + bar.get_width(), colors="black"
                )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("share of attention on the eye")
    ax.set_xlabel("experiment")
    ax.set_title(f"Grad-CAM attention on the eye ({bodypart})")
    handles, names = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], color="black"))
    ax.legend(handles, [*names, "chance"], title="held out", fontsize=7)
    if own:
        ax.figure.tight_layout()
        _save(ax.figure, output_path, f"attention_{bodypart}.png")
    return ax


# ----- score charts (from a metrics.evaluate_run result) ----------------------


def _bar(
    values: dict[str, float],
    order: list[str],
    title: str,
    xlabel: str,
    ax: plt.Axes | None,
    output_path: str | Path | None,
    filename: str,
) -> plt.Axes:
    own = ax is None
    if own:
        _, ax = plt.subplots(figsize=(7, 5))
    labels = [k for k in order if k in values]
    ax.barh(labels, [values[k] for k in labels])
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    if own:
        ax.figure.tight_layout()
        _save(ax.figure, output_path, filename)
    return ax


def plot_per_keypoint(
    result: dict,
    metric: str = "mean_error_px",
    ax: plt.Axes | None = None,
    output_path: str | Path | None = None,
) -> plt.Axes:
    """Per-keypoint `metric` from a `metrics.evaluate_run` result."""
    values = {bp: scores[metric] for bp, scores in result["per_keypoint"].items()}
    return _bar(
        values,
        KEYPOINTS,
        f"per-keypoint {metric}",
        metric,
        ax,
        output_path,
        f"per_keypoint_{metric}.png",
    )


def plot_per_session(
    result: dict,
    metric: str = "mean_error_px",
    ax: plt.Axes | None = None,
    output_path: str | Path | None = None,
) -> plt.Axes:
    """Per-session `metric` from a `metrics.evaluate_run` result."""
    values = {s: scores[metric] for s, scores in result["per_session"].items()}
    return _bar(
        values,
        sorted(values),
        f"per-session {metric}",
        metric,
        ax,
        output_path,
        f"per_session_{metric}.png",
    )


# ----- experiment comparison (from experiments.load_results) ------------------


def plot_comparison(
    results: pd.DataFrame,
    metric: str = "mean_error_px",
    transform: str = "original",
    ax: plt.Axes | None = None,
    output_path: str | Path | None = None,
) -> plt.Axes:
    """Grouped bars of `metric` per experiment and held-out session, for one transform."""
    table = results.xs(transform, level="transform")[metric].unstack("held_out")
    own = ax is None
    if own:
        _, ax = plt.subplots(figsize=(10, 6))
    table.plot.bar(ax=ax)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_ylabel(metric)
    ax.set_xlabel("experiment")
    ax.set_title(f"{metric} by experiment and held-out session ({transform})")
    ax.legend(title="held out", fontsize=7)
    if own:
        ax.figure.tight_layout()
        _save(ax.figure, output_path, f"comparison_{metric}_{transform}.png")
    return ax


def plot_robustness(
    results: pd.DataFrame,
    experiment: str,
    held_out: str,
    metric: str = "mean_error_px",
    ax: plt.Axes | None = None,
    output_path: str | Path | None = None,
) -> plt.Axes:
    """Bars of `metric` per robustness transform for one fold — the invariance view.

    A biased model swings across transforms; an invariant one stays flat.
    """
    row = results.loc[(experiment, held_out)][metric]
    order = [t for t in robustness.TRANSFORMS if t in row.index]
    own = ax is None
    if own:
        _, ax = plt.subplots(figsize=(7, 5))
    ax.bar(order, [row[t] for t in order])
    ax.set_ylabel(metric)
    ax.set_title(f"{experiment} | held out {held_out} | {metric} by transform")
    if own:
        ax.figure.tight_layout()
        _save(ax.figure, output_path, f"robustness_{experiment}_{held_out}.png")
    return ax


# ----- predictions (reuses robustness) ----------------------------------------


def predict_session(
    config_path: str | Path,
    shuffle: int,
    trainingsetindex: int,
    session: str,
    device: str | None = None,
) -> pd.DataFrame:
    """Predict one session's frames with a fold's selected snapshot, as a DataFrame.

    Reuses `robustness`'s inference so the snapshot choice matches the rest of the
    pipeline. The predictions are not written anywhere permanent.
    """
    session_dir = project_labeled_dir(config_path) / session
    with tempfile.TemporaryDirectory() as tmp:
        return robustness._predict(
            config_path, shuffle, trainingsetindex, session_dir, Path(tmp), device
        )


# ----- training curves (fold-aware) -------------------------------------------


def plot_training_curves(
    config_path: str | Path, shuffle: int, output_path: str | Path | None = None
) -> plt.Figure:
    """Train/validation loss and validation metrics over epochs for one fold.

    Validation is DLC's "test" set here (the fold's val split), used to pick the
    snapshot — so these curves are the overfitting view, per fold.
    """
    stats = pd.read_csv(
        robustness.train_folder(config_path, shuffle) / "learning_stats.csv"
    )
    evals = stats.dropna(subset=["metrics/test.rmse"])
    snapshot = robustness.selected_snapshot(config_path, shuffle)
    selected_epoch = int(snapshot.stem.split("-")[-1])

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    a1.plot(stats["step"], stats["losses/train.total_loss"], label="train")
    a1.plot(
        evals["step"], evals["losses/eval.total_loss"], marker="o", label="validation"
    )
    a1.set_yscale("log")
    a1.set_xlabel("epoch")
    a1.set_ylabel("loss")
    a1.set_title("loss — train vs validation")
    a1.legend()

    a2.plot(
        evals["step"], evals["metrics/test.rmse"], marker="o", label="mean error (val)"
    )
    a2.axvline(
        selected_epoch,
        color="grey",
        ls="--",
        label=f"selected snapshot (epoch {selected_epoch})",
    )
    a2.set_xlabel("epoch")
    a2.set_ylabel("error (px)")
    a2.set_title("validation error")
    a2.legend()

    fig.suptitle(f"shuffle {shuffle}", fontsize=10)
    fig.tight_layout()
    _save(fig, output_path, f"training_shuffle{shuffle}.png")
    return fig
