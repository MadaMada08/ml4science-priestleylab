"""Grad-CAM: which parts of a frame drive a trained model's keypoint predictions.

For one keypoint, the model's heatmap value at its peak (the likelihood DLC reports for the
predicted location) is back-propagated to a layer of the network: by default the backbone's
output, the feature map every head reads. Each channel of that layer is weighted by its mean
gradient, and the positive part of the weighted sum, brought back to the frame's pixels, is
where the model "looked" for that keypoint (Selvaraju et al., 2017).

    model = load_model(config, shuffle=1)        # a trained fold, run as DLC runs it
    attention = gradcam(model, frame_path)       # one map per keypoint
    eye_share(attention.map(), box)              # share of the attention on the eye

`attention_on_eye` does this for every labeled frame of the fold's held-out session. The eye
is the box the rectangle-swap test moves (`robustness.eye_box`), so both tests look at the
same region. `viz.show_gradcam` and `viz.compare_gradcam` draw the maps, and
`experiments.add_attention` stores the shares next to a fold's scores.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pandas as pd

from . import metrics, robustness, splits
from .data import BODYPARTS

if TYPE_CHECKING:
    import torch

# The backbone's output: the features every head reads.
TARGET_LAYER = "backbone"
# The bodypart name of the map averaged over keypoints.
ALL = "all"
HEAD = "bodypart"


@dataclass(frozen=True)
class Model:
    """A trained fold, loaded with DLC's own inference preprocessing."""

    network: torch.nn.Module
    preprocess: Callable
    bodyparts: tuple[str, ...]
    labeled_dir: Path
    held_out: str
    snapshot: Path
    device: str


@dataclass(frozen=True)
class Attention:
    """Grad-CAM of one frame: a map per keypoint, in the frame's pixels, scaled to max 1.

    `predictions` is (keypoints, 3): the model's x, y and likelihood, also in the frame's
    pixels; each keypoint's map explains its prediction.
    """

    maps: np.ndarray
    bodyparts: tuple[str, ...]
    predictions: np.ndarray

    def map(self, bodypart: str | None = None) -> np.ndarray:
        """One keypoint's map, or the keypoints' mean (each counts once) when None."""
        if bodypart is None:
            return _unit_max(self.maps.mean(axis=0))
        if bodypart not in self.bodyparts:
            raise ValueError(
                f"Unknown bodypart {bodypart!r}; choose from {self.bodyparts}."
            )
        return self.maps[self.bodyparts.index(bodypart)]


def _unit_max(cam: np.ndarray) -> np.ndarray:
    peak = cam.max()
    return cam / peak if peak > 0 else cam


def load_model(
    config_path: str | Path,
    shuffle: int,
    snapshot: str | Path | None = None,
    device: str | None = None,
) -> Model:
    """Load a fold's network as DLC's inference builds it, ready for `gradcam`.

    The snapshot defaults to the one inference uses (`robustness.selected_snapshot`); the
    frames are the project's own, i.e. mirrored ones for a canonical project.
    """
    from deeplabcut.pose_estimation_pytorch.apis.utils import get_pose_inference_runner
    from deeplabcut.pose_estimation_pytorch.task import Task
    from deeplabcut.utils import auxiliaryfunctions

    model_config = robustness.train_folder(config_path, shuffle) / "pytorch_config.yaml"
    pose_config = auxiliaryfunctions.read_plainconfig(str(model_config))
    if Task(pose_config["method"]) != Task.BOTTOM_UP:
        raise ValueError(
            f"Grad-CAM supports bottom-up models; shuffle {shuffle} is {pose_config['method']!r}."
        )
    if snapshot is None:
        snapshot = robustness.selected_snapshot(config_path, shuffle)
    runner = get_pose_inference_runner(
        model_config=str(model_config), snapshot_path=str(snapshot), device=device
    )
    runner.model.eval()
    return Model(
        network=runner.model,
        preprocess=runner.preprocessor,
        bodyparts=tuple(pose_config["metadata"]["bodyparts"]),
        labeled_dir=robustness._project_labeled_dir(config_path),
        held_out=splits.read_fold(config_path, shuffle)["held_out"],
        snapshot=Path(snapshot),
        device=str(runner.device),
    )


def gradcam(
    model: Model, image: str | Path | np.ndarray, layer: str = TARGET_LAYER
) -> Attention:
    """Grad-CAM of every keypoint on one frame.

    `image` is a frame's path, or an array in the model's color mode (RGB unless the
    project says otherwise). `layer` names a module of `model.network` whose output is one
    feature map, e.g. "backbone.model.layer3" for an earlier ResNet stage.
    """
    import torch
    import torch.nn.functional as F

    source = image if isinstance(image, np.ndarray) else str(image)
    inputs, context = model.preprocess(source, {})
    features: list = []

    def start_graph(_module, _inputs, output):
        # Gradients are only needed from `layer` on: recording the whole backbone's
        # graph at full resolution takes gigabytes.
        features.append(output)
        if isinstance(output, torch.Tensor):
            torch.set_grad_enabled(True)
            features[-1] = output.detach().requires_grad_(True)
            return features[-1]
        return None

    hook = model.network.get_submodule(layer).register_forward_hook(start_graph)
    try:
        with torch.no_grad():
            outputs = model.network(inputs.to(model.device))
    finally:
        hook.remove()
    if len(features) != 1 or not isinstance(features[0], torch.Tensor):
        raise ValueError(
            f"Layer {layer!r} must output one feature map, once per forward pass."
        )
    activations = features[0]
    values = activations[0].detach()
    cams = []
    with torch.enable_grad():
        for heatmap in outputs[HEAD]["heatmap"][0]:
            (grad,) = torch.autograd.grad(heatmap.max(), activations, retain_graph=True)
            weights = grad[0].mean(dim=(1, 2), keepdim=True)
            cams.append(torch.relu((weights * values).sum(dim=0)))
    cams = F.interpolate(
        torch.stack(cams)[None],
        size=tuple(inputs.shape[-2:]),
        mode="bilinear",
        align_corners=False,
    )[0]
    poses = model.network.get_predictions(outputs)[HEAD]["poses"][0, 0]

    # DLC maps input pixels back to the frame as p_frame = p_input * scale + offset.
    width, height = context["image_size"]
    (ox, oy), (sx, sy) = context["offsets"], context["scales"]
    frame_to_input = np.float32([[1 / sx, 0, -ox / sx], [0, 1 / sy, -oy / sy]])
    maps = np.stack(
        [
            _unit_max(
                cv2.warpAffine(
                    cam,
                    frame_to_input,
                    (width, height),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                )
            )
            for cam in cams.cpu().numpy()
        ]
    )
    predictions = poses.detach().cpu().numpy().astype(float)
    predictions[:, 0] = predictions[:, 0] * sx + ox
    predictions[:, 1] = predictions[:, 1] * sy + oy
    return Attention(maps=maps, bodyparts=model.bodyparts, predictions=predictions)


def eye_share(cam: np.ndarray, box: robustness.Box) -> float:
    """Share of a map's attention inside `box`; NaN for a map with no attention at all."""
    total = float(cam.sum())
    if total <= 0:
        return float("nan")
    x0, y0, x1, y1 = box
    return float(cam[y0:y1, x0:x1].sum()) / total


def chance(box: robustness.Box, shape: tuple[int, ...]) -> float:
    """The box's share of the frame: the eye share of attention spread evenly."""
    x0, y0, x1, y1 = box
    return (x1 - x0) * (y1 - y0) / (shape[0] * shape[1])


def label_points(row: pd.Series) -> np.ndarray:
    """A label row as (keypoints, 2) x/y, NaN where a keypoint is not labeled."""
    return np.array([[row[(bp, "x")], row[(bp, "y")]] for bp in BODYPARTS], float)


def attention_on_eye(
    model: Model, max_frames: int | None = None, layer: str = TARGET_LAYER
) -> pd.DataFrame:
    """How much of the model's attention sits on the eye, over its held-out frames.

    One row per (image, bodypart), plus bodypart "all" for the keypoints' mean map:
    - eye_share: share of the map inside the eye box (`robustness.eye_box`);
    - chance: the box's share of the frame, what attention spread evenly would score;
    - likelihood: the keypoint's predicted likelihood (NaN for "all").
    Frames without labels have no eye box and are skipped. `max_frames` takes that many
    frames spread evenly over the session, for a quicker look.
    """
    labels = metrics.load_labels(model.labeled_dir).loc[model.held_out]
    labels = labels[labels.notna().any(axis=1)]
    if max_frames is not None and max_frames < len(labels):
        picks = np.linspace(0, len(labels) - 1, max_frames).round().astype(int)
        labels = labels.iloc[np.unique(picks)]
    rows = []
    for image, row in labels.iterrows():
        attention = gradcam(model, model.labeled_dir / model.held_out / image, layer)
        shape = attention.maps.shape[1:]
        box = robustness.eye_box(label_points(row), shape)
        if box is None:
            continue
        maps = [*attention.maps, attention.map()]
        names = [*attention.bodyparts, ALL]
        likelihoods = [*attention.predictions[:, 2], np.nan]
        for name, cam, likelihood in zip(names, maps, likelihoods, strict=True):
            rows.append(
                {
                    "session": model.held_out,
                    "image": image,
                    "bodypart": name,
                    "eye_share": eye_share(cam, box),
                    "chance": chance(box, shape),
                    "likelihood": float(likelihood),
                }
            )
    return pd.DataFrame(
        rows,
        columns=["session", "image", "bodypart", "eye_share", "chance", "likelihood"],
    )
