"""Grad-CAM: the maps on a network whose answer is known, then on a real DLC fold."""

from __future__ import annotations

import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch

from src import gradcam, metrics, robustness, splits, viz
from tests.conftest import BODYPARTS, FRAMES_PER_SESSION, UNLABELED_PER_SESSION

HELD_OUT = "110535"
STRIDE = 4


class Toy(torch.nn.Module):
    """Keypoint k's heatmap is channel k of the image pooled by STRIDE, so its map is too."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = torch.nn.AvgPool2d(STRIDE)
        self.unused = torch.nn.Identity()

    def forward(self, x: torch.Tensor) -> dict:
        return {gradcam.HEAD: {"heatmap": self.backbone(x)}}

    def get_predictions(self, outputs: dict) -> dict:
        heatmaps = outputs[gradcam.HEAD]["heatmap"][0]
        width = heatmaps.shape[-1]
        peaks = heatmaps.flatten(1).argmax(dim=1)
        xs = (peaks % width) * STRIDE + STRIDE / 2
        ys = (peaks // width) * STRIDE + STRIDE / 2
        poses = torch.stack([xs, ys, torch.ones_like(xs)], dim=1).float()
        return {gradcam.HEAD: {"poses": poses[None, None]}}


def toy_model() -> gradcam.Model:
    """The toy network behind DLC's preprocessing, padding frames at a random position.

    The padding is zeros rather than DLC's default mirror, so no square is copied into it.
    """
    from deeplabcut.pose_estimation_pytorch.data.preprocessor import (
        build_bottom_up_preprocessor,
    )
    from deeplabcut.pose_estimation_pytorch.data.transforms import build_transforms

    padding = {
        "pad_width_divisor": 32,
        "pad_height_divisor": 32,
        "border_mode": "constant",
    }
    transform = build_transforms({"auto_padding": padding})
    return gradcam.Model(
        network=Toy().eval(),
        preprocess=build_bottom_up_preprocessor("RGB", transform),
        bodyparts=("red", "green", "blue"),
        labeled_dir=Path("."),
        held_out=HELD_OUT,
        snapshot=Path("."),
        device="cpu",
    )


def grow(box: robustness.Box, pad: int) -> robustness.Box:
    return box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad


RED, GREEN = (4, 8, 12, 16), (36, 24, 44, 32)


def two_squares() -> np.ndarray:
    """A 40x52 frame (padded to 64x64) with a red square and a green one, no blue."""
    image = np.zeros((40, 52, 3), np.uint8)
    for (x0, y0, x1, y1), channel in ((RED, 0), (GREEN, 1)):
        image[y0:y1, x0:x1, channel] = 255
    return image


@pytest.mark.parametrize("seed", range(5))
def test_each_keypoint_map_lights_up_what_it_reads(seed):
    random.seed(seed)  # albumentations draws the padding position from `random`
    attention = gradcam.gradcam(toy_model(), two_squares())

    assert attention.maps.shape == (3, 40, 52)
    red, green, blue = attention.maps
    for cam, own, other in ((red, RED, GREEN), (green, GREEN, RED)):
        assert cam.max() == pytest.approx(1.0)
        assert gradcam.eye_share(cam, grow(own, STRIDE)) > 0.97
        assert gradcam.eye_share(cam, grow(other, STRIDE)) < 0.01
    assert not blue.any()
    assert np.isnan(gradcam.eye_share(blue, RED))


@pytest.mark.parametrize("seed", range(5))
def test_predictions_come_back_in_the_frames_pixels(seed):
    random.seed(seed)
    attention = gradcam.gradcam(toy_model(), two_squares())
    for (x, y, likelihood), box in zip(attention.predictions[:2], (RED, GREEN)):
        x0, y0, x1, y1 = grow(box, STRIDE)
        assert x0 <= x <= x1 and y0 <= y <= y1
        assert likelihood == 1.0


def test_the_mean_map_weighs_each_keypoint_once():
    attention = gradcam.Attention(
        maps=np.stack([np.eye(4), np.zeros((4, 4)), np.eye(4)[::-1]]),
        bodyparts=("a", "b", "c"),
        predictions=np.zeros((3, 3)),
    )
    combined = attention.map()
    assert combined.max() == 1.0
    assert combined[0, 0] == combined[0, 3] == 1.0
    assert attention.map("b").sum() == 0
    with pytest.raises(ValueError, match="Unknown bodypart"):
        attention.map("d")


def test_eye_share_of_an_even_map_is_chance():
    cam = np.ones((10, 20))
    assert gradcam.eye_share(cam, (0, 0, 5, 4)) == pytest.approx(20 / 200)
    assert gradcam.chance((0, 0, 5, 4), cam.shape) == pytest.approx(20 / 200)
    assert gradcam.eye_share(cam, (0, 0, 20, 10)) == pytest.approx(1.0)


@pytest.mark.parametrize("grad_enabled", [True, False])
def test_gradcam_leaves_the_callers_gradient_mode_alone(grad_enabled):
    with torch.set_grad_enabled(grad_enabled):
        attention = gradcam.gradcam(toy_model(), two_squares())
        assert torch.is_grad_enabled() == grad_enabled
    assert attention.maps[0].max() == pytest.approx(1.0)


def test_a_layer_must_give_one_feature_map():
    with pytest.raises(ValueError, match="one feature map"):
        gradcam.gradcam(toy_model(), two_squares(), layer="unused")


# A real fold: DLC's own network and preprocessing, with random weights.


@pytest.fixture
def fold(dlc_project: Path) -> tuple[Path, int]:
    """Shuffle 1 holds out HELD_OUT; a random-weight snapshot stands in for training."""
    from deeplabcut.pose_estimation_pytorch.models import PoseModel
    from deeplabcut.utils import auxiliaryfunctions

    folds = splits.loso(splits.merged_frames(dlc_project), [HELD_OUT])
    index = splits.create_shuffle(dlc_project, 1, folds[HELD_OUT], HELD_OUT)
    folder = robustness.train_folder(dlc_project, 1)
    cfg = auxiliaryfunctions.read_plainconfig(str(folder / "pytorch_config.yaml"))
    torch.manual_seed(0)
    network = PoseModel.build(cfg["model"])
    torch.save({"model": network.state_dict()}, folder / "snapshot-001.pt")
    return dlc_project, index


def test_load_model_reads_the_fold(fold):
    config, _ = fold
    model = gradcam.load_model(config, 1, device="cpu")
    assert model.held_out == HELD_OUT
    assert model.bodyparts == tuple(BODYPARTS)
    assert model.snapshot.name == "snapshot-001.pt"
    assert model.labeled_dir == viz.project_labeled_dir(config)


def test_the_maps_explain_dlcs_own_predictions(fold, tmp_path):
    config, index = fold
    model = gradcam.load_model(config, 1, device="cpu")
    session_dir = model.labeled_dir / HELD_OUT
    dlc = robustness._predict(config, 1, index, session_dir, tmp_path, "cpu")
    for image in sorted(p.name for p in session_dir.glob("*.png"))[:3]:
        attention = gradcam.gradcam(model, session_dir / image)
        assert attention.maps.shape[1:] == (64, 96)
        expected = dlc.loc[(HELD_OUT, image)]
        for bp, (x, y, likelihood) in zip(BODYPARTS, attention.predictions):
            assert x == pytest.approx(expected[(bp, "x")], abs=1e-3)
            assert y == pytest.approx(expected[(bp, "y")], abs=1e-3)
            assert likelihood == pytest.approx(expected[(bp, "likelihood")], abs=1e-4)


def test_attention_on_eye_scores_every_labeled_frame(fold):
    model = gradcam.load_model(fold[0], 1, device="cpu")
    table = gradcam.attention_on_eye(model)

    labeled = FRAMES_PER_SESSION - UNLABELED_PER_SESSION
    assert table["image"].nunique() == labeled
    assert len(table) == labeled * (len(BODYPARTS) + 1)
    assert set(table["bodypart"]) == {*BODYPARTS, gradcam.ALL}
    assert (table["session"] == HELD_OUT).all()
    assert table["eye_share"].dropna().between(0, 1).all()
    assert table["chance"].between(0, 1).all() and (table["chance"] > 0).all()
    mean_rows = table[table["bodypart"] == gradcam.ALL]
    assert mean_rows["likelihood"].isna().all()
    assert table[table["bodypart"] != gradcam.ALL]["likelihood"].notna().all()

    quick = gradcam.attention_on_eye(model, max_frames=3)
    assert quick["image"].nunique() == 3


def test_viz_draws_one_frame_and_compares_models(fold, tmp_path):
    model = gradcam.load_model(fold[0], 1, device="cpu")
    ax = viz.show_gradcam(model, bodypart="pupil-dorsal")
    assert HELD_OUT in ax.get_title() and "pupil-dorsal" in ax.get_title()

    labels = metrics.load_labels(model.labeled_dir).loc[HELD_OUT]
    image = labels[labels.notna().any(axis=1)].index[0]
    ax = viz.show_gradcam(model, image=image, output_path=tmp_path)
    assert "on the eye" in ax.get_title()
    assert (tmp_path / f"gradcam_{HELD_OUT}_{Path(image).stem}.png").exists()

    fig = viz.compare_gradcam({"no-aug": model, "augmented": model}, image=image)
    titles = [ax.get_title() for ax in fig.axes]
    assert titles[0].startswith("no-aug") and titles[1].startswith("augmented")
    plt.close("all")


def test_plot_attention_marks_chance_on_every_bar():
    rows = [
        (experiment, held_out, "img1.png", gradcam.ALL, share, 0.1)
        for experiment, share in (("baseline", 0.3), ("augmented", 0.6))
        for held_out in ("110535", "115300")
    ]
    attention = pd.DataFrame(
        rows,
        columns=["experiment", "held_out", "image", "bodypart", "eye_share", "chance"],
    ).set_index(["experiment", "held_out", "image", "bodypart"])
    ax = viz.plot_attention(attention)
    assert len(ax.collections) == 4  # one chance tick per bar
    assert [t.get_text() for t in ax.get_legend().get_texts()][-1] == "chance"
    plt.close("all")
