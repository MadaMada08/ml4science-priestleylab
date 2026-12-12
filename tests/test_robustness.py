"""The eye-swap transform, on synthetic frames with one bright pixel per labeled keypoint."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src import metrics, robustness, viz
from tests.conftest import BODYPARTS, HEIGHT, WIDTH, write_session

SESSION = "110535"
FRAMES = 6
# An eye-like cluster: corners, top and bottom of the eye, then the pupil inside it.
EYE_SHAPE = np.array(
    [[0, 0], [15, 0], [7, -5], [7, 5], [4, 0], [11, 0], [7, -2], [7, 2]], float
)


def eye_points(rng: np.random.Generator) -> np.ndarray:
    """The 8 keypoints of one eye, somewhere in a frame much larger than the eye."""
    corner = rng.integers([5, 10], [WIDTH - 25, HEIGHT - 10])
    return EYE_SHAPE + corner


def marker_frame(points: np.ndarray) -> np.ndarray:
    image = np.full((HEIGHT, WIDTH, 3), 20, np.uint8)
    for x, y in points[~np.isnan(points).any(axis=1)]:
        image[int(y), int(x)] = 255
    return image


def bright(image: np.ndarray, points: np.ndarray) -> bool:
    return all(image[int(y), int(x), 0] == 255 for x, y in points)


@pytest.fixture
def swapped_session(tmp_path: Path) -> tuple[Path, Path]:
    """A session (first frame unlabeled) and its swapped copy: (original dir, swapped dir)."""
    rng = np.random.default_rng(0)
    coords = np.stack([eye_points(rng) for _ in range(FRAMES)])
    coords[0] = np.nan
    write_session(tmp_path / "original", SESSION, coords)
    robustness.write_transformed_session(
        tmp_path / "original" / SESSION, tmp_path / "swapped" / SESSION, "swap"
    )
    return tmp_path / "original", tmp_path / "swapped"


def test_eye_box_holds_every_keypoint_with_a_margin():
    points = np.array([[20, 30], [40, 30], [30, 25], [np.nan, np.nan]])
    assert robustness.eye_box(points, (HEIGHT, WIDTH), margin=0.25) == (15, 20, 46, 36)
    assert robustness.eye_box(points, (HEIGHT, WIDTH), margin=0) == (20, 25, 41, 31)


def test_eye_box_stays_in_the_frame_and_needs_a_label():
    edge = np.array([[1, 1], [20, 10]], float)
    assert robustness.eye_box(edge, (HEIGHT, WIDTH))[:2] == (0, 0)
    assert robustness.eye_box(np.full((8, 2), np.nan), (HEIGHT, WIDTH)) is None


@pytest.mark.parametrize("seed", range(10))
def test_swap_moves_the_eye_pixels_to_a_free_patch(seed):
    points = eye_points(np.random.default_rng(seed))
    image = marker_frame(points)
    swapped, box, patch = robustness.swap_frame(image, points, seed)

    assert (
        patch[2] - patch[0] == box[2] - box[0]
        and patch[3] - patch[1] == box[3] - box[1]
    )
    assert 0 <= patch[0] and patch[2] <= WIDTH and 0 <= patch[1] and patch[3] <= HEIGHT
    assert not robustness._overlap(box, patch)
    moved = points + [patch[0] - box[0], patch[1] - box[1]]
    assert bright(swapped, moved)
    assert not any(swapped[int(y), int(x), 0] == 255 for x, y in points)
    assert np.array_equal(np.sort(swapped, axis=None), np.sort(image, axis=None))


def test_swap_is_reproducible_and_seed_dependent():
    points = eye_points(np.random.default_rng(0))
    image = marker_frame(points)
    first, _, patch = robustness.swap_frame(image, points, seed=3)
    again, _, same_patch = robustness.swap_frame(image, points, seed=3)
    patches = {robustness.swap_frame(image, points, seed=s)[2] for s in range(10)}
    assert np.array_equal(first, again) and patch == same_patch
    assert len(patches) > 1


def test_a_frame_without_labels_is_left_alone():
    image = marker_frame(eye_points(np.random.default_rng(0)))
    swapped, box, patch = robustness.swap_frame(image, np.full((8, 2), np.nan), seed=0)
    assert swapped is image and box is None and patch is None


def test_swap_needs_room_outside_the_eye():
    whole_frame = np.array([[0, 0], [WIDTH - 1, HEIGHT - 1]], float)
    with pytest.raises(ValueError, match="No room"):
        robustness.swap_frame(marker_frame(whole_frame), whole_frame, seed=0)


def test_swapped_session_moves_the_labels_with_the_pixels(swapped_session):
    original, swapped = swapped_session
    labels = metrics.load_labels(original)
    moved = metrics.load_labels(swapped)
    assert moved.index.equals(labels.index)
    for session, image in labels.index:
        frame = cv2.imread(str(swapped / session / image))
        before = cv2.imread(str(original / session / image))
        points = moved.loc[(session, image)].unstack("coords")[["x", "y"]].to_numpy()
        if labels.loc[(session, image)].isna().all():
            assert np.array_equal(frame, before) and np.isnan(points).all()
        else:
            assert bright(frame, points)
            assert not labels.loc[(session, image)].equals(moved.loc[(session, image)])


def test_the_swap_can_be_drawn_again_as_it_was_written(swapped_session):
    original, swapped = swapped_session
    labels = metrics.load_labels(original)
    session_dir = original / SESSION
    for session, image in labels.index[1:]:
        points = labels.loc[(session, image)].unstack("coords")[["x", "y"]].to_numpy()
        frame = cv2.imread(str(session_dir / image))
        redrawn, _, _ = robustness.swap_frame(
            frame, points, robustness.swap_seed(session_dir, image)
        )
        assert np.array_equal(redrawn, cv2.imread(str(swapped / session / image)))


def predictions_at(labels: pd.DataFrame) -> pd.DataFrame:
    """Confident predictions exactly on `labels`."""
    predictions = labels.copy()
    for bodypart in BODYPARTS:
        predictions[(bodypart, "likelihood")] = 1.0
    return predictions


def test_eye_dependence_tells_following_the_eye_from_staying(swapped_session):
    original, swapped = swapped_session
    labels = metrics.load_labels(original)
    moved = metrics.load_labels(swapped)
    shift = np.hypot(
        moved.xs("x", axis=1, level="coords") - labels.xs("x", axis=1, level="coords"),
        moved.xs("y", axis=1, level="coords") - labels.xs("y", axis=1, level="coords"),
    )

    follows = robustness.eye_dependence(predictions_at(moved), moved, labels)
    assert follows["overall"]["follows_eye_rate"] == 1.0
    assert follows["overall"]["context_error_px"] == pytest.approx(
        np.nanmean(shift.to_numpy())
    )

    stays = robustness.eye_dependence(predictions_at(labels), moved, labels)
    assert stays["overall"] == {"follows_eye_rate": 0.0, "context_error_px": 0.0}
    assert set(stays["per_keypoint"]) == set(BODYPARTS)


def test_evaluate_robustness_adds_eye_dependence_to_swap(swapped_session, monkeypatch):
    original, swapped = swapped_session
    moved = metrics.load_labels(swapped)
    monkeypatch.setattr(
        robustness,
        "predict_transformed",
        lambda *args: (predictions_at(moved), moved),
    )
    monkeypatch.setattr(robustness, "_project_labeled_dir", lambda config: original)

    result = robustness.evaluate_robustness("config.yaml", 1, 0, ["swap"])["swap"]
    assert result["overall"]["follows_eye_rate"] == 1.0
    assert result["overall"]["mean_error_px"] == 0.0
    assert result["per_keypoint"]["pupil-dorsal"]["follows_eye_rate"] == 1.0


def test_show_swap_draws_both_frames(swapped_session):
    original, swapped = swapped_session
    labels = metrics.load_labels(original)
    predictions = predictions_at(metrics.load_labels(swapped))
    image = labels.index[1][1]
    fig = viz.show_swap(original, labels, SESSION, image, predictions)
    assert len(fig.axes) == 2
    plt.close(fig)
    with pytest.raises(ValueError, match="no labeled keypoint"):
        viz.show_swap(original, labels, SESSION, labels.index[0][1])
