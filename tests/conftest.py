"""A small synthetic DLC project with the lab's 8 sessions and 8 bodyparts.

Each frame is dark with one bright pixel per labeled keypoint, so a transform can be checked
by looking for the pixel at the transformed coordinates. A few frames have no labels, like
the dataset's frames where the eye is not visible.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

BODYPARTS = [
    "eye-anterior",
    "eye-posterior",
    "eye-dorsal",
    "eye-ventral",
    "pupil-anterior",
    "pupil-posterior",
    "pupil-dorsal",
    "pupil-ventral",
]
SESSIONS = [
    "094124",
    "110535",
    "115300",
    "131707",
    "135059",
    "171101",
    "172731",
    "214411",
]
FRAMES_PER_SESSION = 12
UNLABELED_PER_SESSION = 2
HEIGHT, WIDTH = 64, 96
SCORER = "dani"


def synthetic_labels(session_index: int, rng: np.random.Generator) -> np.ndarray:
    """Return (frames, bodyparts, 2) integer pixel coordinates, NaN for unlabeled frames."""
    coords = np.empty((FRAMES_PER_SESSION, len(BODYPARTS), 2))
    for f in range(FRAMES_PER_SESSION):
        xs = rng.choice(np.arange(4, WIDTH - 4), size=len(BODYPARTS), replace=False)
        ys = rng.integers(4, HEIGHT - 4, size=len(BODYPARTS))
        coords[f, :, 0], coords[f, :, 1] = xs, ys
    coords[:UNLABELED_PER_SESSION] = np.nan
    return coords


def write_session(labeled_dir: Path, session: str, coords: np.ndarray) -> None:
    folder = labeled_dir / session
    folder.mkdir(parents=True)
    images = [f"img{f:03d}.png" for f in range(len(coords))]
    for name, frame_coords in zip(images, coords, strict=True):
        image = np.full((HEIGHT, WIDTH, 3), 20, np.uint8)
        for x, y in frame_coords:
            if not np.isnan(x):
                image[int(y), int(x)] = 255
        cv2.imwrite(str(folder / name), image)
    columns = pd.MultiIndex.from_product(
        [[SCORER], BODYPARTS, ["x", "y"]], names=["scorer", "bodyparts", "coords"]
    )
    index = pd.MultiIndex.from_tuples(
        [("labeled-data", session, name) for name in images]
    )
    labels = pd.DataFrame(coords.reshape(len(images), -1), index=index, columns=columns)
    labels.to_hdf(
        folder / f"CollectedData_{SCORER}.h5", key="df_with_missing", mode="w"
    )


@pytest.fixture
def dlc_project(tmp_path: Path) -> Path:
    """Create the synthetic project and return its config.yaml path."""
    import deeplabcut
    from deeplabcut.utils import auxiliaryfunctions

    video = tmp_path / "bootstrap.avi"
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (WIDTH, HEIGHT)
    )
    for _ in range(3):
        writer.write(np.zeros((HEIGHT, WIDTH, 3), np.uint8))
    writer.release()

    config_path = deeplabcut.create_new_project(
        "synthetic",
        SCORER,
        [str(video)],
        working_directory=str(tmp_path),
        copy_videos=False,
    )
    cfg = auxiliaryfunctions.read_config(config_path)
    project = Path(cfg["project_path"])
    cfg["bodyparts"] = BODYPARTS
    cfg["video_sets"] = {
        str(project / "videos" / f"{s}.mp4"): {"crop": f"0, {WIDTH}, 0, {HEIGHT}"}
        for s in SESSIONS
    }
    cfg["engine"] = "pytorch"
    cfg["default_net_type"] = "resnet_50"
    auxiliaryfunctions.write_config(config_path, cfg)

    rng = np.random.default_rng(0)
    for i, session in enumerate(SESSIONS):
        write_session(project / "labeled-data", session, synthetic_labels(i, rng))
    return Path(config_path)
