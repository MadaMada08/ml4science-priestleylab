"""Build a DeepLabCut project from a labelled-data folder.

`labeled_dir` points at a folder whose subfolders are sessions, each holding the
frames and a CollectedData_dani label file. The project is built from our
original data; training-time augmentation is what makes the model robust.
The one build option here is `canonical`, which mirrors the sessions facing
the wrong way into a single orientation — used later as a comparison condition
against augmentation.
"""

import shutil
from pathlib import Path

import cv2
import pandas as pd
import deeplabcut
from deeplabcut.utils import auxiliaryfunctions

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
FRAME_SIZE = (1280, 1024)  # width, height


def _sessions(labeled_dir: Path) -> list[str]:
    """List the session folders that contain a label file."""
    return sorted(
        p.name
        for p in labeled_dir.iterdir()
        if p.is_dir() and list(p.glob("CollectedData_*.h5"))
    )


def _orientation(labels: pd.DataFrame) -> str:
    """Return 'left' or 'right' — the image side anterior sits on, relative to posterior."""
    anterior = labels.loc[:, (slice(None), "eye-anterior", "x")].mean().mean()
    posterior = labels.loc[:, (slice(None), "eye-posterior", "x")].mean().mean()
    return "left" if anterior < posterior else "right"


def _copy_session(src: Path, dst: Path) -> None:
    """Copy a labelled session folder unchanged."""
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        shutil.copy2(f, dst / f.name)


def mirror_session(src: Path, dst: Path, width: int = FRAME_SIZE[0]) -> None:
    """Write a horizontally mirrored copy of a labelled session.

    Frames are flipped left-right and label x-coordinates become `width-1-x`.
    Shared with the robustness test, which mirrors the same way.
    """
    dst.mkdir(parents=True, exist_ok=True)
    for frame in src.glob("img*.png"):
        cv2.imwrite(str(dst / frame.name), cv2.flip(cv2.imread(str(frame)), 1))
    labels = pd.read_hdf(next(src.glob("CollectedData_*.h5")))
    x_cols = [c for c in labels.columns if c[-1] == "x"]
    labels[x_cols] = width - 1 - labels[x_cols]
    labels.to_hdf(dst / "CollectedData_dani.h5", key="df_with_missing", mode="w")
    labels.to_csv(dst / "CollectedData_dani.csv")


def _bootstrap_video(labeled_dir: Path, session: str) -> str:
    """Stitch a session's frames into a throwaway video so DLC can create a project.

    DLC refuses to create a project without a video, yet we train from the
    labelled frames, not video — so this exists only to satisfy project creation
    and is deleted afterward.
    """
    frames = sorted((labeled_dir / session).glob("img*.png"))
    height, width = cv2.imread(str(frames[0])).shape[:2]
    out = labeled_dir.parent / "bootstrap.avi"
    writer = cv2.VideoWriter(
        str(out), cv2.VideoWriter_fourcc(*"MJPG"), 10, (width, height)
    )
    for frame in frames:
        writer.write(cv2.imread(str(frame)))
    writer.release()
    return str(out)


def _existing_project(work_dir: Path, name: str) -> Path | None:
    match = sorted(work_dir.glob(f"{name}-*"))
    return match[0] if match else None


def build_project(
    labeled_dir: str,
    name: str,
    work_dir: str = "./dlc",
    canonical: bool = False,
    canonical_target: str = "left",
) -> str:
    """Create a DLC project named `name` from the labels in `labeled_dir`.

    With `canonical=True`, sessions not already facing CANONICAL_TARGET are
    mirrored into that orientation as they are written into the project; the
    originals in `labeled_dir` are left untouched.

    Returns:
        The path to the project's config.yaml.
    """
    labeled_dir, work_dir = Path(labeled_dir), Path(work_dir)
    if _existing_project(work_dir, name):
        raise FileExistsError(
            f"Project '{name}' already exists in {work_dir}; "
            f"delete it or choose another name."
        )

    sessions = _sessions(labeled_dir)
    bootstrap = _bootstrap_video(labeled_dir, sessions[0])
    config_path = deeplabcut.create_new_project(
        name, "dani", [bootstrap], working_directory=str(work_dir), copy_videos=False
    )

    cfg = auxiliaryfunctions.read_config(config_path)
    width, height = FRAME_SIZE
    project = cfg["project_path"]
    cfg["bodyparts"] = BODYPARTS
    cfg["video_sets"] = {
        f"{project}/videos/{s}.mp4": {"crop": f"0, {width}, 0, {height}"}
        for s in sessions
    }
    cfg["pcutoff"] = 0.6
    cfg["default_net_type"] = "resnet_50"
    auxiliaryfunctions.write_config(config_path, cfg)

    project_dir = Path(project)
    for session in sessions:
        src = labeled_dir / session
        dst = project_dir / "labeled-data" / session
        if (
            canonical
            and _orientation(pd.read_hdf(next(src.glob("CollectedData_*.h5"))))
            != canonical_target
        ):
            mirror_session(src, dst, width)
        else:
            _copy_session(src, dst)

    Path(bootstrap).unlink(missing_ok=True)
    return config_path
