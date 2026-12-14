"""Leave-one-session-out folds, with a validation split used only to select the snapshot.

Each fold holds out one session as its test set. Its validation frames come from the other
sessions only. When a fold becomes a DLC shuffle (`create_shuffle`), the validation frames
are what DLC calls the shuffle's "test" set: DLC scores that set during training and keeps
`snapshot-best-<epoch>` by its mAP, so the snapshot is chosen without looking at the held-out
session. The held-out session is not in the shuffle at all; it is scored once, afterwards.

Indices are row numbers into the frame table DLC builds by merging the project's labeled
data (`merged_frames`), because that is what DLC's `trainIndices` / `testIndices` refer to.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

# 110535 and 171101 are the only sessions whose combination of eye side, eye size and pupil
# polarity no other session has (`unseen_condition_sessions` on personal/sebastien), and the
# two where the baseline breaks. 135059 is a clean left-facing control. 115300 adds a clean
# right-facing, bright-pupil session, so two folds face each way.
HELD_OUT_SESSIONS = ("110535", "171101", "135059", "115300")
VAL_FRACTION = 0.15
SEED = 0
FOLD_FILE = "fold.json"


class Fold(NamedTuple):
    """Row indices of one fold; unpacks as `train, val, test = fold`."""

    train: list[int]
    val: list[int]
    test: list[int]


def frame_sessions(frames: pd.DataFrame) -> list[str]:
    """Return the session of each row, in row order.

    Accepts DLC's merged table, indexed ("labeled-data", session, image), and the
    (session, image) tables of `src.data`.
    """
    sessions = []
    for idx in frames.index:
        if not isinstance(idx, tuple) or len(idx) < 2:
            raise ValueError(
                f"Expected a (..., session, image) row index, got {idx!r}; "
                "pass the table from merged_frames()."
            )
        sessions.append(str(idx[-2]))
    return sessions


def _validation_rows(
    sessions: list[str],
    labeled: np.ndarray,
    train_sessions: Iterable[str],
    val_fraction: float,
    seed: int,
) -> list[int]:
    """Pick `val_fraction` of each training session's labeled frames.

    Every frame gets one random key from `seed`, and each session contributes its
    lowest-key frames. A frame is therefore either validation in every fold that trains
    on its session or in none, which keeps the folds comparable.
    """
    keys = np.random.default_rng(seed).random(len(sessions))
    rows = []
    for session in sorted(set(train_sessions)):
        candidates = [i for i, s in enumerate(sessions) if s == session and labeled[i]]
        if not candidates:
            continue
        count = max(1, round(val_fraction * len(candidates)))
        rows += sorted(candidates, key=lambda i: keys[i])[:count]
    return sorted(rows)


def loso(
    frames: pd.DataFrame,
    held_out_sessions: Iterable[str] = HELD_OUT_SESSIONS,
    val_fraction: float = VAL_FRACTION,
    seed: int = SEED,
) -> dict[str, Fold]:
    """Build one fold per held-out session.

    Args:
        frames: the merged frame table (`merged_frames`); only its row order, row index and
            which rows have any label are used.
        held_out_sessions: one fold is built for each.
        val_fraction: share of each training session's labeled frames kept for validation.
        seed: fixes which frames are validation.

    Returns:
        {held-out session: Fold}, where test is exactly that session's rows, val is drawn
        only from the other sessions, and train is everything else.
    """
    if not 0 < val_fraction < 0.5:
        raise ValueError(f"val_fraction must be in (0, 0.5), got {val_fraction}.")
    held_out = [str(s) for s in held_out_sessions]
    if len(set(held_out)) != len(held_out):
        raise ValueError(f"Held-out sessions repeat: {held_out}.")

    sessions = frame_sessions(frames)
    missing = sorted(set(held_out) - set(sessions))
    if missing:
        raise ValueError(
            f"Held-out sessions {missing} are not in the table; it has {sorted(set(sessions))}."
        )
    labeled = frames.notna().any(axis=1).to_numpy()

    folds = {}
    for test_session in held_out:
        test = [i for i, s in enumerate(sessions) if s == test_session]
        train_sessions = set(sessions) - {test_session}
        val = _validation_rows(sessions, labeled, train_sessions, val_fraction, seed)
        val_set = set(val)
        train = [
            i for i, s in enumerate(sessions) if s != test_session and i not in val_set
        ]
        fold = Fold(train, val, test)
        check_fold(fold, sessions, test_session)
        folds[test_session] = fold
    return folds


def all_sessions_fold(
    frames: pd.DataFrame, val_fraction: float = VAL_FRACTION, seed: int = SEED
) -> Fold:
    """The final model's split: every session trains, nothing is held out.

    Validation is the same frames the LOSO folds use (same `seed`), still only to pick the
    snapshot. `test` is empty.
    """
    sessions = frame_sessions(frames)
    labeled = frames.notna().any(axis=1).to_numpy()
    val = _validation_rows(sessions, labeled, sessions, val_fraction, seed)
    val_set = set(val)
    train = [i for i in range(len(sessions)) if i not in val_set]
    return Fold(train, val, [])


def check_fold(fold: Fold, sessions: list[str], test_session: str) -> None:
    """Raise if the fold leaks the held-out session or does not cover every row once."""
    train, val, test = (set(part) for part in fold)
    if train & val or train & test or val & test:
        raise ValueError(f"Fold {test_session}: train, val and test overlap.")
    if train | val | test != set(range(len(sessions))):
        raise ValueError(f"Fold {test_session}: rows are missing from the fold.")
    if {sessions[i] for i in test} != {test_session}:
        raise ValueError(f"Fold {test_session}: test is not exactly that session.")
    if test_session in {sessions[i] for i in train | val}:
        raise ValueError(
            f"Fold {test_session}: held-out frames leak into train or val."
        )
    if not val:
        raise ValueError(f"Fold {test_session}: empty validation set.")


def describe_folds(frames: pd.DataFrame, folds: Mapping[str, Fold]) -> pd.DataFrame:
    """Frame counts per fold and part, with the sessions each part draws from."""
    sessions = frame_sessions(frames)
    rows = {}
    for test_session, fold in folds.items():
        row = {}
        for part, indices in fold._asdict().items():
            row[f"{part}_frames"] = len(indices)
            row[f"{part}_sessions"] = len({sessions[i] for i in indices})
        rows[test_session] = row
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "held_out"
    return table


def print_folds(frames: pd.DataFrame, folds: Mapping[str, Fold]) -> None:
    """Print each fold's counts and per-session validation frames, to check before training."""
    print(describe_folds(frames, folds).to_string())
    sessions = frame_sessions(frames)
    for test_session, fold in folds.items():
        per_session = pd.Series([sessions[i] for i in fold.val]).value_counts()
        print(
            f"held out {test_session} | val frames per session: "
            + ", ".join(f"{s}: {n}" for s, n in per_session.sort_index().items())
        )


def merged_frames(config_path: str | Path) -> pd.DataFrame:
    """Return the project's labels merged in DLC's own row order.

    DLC stores a shuffle's split as row numbers into this merge. The merge is written to a
    temporary folder, so nothing in the project changes.
    """
    from deeplabcut.generate_training_dataset.trainingsetmanipulation import (
        merge_annotateddatasets,
    )
    from deeplabcut.utils import auxiliaryfunctions

    cfg = auxiliaryfunctions.read_config(str(config_path))
    with tempfile.TemporaryDirectory() as tmp:
        merged = merge_annotateddatasets(cfg, Path(tmp))
    if merged is None:
        raise FileNotFoundError(f"No labeled data found for {config_path}.")
    return merged


def _shuffle_folders(config_path: str | Path, shuffle: int) -> list[Path]:
    from deeplabcut.utils import auxiliaryfunctions

    cfg = auxiliaryfunctions.read_config(str(config_path))
    models = (
        Path(cfg["project_path"])
        / "dlc-models-pytorch"
        / f"iteration-{cfg['iteration']}"
    )
    return sorted(models.glob(f"*shuffle{shuffle}"))


def create_shuffle(
    config_path: str | Path,
    shuffle: int,
    fold: Fold,
    test_session: str | None,
    net_type: str = "resnet_50",
) -> int:
    """Create a DLC shuffle for one fold: DLC trains on `train` and scores `val`.

    The held-out frames are left out of the shuffle. `test_session` is None only for the
    final model (`all_sessions_fold`), which holds nothing out. The fold is also written to
    `fold.json` in the shuffle's model folder, so later steps read the exact rows used.

    Returns:
        The shuffle's `trainingsetindex`, as DLC's train/evaluate functions expect it.
    """
    import deeplabcut
    from deeplabcut.utils import auxiliaryfunctions

    if _shuffle_folders(config_path, shuffle):
        raise FileExistsError(
            f"Shuffle {shuffle} already exists; pick another number or delete it on purpose."
        )
    frames = merged_frames(config_path)
    if test_session is not None:
        check_fold(fold, frame_sessions(frames), test_session)
    elif fold.test:
        raise ValueError("A fold with test frames needs its test_session.")

    # DLC names the shuffle after its train fraction and needs that fraction in config.yaml.
    fraction = round(len(fold.train) / (len(fold.train) + len(fold.val)), 2)
    cfg = auxiliaryfunctions.read_config(str(config_path))
    if fraction not in cfg["TrainingFraction"]:
        cfg["TrainingFraction"] = [*cfg["TrainingFraction"], fraction]
        auxiliaryfunctions.write_config(str(config_path), cfg)

    deeplabcut.create_training_dataset(
        str(config_path),
        Shuffles=[shuffle],
        trainIndices=[fold.train],
        testIndices=[fold.val],
        net_type=net_type,
        userfeedback=False,
    )
    (folder,) = _shuffle_folders(config_path, shuffle)
    images = [str(Path(*map(str, frames.index[i]))) for i in fold.test]
    record = {
        "held_out": test_session,
        "shuffle": shuffle,
        "train_fraction": fraction,
        "train": fold.train,
        "val": fold.val,
        "test": fold.test,
        "test_images": images,
    }
    (folder / FOLD_FILE).write_text(json.dumps(record, indent=2), encoding="utf-8")
    return auxiliaryfunctions.read_config(str(config_path))["TrainingFraction"].index(
        fraction
    )


def read_fold(config_path: str | Path, shuffle: int) -> dict:
    """Return the fold record `create_shuffle` wrote for a shuffle."""
    folders = _shuffle_folders(config_path, shuffle)
    if len(folders) != 1:
        raise FileNotFoundError(
            f"Expected one model folder for shuffle {shuffle}, found {len(folders)}."
        )
    return json.loads((folders[0] / FOLD_FILE).read_text(encoding="utf-8"))
