from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import splits
from tests.conftest import FRAMES_PER_SESSION, SESSIONS, UNLABELED_PER_SESSION


def frame_table(
    sessions=SESSIONS, frames=FRAMES_PER_SESSION, unlabeled=UNLABELED_PER_SESSION
):
    """A merged-table stand-in: DLC's row index and NaN rows for unlabeled frames."""
    index = pd.MultiIndex.from_tuples(
        [
            ("labeled-data", s, f"img{f:03d}.png")
            for s in sessions
            for f in range(frames)
        ]
    )
    values = np.ones((len(index), 2))
    for i, (_, _, image) in enumerate(index):
        if int(image[3:6]) < unlabeled:
            values[i] = np.nan
    return pd.DataFrame(values, index=index, columns=["x", "y"])


def test_folds_hold_out_exactly_one_session():
    frames = frame_table()
    sessions = splits.frame_sessions(frames)
    folds = splits.loso(frames)
    assert list(folds) == list(splits.HELD_OUT_SESSIONS)
    for held_out, (train, val, test) in folds.items():
        assert {sessions[i] for i in test} == {held_out}
        assert len(test) == FRAMES_PER_SESSION
        assert held_out not in {sessions[i] for i in train + val}
        assert sorted(train + val + test) == list(range(len(frames)))


def test_validation_comes_from_every_training_session_and_only_labeled_frames():
    frames = frame_table()
    sessions = splits.frame_sessions(frames)
    labeled = frames.notna().any(axis=1).to_numpy()
    for held_out, fold in splits.loso(frames).items():
        per_session = pd.Series([sessions[i] for i in fold.val]).value_counts()
        assert set(per_session.index) == set(SESSIONS) - {held_out}
        expected = round(
            splits.VAL_FRACTION * (FRAMES_PER_SESSION - UNLABELED_PER_SESSION)
        )
        assert (per_session == expected).all()
        assert labeled[fold.val].all()


def test_a_frame_is_validation_in_every_fold_or_in_none():
    frames = frame_table()
    sessions = splits.frame_sessions(frames)
    folds = splits.loso(frames)
    for row in range(len(frames)):
        roles = {
            "val" if row in fold.val else "train"
            for held_out, fold in folds.items()
            if sessions[row] != held_out
        }
        assert len(roles) == 1


def test_split_is_reproducible_and_seed_dependent():
    frames = frame_table()
    assert splits.loso(frames, seed=3) == splits.loso(frames, seed=3)
    assert splits.loso(frames, seed=3) != splits.loso(frames, seed=4)


def test_every_session_gets_a_validation_frame_even_when_small():
    frames = frame_table(frames=4, unlabeled=0)
    fold = splits.loso(frames, held_out_sessions=["094124"], val_fraction=0.1)["094124"]
    sessions = splits.frame_sessions(frames)
    assert {sessions[i] for i in fold.val} == set(SESSIONS) - {"094124"}


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"held_out_sessions": ["999999"]}, "not in the table"),
        ({"held_out_sessions": ["094124", "094124"]}, "repeat"),
        ({"val_fraction": 0.0}, "val_fraction"),
        ({"val_fraction": 0.5}, "val_fraction"),
    ],
)
def test_bad_arguments_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        splits.loso(frame_table(), **kwargs)


def test_check_fold_catches_leaks():
    frames = frame_table()
    sessions = splits.frame_sessions(frames)
    train, val, test = splits.loso(frames)["110535"]
    with pytest.raises(ValueError, match="overlap"):
        splits.check_fold(splits.Fold(train + test[:1], val, test), sessions, "110535")
    with pytest.raises(ValueError, match="missing"):
        splits.check_fold(splits.Fold(train, val, test[1:]), sessions, "110535")
    with pytest.raises(ValueError, match="exactly that session"):
        splits.check_fold(
            splits.Fold(train[1:], val, test + train[:1]), sessions, "110535"
        )
    with pytest.raises(ValueError, match="empty validation"):
        splits.check_fold(splits.Fold(train + val, [], test), sessions, "110535")


def test_frame_sessions_rejects_flat_index():
    with pytest.raises(ValueError, match="session, image"):
        splits.frame_sessions(
            pd.DataFrame({"x": [1.0]}, index=["labeled-data/a/img.png"])
        )


def test_describe_and_print(capsys):
    frames = frame_table()
    folds = splits.loso(frames)
    table = splits.describe_folds(frames, folds)
    assert (table["test_frames"] == FRAMES_PER_SESSION).all()
    assert (table["test_sessions"] == 1).all()
    assert (table["val_sessions"] == len(SESSIONS) - 1).all()
    assert (table.sum(axis=1, numeric_only=True) > 0).all()
    total = table[["train_frames", "val_frames", "test_frames"]].sum(axis=1)
    assert (total == len(frames)).all()
    splits.print_folds(frames, folds)
    assert "held out 110535" in capsys.readouterr().out


# DLC integration: the fold must reach DLC unchanged, with val as DLC's test set.


def _documentation(config_path: Path, shuffle: int):
    from deeplabcut.utils import auxiliaryfunctions

    cfg = auxiliaryfunctions.read_config(str(config_path))
    folder = Path(cfg["project_path"]) / auxiliaryfunctions.get_training_set_folder(cfg)
    (path,) = folder.glob(f"Documentation_data-*shuffle{shuffle}.pickle")
    with open(path, "rb") as f:
        _, train, test, _ = pickle.load(f)
    return sorted(map(int, train)), sorted(map(int, test))


def test_merged_frames_matches_dlc_merge_order(dlc_project):
    frames = splits.merged_frames(dlc_project)
    sessions = splits.frame_sessions(frames)
    assert len(frames) == len(SESSIONS) * FRAMES_PER_SESSION
    assert sessions == sorted(sessions)
    assert frames.notna().any(axis=1).sum() == len(SESSIONS) * (
        FRAMES_PER_SESSION - UNLABELED_PER_SESSION
    )


def test_create_shuffle_gives_dlc_the_validation_set_as_test(dlc_project):
    frames = splits.merged_frames(dlc_project)
    folds = splits.loso(frames)
    for shuffle, (held_out, fold) in enumerate(folds.items(), start=1):
        index = splits.create_shuffle(dlc_project, shuffle, fold, held_out)
        dlc_train, dlc_test = _documentation(dlc_project, shuffle)
        assert dlc_train == fold.train
        assert dlc_test == fold.val
        assert not set(fold.test) & set(dlc_train + dlc_test)

        record = splits.read_fold(dlc_project, shuffle)
        assert record["held_out"] == held_out and record["test"] == fold.test
        assert all(Path(p).parts[1] == held_out for p in record["test_images"])
        project = Path(dlc_project).parent
        assert all((project / p).exists() for p in record["test_images"])

        from deeplabcut.utils import auxiliaryfunctions

        fractions = auxiliaryfunctions.read_config(str(dlc_project))["TrainingFraction"]
        assert fractions[index] == record["train_fraction"]


def test_create_shuffle_refuses_to_overwrite(dlc_project):
    frames = splits.merged_frames(dlc_project)
    held_out, fold = next(iter(splits.loso(frames).items()))
    splits.create_shuffle(dlc_project, 1, fold, held_out)
    with pytest.raises(FileExistsError):
        splits.create_shuffle(dlc_project, 1, fold, held_out)


def test_create_shuffle_rejects_a_leaking_fold(dlc_project):
    frames = splits.merged_frames(dlc_project)
    train, val, test = splits.loso(frames)["110535"]
    with pytest.raises(ValueError):
        splits.create_shuffle(
            dlc_project, 1, splits.Fold(train + test, val, []), "110535"
        )


def test_fold_record_is_json(dlc_project):
    frames = splits.merged_frames(dlc_project)
    held_out, fold = next(iter(splits.loso(frames).items()))
    splits.create_shuffle(dlc_project, 7, fold, held_out)
    (folder,) = splits._shuffle_folders(dlc_project, 7)
    assert json.loads((folder / splits.FOLD_FILE).read_text())["shuffle"] == 7


def test_final_fold_trains_on_every_session_with_the_folds_validation():
    frames = frame_table()
    train, val, test = splits.all_sessions_fold(frames)
    assert test == []
    assert sorted(train + val) == list(range(len(frames)))
    # A frame that is validation in the LOSO folds is validation here too.
    for fold in splits.loso(frames).values():
        assert set(fold.val) <= set(val)


def test_create_shuffle_takes_the_final_fold(dlc_project):
    frames = splits.merged_frames(dlc_project)
    fold = splits.all_sessions_fold(frames)
    splits.create_shuffle(dlc_project, 1, fold, None)
    dlc_train, dlc_test = _documentation(dlc_project, 1)
    assert dlc_train == fold.train and dlc_test == fold.val
    assert splits.read_fold(dlc_project, 1)["held_out"] is None
    with pytest.raises(ValueError, match="test_session"):
        splits.create_shuffle(dlc_project, 2, splits.Fold([0], [1], [2]), None)
