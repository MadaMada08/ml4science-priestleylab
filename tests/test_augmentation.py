from __future__ import annotations

import itertools
import json
from pathlib import Path

import albumentations as A
import numpy as np
import pytest

from src import augmentation as aug
from tests.conftest import BODYPARTS, HEIGHT, WIDTH

INTENSITY = [
    aug.gamma(),
    aug.brightness_contrast(),
    aug.hist_eq(),
    aug.clahe(),
    aug.motion_blur(),
    aug.gaussian_noise(),
]


def marker_frame(
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """A dark frame with one bright pixel per keypoint, each in its own column."""
    image = np.full((HEIGHT, WIDTH, 3), 20, np.uint8)
    xs = rng.choice(np.arange(2, WIDTH - 2), size=len(BODYPARTS), replace=False)
    ys = rng.integers(2, HEIGHT - 2, size=len(BODYPARTS))
    keypoints = [(float(x), float(y)) for x, y in zip(xs, ys, strict=True)]
    for x, y in keypoints:
        image[int(y), int(x)] = 255
    return image, keypoints


def run(transform: A.Compose, image: np.ndarray, keypoints: list) -> dict:
    return transform(
        image=image,
        keypoints=keypoints,
        class_labels=BODYPARTS,
        bboxes=[],
        bbox_labels=[],
    )


def shuffle_with_default_config(dlc_project: Path, shuffle: int = 1) -> None:
    """Create a plain DLC shuffle (DLC's default augmentations in its pytorch_config)."""
    import deeplabcut

    deeplabcut.create_training_dataset(
        str(dlc_project), Shuffles=[shuffle], net_type="resnet_50", userfeedback=False
    )


def pytorch_config(dlc_project: Path, shuffle: int = 1) -> dict:
    from deeplabcut.utils import auxiliaryfunctions

    path = aug._shuffle_train_folder(dlc_project, shuffle) / "pytorch_config.yaml"
    return auxiliaryfunctions.read_plainconfig(str(path))


# The flip spike: mirrored coordinates, names kept, no symmetric swap.


def test_hflip_moves_each_keypoint_with_its_pixel_and_keeps_its_name():
    rng = np.random.default_rng(0)
    transform = aug.preview_transform([aug.hflip(p=1.0)])
    for _ in range(20):
        image, keypoints = marker_frame(rng)
        out = run(transform, image, keypoints)
        assert out["class_labels"] == BODYPARTS
        for (x, y), (fx, fy) in zip(keypoints, out["keypoints"], strict=True):
            assert (fx, fy) == (WIDTH - 1 - x, y)
            assert out["image"][int(fy), int(fx)].tolist() == [255, 255, 255]


def test_hflip_is_plain_flip_without_symmetries(dlc_project):
    from deeplabcut.pose_estimation_pytorch.data.transforms import HFlip

    shuffle_with_default_config(dlc_project)
    aug.apply(dlc_project, 1, [aug.hflip()])
    train = pytorch_config(dlc_project)["data"]["train"]
    assert train["hflip"] == {"p": 0.5}
    steps = aug.compose(train, []).transforms
    flips = [t for t in steps if isinstance(t, A.HorizontalFlip)]
    assert len(flips) == 1 and not isinstance(flips[0], HFlip)


def test_hflip_probability_is_written_as_float():
    # DLC would read an int as "use 0.5".
    assert isinstance(aug.hflip(1).dlc["hflip"]["p"], float)


# Intensity augmentations change pixels only.


@pytest.mark.parametrize("augmentation", INTENSITY, ids=lambda a: a.name)
def test_intensity_augmentation_keeps_keypoints_and_changes_pixels(augmentation):
    rng = np.random.default_rng(1)
    forced = aug.from_record(
        {**augmentation.to_record(), "params": {**augmentation.params, "p": 1.0}}
    )
    transform = aug.preview_transform([forced])
    image, keypoints = marker_frame(rng)
    # Some structure, so equalization and blur have something to act on.
    image[:, : WIDTH // 2] = 60
    image[[int(y) for _, y in keypoints], [int(x) for x, _ in keypoints]] = 255
    changed = False
    for _ in range(5):
        out = run(transform, image, keypoints)
        assert out["keypoints"] == keypoints
        assert out["image"].dtype == np.uint8 and out["image"].shape == image.shape
        changed |= not np.array_equal(out["image"], image)
    assert changed


def test_intensity_order_does_not_depend_on_stack_order():
    expected = [type(t) for t in aug.intensity_transforms(INTENSITY)]
    assert expected == [
        A.RandomGamma,
        A.ColorJitter,
        A.Equalize,
        A.CLAHE,
        A.MotionBlur,
        A.GaussNoise,
    ]
    for order in itertools.islice(itertools.permutations(INTENSITY), 30):
        assert [type(t) for t in aug.intensity_transforms(order)] == expected


def test_intensity_transforms_run_before_normalization():
    train = aug.configure_train(
        {
            "normalize_images": True,
            "crop_sampling": {
                "width": 32,
                "height": 32,
                "max_shift": 0.1,
                "method": "uniform",
            },
        },
        [aug.hflip(), aug.gamma()],
    )
    names = [
        type(t).__name__
        for t in aug.compose(train, [aug.hflip(), aug.gamma()]).transforms
    ]
    assert names.index("RandomGamma") > names.index("KeypointAwareCrop")
    assert names.index("RandomGamma") < names.index("Normalize")


def test_strengths_reach_the_transforms():
    gamma, jitter, clahe, blur, noise = aug.intensity_transforms(
        [
            aug.gamma(0.8, 1.2, p=0.3),
            aug.brightness_contrast((0.9, 1.1), (0.8, 1.3)),
            aug.clahe(3.0, 4),
            aug.motion_blur(9),
            aug.gaussian_noise(5.0),
        ]
    )
    assert gamma.gamma_limit == (80, 120) and gamma.p == 0.3
    assert jitter.brightness == (0.9, 1.1) and jitter.contrast == (0.8, 1.3)
    assert list(jitter.saturation) == [1, 1] and list(jitter.hue) == [0, 0]
    assert clahe.clip_limit == (1.0, 3.0) and clahe.tile_grid_size == (4, 4)
    assert blur.blur_limit == (3, 9)
    assert noise.var_limit == (0, 25.0)


@pytest.mark.parametrize(
    "make",
    [
        lambda: aug.hflip(0),
        lambda: aug.hflip(1.5),
        lambda: aug.gamma(1.5, 0.5),
        lambda: aug.brightness_contrast((0, 1)),
        lambda: aug.affine(scaling=(1.2, 0.8)),
        lambda: aug.motion_blur(4),
        lambda: aug.gaussian_noise(0),
        lambda: aug.clahe(0.5),
    ],
)
def test_bad_strengths_are_rejected(make):
    with pytest.raises(ValueError):
        make()


def test_repeated_augmentations_are_rejected():
    with pytest.raises(ValueError, match="more than once"):
        aug.configure_train({}, [aug.hflip(), aug.hflip(0.3)])


def test_records_round_trip():
    stack = [aug.hflip(0.3), aug.affine(10, (0.9, 1.1), 5, 0.4), *INTENSITY]
    records = json.loads(json.dumps([a.to_record() for a in stack]))
    assert [aug.from_record(r) for r in records] == stack


# Writing a stack to a DLC shuffle.


def test_apply_switches_off_dlc_defaults_and_sets_the_stack(dlc_project):
    shuffle_with_default_config(dlc_project)
    before = pytorch_config(dlc_project)
    assert (
        before["data"]["train"]["affine"] is not None
    )  # DLC's defaults are on to start with

    aug.apply(dlc_project, 1, [])
    train = pytorch_config(dlc_project)["data"]["train"]
    for key, off in aug.DLC_AUGMENTATION_OFF.items():
        assert train[key] == off
    assert train["crop_sampling"] == before["data"]["train"]["crop_sampling"]
    assert (
        pytorch_config(dlc_project)["data"]["inference"] == before["data"]["inference"]
    )
    assert aug.read_stack(dlc_project, 1) == []

    stack = [aug.hflip(), aug.affine(rotation=15), aug.gamma(), aug.clahe()]
    aug.apply(dlc_project, 1, stack)
    train = pytorch_config(dlc_project)["data"]["train"]
    assert train["hflip"] == {"p": 0.5}
    assert train["affine"]["rotation"] == 15
    assert train["hist_eq"] is False and train["motion_blur"] is False
    assert aug.read_stack(dlc_project, 1) == stack


def test_apply_replaces_rather_than_adds(dlc_project):
    shuffle_with_default_config(dlc_project)
    aug.apply(dlc_project, 1, [aug.hflip(), aug.gamma()])
    aug.apply(dlc_project, 1, [aug.affine()])
    train = pytorch_config(dlc_project)["data"]["train"]
    assert train["hflip"] is None
    assert aug.read_stack(dlc_project, 1) == [aug.affine()]


def test_dlc_defaults_reproduce_dlcs_own_training_transform(dlc_project):
    from deeplabcut.pose_estimation_pytorch.data.transforms import build_transforms

    shuffle_with_default_config(dlc_project)
    dlc_train = pytorch_config(dlc_project)["data"]["train"]
    aug.apply(dlc_project, 1, aug.DLC_DEFAULTS)
    ours = aug.compose(pytorch_config(dlc_project)["data"]["train"], aug.DLC_DEFAULTS)
    assert repr(ours) == repr(build_transforms(dlc_train))


def test_dlc_rejects_unknown_config_keys():
    # Why intensity augmentations cannot live in pytorch_config.yaml.
    from deeplabcut.pose_estimation_pytorch.config.data import DataTransformationConfig
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        DataTransformationConfig.model_validate({"gamma": {"p": 0.5}})


def test_read_stack_needs_apply(dlc_project):
    shuffle_with_default_config(dlc_project)
    with pytest.raises(FileNotFoundError, match="apply"):
        aug.read_stack(dlc_project, 1)


# Training: a configured shuffle trains, and the intensity transforms reach the trainer.


def _make_tiny(dlc_project: Path, shuffle: int, epochs: int = 1) -> Path:
    """Shrink training to run on a CPU, and return a random-weight snapshot to start from.

    DLC downloads ImageNet weights unless training starts from a snapshot, and the download
    is not reachable from every machine; a random start keeps the test offline.
    """
    import torch
    from deeplabcut.pose_estimation_pytorch.models import PoseModel
    from deeplabcut.utils import auxiliaryfunctions

    folder = aug._shuffle_train_folder(dlc_project, shuffle)
    path = folder / "pytorch_config.yaml"
    cfg = auxiliaryfunctions.read_plainconfig(str(path))
    cfg["train_settings"]["epochs"] = epochs
    cfg["train_settings"]["batch_size"] = 4
    cfg["runner"]["eval_interval"] = 1
    cfg["data"]["train"]["crop_sampling"].update(width=64, height=64)
    auxiliaryfunctions.write_plainconfig(str(path), cfg)
    start = folder.parent / "random-start.pt"
    model = PoseModel.build(cfg["model"], pretrained_backbone=False)
    torch.save({"model": model.state_dict()}, start)
    return start


def test_configured_shuffle_trains_with_its_intensity_augmentations(dlc_project):
    shuffle_with_default_config(dlc_project)
    stack = [aug.hflip(), aug.affine(), *INTENSITY]
    aug.apply(dlc_project, 1, stack)
    start = _make_tiny(dlc_project, 1)
    aug.train_network(dlc_project, 1, device="cpu", snapshot_path=start)

    folder = aug._shuffle_train_folder(dlc_project, 1)
    assert list(folder.glob("snapshot-*.pt"))
    aug.check_training_log(dlc_project, 1)
    log = (folder / "train.txt").read_text()
    assert "HorizontalFlip" in log and "Affine" in log


def test_training_without_the_hook_is_caught(dlc_project):
    import deeplabcut

    shuffle_with_default_config(dlc_project)
    aug.apply(dlc_project, 1, [aug.gamma()])
    start = _make_tiny(dlc_project, 1)
    deeplabcut.train_network(
        str(dlc_project), shuffle=1, device="cpu", snapshot_path=start
    )
    with pytest.raises(ValueError, match="RandomGamma"):
        aug.check_training_log(dlc_project, 1)


def test_hook_restores_dlc_and_leaves_detectors_alone(dlc_project):
    from deeplabcut.pose_estimation_pytorch.apis import training
    from deeplabcut.pose_estimation_pytorch.task import Task

    original = training.train
    seen = []

    def stand_in(**kwargs):
        seen.append(kwargs)

    training.train = stand_in
    try:
        run_config = {"data": {"train": {"normalize_images": True}}}
        with aug._intensity_hook([aug.gamma()]):
            training.train(task=Task.DETECT, run_config=run_config)
            training.train(task=Task.BOTTOM_UP, run_config=run_config)
        assert training.train is stand_in
        assert "transform" not in seen[0]
        assert "RandomGamma" in repr(seen[1]["transform"])
    finally:
        training.train = original
