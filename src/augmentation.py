"""Training-time augmentations, stacked per experiment and applied on the fly (no saved copies).

Each function below returns one `Augmentation` with its strength parameters. `apply` writes
a stack to a shuffle: it switches off every augmentation DLC enables by default, then turns on
exactly the ones in the stack. "No augmentation" is `apply(config, shuffle, [])`, and DLC's own
defaults are `apply(config, shuffle, DLC_DEFAULTS)`.

Two kinds of augmentation:
- geometric ones (`hflip`, `affine`) are DLC settings, written to the shuffle's
  `pytorch_config.yaml`;
- intensity ones (`gamma`, `brightness_contrast`, `hist_eq`, `clahe`, `motion_blur`,
  `gaussian_noise`) are built here as albumentations transforms. DLC's config rejects keys it
  does not know and has no gamma / brightness / contrast settings, so these are handed to
  DLC's trainer by `train_network` instead. Training a shuffle that has them with
  `deeplabcut.train_network` directly would silently skip them; `check_training_log` catches
  that afterwards.

Every shuffle also gets `augmentations.json` beside its `pytorch_config.yaml`: the stack as
applied, which `train_network` reads and the results registry can record.

Horizontal flip: DLC's `hflip` mirrors the image and the keypoint coordinates (x -> W-1-x) and
keeps every keypoint's name. That is right for our anatomical labels (anterior = tear-duct
side stays anterior after mirroring), so no `symmetries` are set; a symmetry pair would swap
anterior and posterior and teach the model contradictory labels. DLC warns about symmetric
keypoints whenever hflip has no symmetries; for this dataset the warning does not apply.
"""

from __future__ import annotations

import contextlib
import copy
import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import albumentations as A

AUGMENTATIONS_FILE = "augmentations.json"

# DLC's training augmentations; `apply` switches all of them off before applying a stack.
# crop_sampling stays on: it is how DLC samples fixed-size training crops, not an augmentation
# we compare, and turning it off changes batching and memory use.
DLC_AUGMENTATION_OFF = {
    "hflip": None,
    "affine": None,
    "random_bbox_transform": None,
    "hist_eq": False,
    "motion_blur": False,
    "covering": None,
    "elastic_transform": None,
    "grayscale": None,
    "gaussian_noise": None,
}

# Intensity transforms run in this order whatever the stack's order, so two stacks with the
# same members always train the same way: lighting first, then equalization, then blur, noise.
INTENSITY_ORDER = (
    "gamma",
    "brightness_contrast",
    "hist_eq",
    "clahe",
    "motion_blur",
    "gaussian_noise",
)


@dataclass(frozen=True)
class Augmentation:
    """One augmentation and its strength parameters.

    `dlc` holds the settings written to `pytorch_config.yaml` for geometric augmentations;
    intensity augmentations leave it empty and are built from `name` and `params`.
    """

    name: str
    params: dict = field(default_factory=dict)
    dlc: dict = field(default_factory=dict)

    @property
    def is_intensity(self) -> bool:
        return self.name in INTENSITY_ORDER

    def to_record(self) -> dict:
        return {"name": self.name, "params": self.params}


def _check_probability(p: float) -> float:
    if not 0 < p <= 1:
        raise ValueError(f"Probability must be in (0, 1], got {p}.")
    return float(p)


def _check_range(low: float, high: float, what: str) -> tuple[float, float]:
    if not 0 < low <= high:
        raise ValueError(
            f"{what} range must satisfy 0 < low <= high, got ({low}, {high})."
        )
    return float(low), float(high)


# Geometric augmentations: DLC settings.


def hflip(p: float = 0.5) -> Augmentation:
    """Mirror the frame and the keypoint x-coordinates; names are kept (no symmetry swap)."""
    # DLC reads a bare int (e.g. 1) as "use the default 0.5", so p is always written as a float.
    p = _check_probability(p)
    return Augmentation("hflip", {"p": p}, {"hflip": {"p": p}})


def affine(
    rotation: float = 30,
    scaling: tuple[float, float] = (0.5, 1.25),
    translation: int = 0,
    p: float = 0.5,
) -> Augmentation:
    """Randomly rotate (degrees, symmetric), scale and translate (pixels) the frame and keypoints.

    The defaults are DLC's own.
    """
    p = _check_probability(p)
    low, high = _check_range(*scaling, "scaling")
    if rotation < 0 or translation < 0:
        raise ValueError("rotation and translation are magnitudes and must be >= 0.")
    if not isinstance(translation, int):
        raise ValueError(f"translation is in whole pixels, got {translation!r}.")
    settings = {
        "p": p,
        "rotation": rotation,
        "scaling": [low, high],
        "translation": translation,
    }
    return Augmentation("affine", settings, {"affine": dict(settings)})


# Intensity augmentations: albumentations transforms, image only (keypoints unchanged).


def gamma(low: float = 0.5, high: float = 1.6, p: float = 0.5) -> Augmentation:
    """Raise pixel values (scaled to [0, 1]) to a random power in [low, high].

    Default range from `photometric.py` (personal/sebastien): it spans the dataset's dim and
    overexposed sessions without making frames all black or all white.
    """
    low, high = _check_range(low, high, "gamma")
    return Augmentation("gamma", {"low": low, "high": high, "p": _check_probability(p)})


def brightness_contrast(
    brightness: tuple[float, float] = (0.7, 2.2),
    contrast: tuple[float, float] = (0.75, 1.4),
    p: float = 0.5,
) -> Augmentation:
    """Multiply brightness and scale contrast around the mean by random factors in the ranges.

    Default ranges from `photometric.py` (personal/sebastien).
    """
    return Augmentation(
        "brightness_contrast",
        {
            "brightness": list(_check_range(*brightness, "brightness")),
            "contrast": list(_check_range(*contrast, "contrast")),
            "p": _check_probability(p),
        },
    )


def hist_eq(p: float = 0.5) -> Augmentation:
    """Equalize the frame's histogram (what DLC's `hist_eq: true` does, with a choosable p)."""
    return Augmentation("hist_eq", {"p": _check_probability(p)})


def clahe(clip_limit: float = 2.0, tile: int = 8, p: float = 0.5) -> Augmentation:
    """Contrast-limited adaptive histogram equalization, the CLAHE idea as an augmentation.

    The clip limit is drawn from [1, clip_limit] each time; 2.0 and 8x8 tiles are the values
    of the CLAHE preprocessing prototype (personal/adam).
    """
    if clip_limit < 1 or tile < 1:
        raise ValueError("clip_limit must be >= 1 and tile >= 1.")
    return Augmentation(
        "clahe",
        {
            "clip_limit": float(clip_limit),
            "tile": int(tile),
            "p": _check_probability(p),
        },
    )


def motion_blur(max_kernel: int = 7, p: float = 0.5) -> Augmentation:
    """Blur along a random direction with an odd kernel size from 3 to `max_kernel`.

    The defaults are what DLC's `motion_blur: true` uses.
    """
    if max_kernel < 3 or max_kernel % 2 == 0:
        raise ValueError(f"max_kernel must be odd and >= 3, got {max_kernel}.")
    return Augmentation(
        "motion_blur", {"max_kernel": int(max_kernel), "p": _check_probability(p)}
    )


def gaussian_noise(std: float = 12.75, p: float = 0.5) -> Augmentation:
    """Add Gaussian noise with a standard deviation of up to `std` (0-255 pixel units).

    The defaults are what DLC's `gaussian_noise: 12.75` uses.
    """
    if std <= 0:
        raise ValueError(f"std must be > 0, got {std}.")
    return Augmentation(
        "gaussian_noise", {"std": float(std), "p": _check_probability(p)}
    )


# DLC's default training augmentations, for reproducing the earlier baseline runs.
DLC_DEFAULTS = (affine(), motion_blur(), gaussian_noise())

CONSTRUCTORS: dict[str, Callable[..., Augmentation]] = {
    "hflip": hflip,
    "affine": affine,
    "gamma": gamma,
    "brightness_contrast": brightness_contrast,
    "hist_eq": hist_eq,
    "clahe": clahe,
    "motion_blur": motion_blur,
    "gaussian_noise": gaussian_noise,
}


def from_record(record: dict) -> Augmentation:
    """Rebuild an augmentation from its `augmentations.json` entry."""
    params = dict(record["params"])
    if record["name"] == "affine":
        params["scaling"] = tuple(params["scaling"])
    if record["name"] == "brightness_contrast":
        params = {k: tuple(v) if isinstance(v, list) else v for k, v in params.items()}
    return CONSTRUCTORS[record["name"]](**params)


def _intensity_transform(augmentation: Augmentation) -> A.BasicTransform:
    p = augmentation.params
    if augmentation.name == "gamma":
        # albumentations takes gamma in percent: 100 * gamma.
        return A.RandomGamma(gamma_limit=(100 * p["low"], 100 * p["high"]), p=p["p"])
    if augmentation.name == "brightness_contrast":
        return A.ColorJitter(
            brightness=tuple(p["brightness"]),
            contrast=tuple(p["contrast"]),
            saturation=0,
            hue=0,
            p=p["p"],
        )
    if augmentation.name == "hist_eq":
        return A.Equalize(p=p["p"])
    if augmentation.name == "clahe":
        return A.CLAHE(
            clip_limit=(1.0, p["clip_limit"]),
            tile_grid_size=(p["tile"], p["tile"]),
            p=p["p"],
        )
    if augmentation.name == "motion_blur":
        return A.MotionBlur(blur_limit=(3, p["max_kernel"]), p=p["p"])
    if augmentation.name == "gaussian_noise":
        return A.GaussNoise(
            var_limit=(0, p["std"] ** 2), mean=0, per_channel=True, p=p["p"]
        )
    raise ValueError(f"{augmentation.name} is not an intensity augmentation.")


def _check_stack(augmentations: Iterable[Augmentation]) -> list[Augmentation]:
    stack = list(augmentations)
    names = [a.name for a in stack]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise ValueError(f"Augmentations appear more than once: {repeated}.")
    unknown = sorted(set(names) - set(CONSTRUCTORS))
    if unknown:
        raise ValueError(f"Unknown augmentations: {unknown}.")
    return stack


def intensity_transforms(
    augmentations: Iterable[Augmentation],
) -> list[A.BasicTransform]:
    """Build the stack's intensity transforms, in `INTENSITY_ORDER`."""
    by_name = {a.name: a for a in _check_stack(augmentations) if a.is_intensity}
    return [_intensity_transform(by_name[n]) for n in INTENSITY_ORDER if n in by_name]


def configure_train(train: dict, augmentations: Iterable[Augmentation]) -> dict:
    """Return a copy of a `data.train` config with DLC's augmentations set to the stack's."""
    stack = _check_stack(augmentations)
    configured = copy.deepcopy(train)
    configured.update(DLC_AUGMENTATION_OFF)
    for augmentation in stack:
        configured.update(copy.deepcopy(augmentation.dlc))
    return configured


def compose(train: dict, augmentations: Iterable[Augmentation]) -> A.Compose:
    """Build the full training transform: DLC's pipeline for `train`, plus the intensity ones.

    `train` must already be configured for the stack (`configure_train`). The intensity
    transforms go after DLC's geometric and cropping steps and before its normalization, which
    expects uint8 images.
    """
    from deeplabcut.pose_estimation_pytorch.data.transforms import (
        ScaleToUnitRange,
        build_transforms,
    )

    base = build_transforms(train)
    steps = list(base.transforms)
    cut = next(
        (
            i
            for i, t in enumerate(steps)
            if isinstance(t, A.Normalize | ScaleToUnitRange)
        ),
        len(steps),
    )
    steps[cut:cut] = intensity_transforms(augmentations)
    # Same keypoint and bbox handling as DLC's build_transforms.
    return A.Compose(
        steps,
        keypoint_params=A.KeypointParams(
            "xy", remove_invisible=False, label_fields=["class_labels"]
        ),
        bbox_params=A.BboxParams(format="coco", label_fields=["bbox_labels"]),
    )


def preview_transform(augmentations: Iterable[Augmentation]) -> A.Compose:
    """The stack alone on uint8 frames (no DLC cropping or normalization), e.g. for viz."""
    stack = _check_stack(augmentations)
    train = configure_train({"normalize_images": False}, stack)
    return compose(train, stack)


def _shuffle_train_folder(config_path: str | Path, shuffle: int) -> Path:
    from deeplabcut.utils import auxiliaryfunctions

    cfg = auxiliaryfunctions.read_config(str(config_path))
    models = (
        Path(cfg["project_path"])
        / "dlc-models-pytorch"
        / f"iteration-{cfg['iteration']}"
    )
    folders = sorted(models.glob(f"*shuffle{shuffle}"))
    if len(folders) != 1:
        raise FileNotFoundError(
            f"Expected one model folder for shuffle {shuffle} in {models}, found {len(folders)}."
        )
    return folders[0] / "train"


def apply(
    config_path: str | Path, shuffle: int, augmentations: Iterable[Augmentation]
) -> None:
    """Set a shuffle's training augmentations to exactly this stack.

    Rewrites the shuffle's `pytorch_config.yaml` (geometric augmentations; DLC's defaults off)
    and `augmentations.json` (the whole stack). Inference settings are not touched.
    """
    from deeplabcut.pose_estimation_pytorch.config.data import DataTransformationConfig
    from deeplabcut.utils import auxiliaryfunctions

    stack = _check_stack(augmentations)
    folder = _shuffle_train_folder(config_path, shuffle)
    path = folder / "pytorch_config.yaml"
    pytorch_cfg = auxiliaryfunctions.read_plainconfig(str(path))
    train = configure_train(pytorch_cfg["data"]["train"], stack)
    # Fail here rather than when training starts.
    DataTransformationConfig.model_validate(train)
    pytorch_cfg["data"]["train"] = train
    auxiliaryfunctions.write_plainconfig(str(path), pytorch_cfg)
    record = [a.to_record() for a in stack]
    (folder / AUGMENTATIONS_FILE).write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    print(f"Shuffle {shuffle} | augmentations: {[a.name for a in stack] or 'none'}")


def read_stack(config_path: str | Path, shuffle: int) -> list[Augmentation]:
    """Return the stack `apply` wrote for a shuffle."""
    path = _shuffle_train_folder(config_path, shuffle) / AUGMENTATIONS_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: run augmentation.apply on shuffle {shuffle} first."
        )
    return [from_record(r) for r in json.loads(path.read_text(encoding="utf-8"))]


@contextlib.contextmanager
def _intensity_hook(stack: list[Augmentation]) -> Iterator[None]:
    """Give DLC's pose trainer the stack's full transform while the context is open.

    DLC's `train()` accepts a ready-made transform, but its public `train_network` does not
    pass one through; this wraps `train()` for the duration of one call. Detector training
    (top-down models only) keeps DLC's own transform.
    """
    from deeplabcut.pose_estimation_pytorch.apis import training
    from deeplabcut.pose_estimation_pytorch.task import Task

    original = training.train

    def train(*args, **kwargs):
        task = kwargs.get("task")
        if task is not None and task != Task.DETECT and kwargs.get("transform") is None:
            kwargs["transform"] = compose(kwargs["run_config"]["data"]["train"], stack)
        return original(*args, **kwargs)

    training.train = train
    try:
        yield
    finally:
        training.train = original


def train_network(
    config_path: str | Path, shuffle: int, trainingsetindex: int = 0, **kwargs
) -> None:
    """Train a shuffle with its applied stack, intensity augmentations included.

    Takes the same keyword arguments as `deeplabcut.train_network`.
    """
    import deeplabcut

    stack = read_stack(config_path, shuffle)
    with _intensity_hook(stack):
        deeplabcut.train_network(
            str(config_path),
            shuffle=shuffle,
            trainingsetindex=trainingsetindex,
            **kwargs,
        )


def check_training_log(config_path: str | Path, shuffle: int) -> None:
    """Raise if the shuffle's training log does not show every intensity transform of its stack.

    DLC writes the training transform to `train.txt`, so this catches a shuffle that was trained
    without `train_network` (its intensity augmentations silently skipped).
    """
    folder = _shuffle_train_folder(config_path, shuffle)
    log = (folder / "train.txt").read_text(encoding="utf-8")
    # The transform is logged over several lines, between "Training:" and "Validation:".
    start = log.rfind("Training:")
    if start == -1:
        raise ValueError(f"No training transform found in {folder / 'train.txt'}.")
    end = log.find("Validation:", start)
    logged = log[start : end if end != -1 else None]
    expected = [
        type(t).__name__ for t in intensity_transforms(read_stack(config_path, shuffle))
    ]
    missing = [name for name in expected if name not in logged]
    if missing:
        raise ValueError(
            f"Shuffle {shuffle} was trained without {missing}; train it with "
            "augmentation.train_network."
        )
