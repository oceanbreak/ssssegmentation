from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from sonar_segmentation.datasets.geometry import SOIL_IGNORE_INDEX


PROBABILITY = 0.5
DEFAULT_BRIGHTNESS_MAX_DELTA = 20
SCALE_RANGE = (0.9, 1.1)


def augmentation_config(brightness_max_delta: int) -> dict:
    delta = brightness_max_delta / 255
    return {
        "brightness": {"probability": PROBABILITY, "delta_range": [-delta, delta]},
        "horizontal_flip": {"probability": PROBABILITY},
        "vertical_scale": {"probability": PROBABILITY, "scale_range": list(SCALE_RANGE)},
    }


@dataclass(frozen=True)
class Augmentation:
    vertical_scale: float | None = None
    horizontal_flip: bool = False
    brightness_delta: float | None = None


def sample_augmentation(
    generator: torch.Generator, brightness_max_delta: int = DEFAULT_BRIGHTNESS_MAX_DELTA
) -> Augmentation:
    samples = torch.rand(5, generator=generator).tolist()
    scale = SCALE_RANGE[0] + samples[1] * (SCALE_RANGE[1] - SCALE_RANGE[0])
    delta = (2 * samples[4] - 1) * (brightness_max_delta / 255)
    return Augmentation(
        vertical_scale=scale if samples[0] < PROBABILITY else None,
        horizontal_flip=samples[2] < PROBABILITY,
        brightness_delta=delta if samples[3] < PROBABILITY else None,
    )


def apply_augmentation(image, target, params: Augmentation, *, categorical_hints=False):
    height, width = target.shape
    top = bottom = 0
    if params.vertical_scale is not None:
        scaled_height = max(1, round(height * params.vertical_scale))
        size = (scaled_height, width)
        continuous = image[:1] if categorical_hints else image
        scaled = F.interpolate(continuous.unsqueeze(0), size=size, mode="bilinear", align_corners=False)[0]
        if categorical_hints:
            hints = F.interpolate(image[None, 1:], size=size, mode="nearest-exact")[0]
            scaled = torch.cat((scaled, hints))
        image = scaled
        # Nearest-exact samples the same pixel-center grid as bilinear interpolation.
        target = F.interpolate(target[None, None].float(), size=size, mode="nearest-exact")[0, 0].to(target.dtype)
        if scaled_height > height:
            start = (scaled_height - height) // 2
            image, target = image[:, start : start + height], target[start : start + height]
        elif scaled_height < height:
            top = (height - scaled_height) // 2
            bottom = height - scaled_height - top
            image = F.pad(image, (0, 0, top, bottom))
            target = F.pad(target, (0, 0, top, bottom), value=SOIL_IGNORE_INDEX)

    if params.horizontal_flip:
        image, target = image.flip(-1), target.flip(-1)
    if params.brightness_delta is not None:
        image = image.clone()
        # The remaining channels and synthetic padding retain their values.
        intensity = image[0, top : height - bottom]
        intensity.add_(params.brightness_delta).clamp_(0, 1)
    return image, target


class AugmentedDataset(Dataset):
    """Apply a fresh seeded transform on each access to a training patch."""

    def __init__(self, dataset, seed: int, brightness_max_delta: int = DEFAULT_BRIGHTNESS_MAX_DELTA):
        self.dataset = dataset
        self.categorical_hints = getattr(dataset, "mode", None) == "camera_hint"
        self.brightness_max_delta = brightness_max_delta
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, target = self.dataset[index]
        params = sample_augmentation(self.generator, self.brightness_max_delta)
        return apply_augmentation(image, target, params, categorical_hints=self.categorical_hints)
