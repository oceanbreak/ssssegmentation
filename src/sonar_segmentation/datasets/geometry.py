from functools import lru_cache

import numpy as np
import torch
from torch.utils.data import Dataset


RANGE_M = 60.0
MODES = {"intensity": (), "slant": ("slant",), "ground": ("ground",), "both": ("slant", "ground")}
SOIL_IDS = (1, 2, 3, 4)
SOIL_IGNORE_INDEX = -100


@lru_cache(maxsize=8)
def slant_profile(width: int) -> np.ndarray:
    """Sample pixel centers between each side's inner edge (0 m) and outer edge (60 m).

    At width 2400, the nearest and farthest pixel centers are 0.025 m and 59.975 m.
    PORT is stored from outer edge to center and STBD from center to outer edge.
    """
    if width < 2 or width % 2:
        raise ValueError(f"Expected a positive even image width, got {width}.")
    half = width // 2
    side = (np.arange(half, dtype=np.float32) + 0.5) * (RANGE_M / half)
    profile = np.concatenate((side[::-1], side))
    profile.setflags(write=False)
    return profile


@lru_cache(maxsize=8)
def normalized_slant(width: int) -> torch.Tensor:
    return torch.from_numpy(slant_profile(width) / RANGE_M)


def first_returns(blind: np.ndarray, profile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return row-wise PORT/STBD first-return ranges and zero-based ambiguous rows.

    Each side must start with blind pixels and then reach non-blind pixels. A second
    run of two or more blind pixels makes the boundary ambiguous. Isolated blind
    pixels beyond the first return do not move it.
    """
    half = profile.size // 2
    heights = np.empty((blind.shape[0], 2), dtype=np.float32)
    invalid = np.zeros(blind.shape[0], dtype=bool)
    offsets = np.arange(half - 1)
    for column, side in enumerate((blind[:, :half][:, ::-1], blind[:, half:])):
        reaches_bottom = (~side).any(axis=1)
        first = (~side).argmax(axis=1)
        detached_run = (
            side[:, :-1] & side[:, 1:] & (offsets[None, :] > first[:, None])
        ).any(axis=1)
        bad = (first == 0) | ~reaches_bottom | detached_run
        side_profile = profile[:half][::-1] if column == 0 else profile[half:]
        heights[:, column] = side_profile[first]
        heights[bad, column] = np.nan
        invalid |= bad
    return heights, np.flatnonzero(invalid)


def ground_range(blind: np.ndarray, profile: np.ndarray, heights: np.ndarray) -> np.ndarray:
    """Approximate horizontal range assuming a flat bottom."""
    half = profile.size // 2
    result = np.empty(blind.shape, dtype=np.float32)
    for columns, height in ((slice(0, half), heights[:, 0]), (slice(half, None), heights[:, 1])):
        squared = profile[columns] ** 2 - height[:, None] ** 2
        result[:, columns] = np.sqrt(np.maximum(squared, 0))
    result[blind] = 0
    return result


def soil_target(labels: torch.Tensor) -> torch.Tensor:
    valid = (labels >= SOIL_IDS[0]) & (labels <= SOIL_IDS[-1])
    return torch.where(valid, labels - 1, SOIL_IGNORE_INDEX)


def original_prediction(prediction: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return np.where(labels == 0, 0, prediction + 1)


class GeometryDataset(Dataset):
    """Add range features to selected sonar patches and remap the soil labels."""

    def __init__(self, base, geometry_mode: str = "intensity") -> None:
        if geometry_mode not in MODES:
            raise ValueError(f"Unknown geometry mode: {geometry_mode!r}")
        self.base = base
        self.geometry_mode = geometry_mode
        self.features = MODES[geometry_mode]
        self.heights = []
        if "ground" in self.features:
            for index in range(len(base)):
                labels = base.patch_labels(index)
                heights, invalid = first_returns(labels == 0, slant_profile(labels.shape[1]))
                if invalid.size:
                    metadata = base.patch_metadata(index)
                    rows = (invalid + metadata["y_start"]).tolist()
                    raise ValueError(f"{metadata['image_name']}: ambiguous blind zone at rows {rows} (zero-based).")
                self.heights.append(heights)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image, labels = self.base[index]
        channels = [image]
        if self.features:
            profile = slant_profile(image.shape[-1])
            if "slant" in self.features:
                normalized = normalized_slant(image.shape[-1])
                channels.append(normalized.expand(labels.shape).unsqueeze(0))
            if "ground" in self.features:
                distances = ground_range(labels.numpy() == 0, profile, self.heights[index])
                channels.append(torch.from_numpy(distances).unsqueeze(0).div_(RANGE_M))
        return (torch.cat(channels, dim=0) if self.features else image), soil_target(labels)
