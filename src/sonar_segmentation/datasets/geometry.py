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


def first_return_columns(blind: np.ndarray) -> np.ndarray:
    """Detect PORT/STBD source columns, using NaN for rejected sides."""
    half = slant_profile(blind.shape[1]).size // 2
    columns = np.empty((blind.shape[0], 2), dtype=np.float32)
    offsets = np.arange(half - 1)
    for column, side in enumerate((blind[:, :half][:, ::-1], blind[:, half:])):
        reaches_bottom = (~side).any(axis=1)
        first = (~side).argmax(axis=1)
        detached_run = (
            side[:, :-1] & side[:, 1:] & (offsets[None, :] > first[:, None])
        ).any(axis=1)
        bad = (first == 0) | ~reaches_bottom | detached_run
        columns[:, column] = half - 1 - first if column == 0 else half + first
        columns[bad, column] = np.nan
    return columns


def first_returns(blind: np.ndarray, profile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return detected ranges and rows rejected on either side."""
    columns = first_return_columns(blind)
    heights = np.full_like(columns, np.nan)
    valid = np.isfinite(columns)
    heights[valid] = profile[columns[valid].astype(np.intp)]
    return heights, np.flatnonzero(~valid.all(axis=1))


def row_groups(rows):
    """Group sorted row numbers into half-open intervals."""
    return [(int(group[0]), int(group[-1]) + 1)
            for group in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1) if group.size]


def interpolate_boundaries(
    columns: np.ndarray, image_name: str, max_gap_rows: int = 10, *, strict: bool = True
) -> np.ndarray:
    """Fill short gaps on each side. Non-strict audits retain unresolved gaps as NaN."""
    if isinstance(max_gap_rows, bool) or not isinstance(max_gap_rows, (int, np.integer)) or max_gap_rows < 0:
        raise ValueError("max_gap_rows must be a non-negative integer.")
    restored = columns.astype(np.float32, copy=True)
    for side, name in enumerate(("PORT", "STBD")):
        for start, end in row_groups(np.flatnonzero(~np.isfinite(restored[:, side]))):
            if start == 0 or end == len(restored) or end - start > max_gap_rows:
                if strict:
                    reason = (
                        f"gap exceeds max_gap_rows={max_gap_rows}" if end - start > max_gap_rows
                        else "gap lacks a valid neighbor on both ends"
                    )
                    raise ValueError(f"{image_name}: {name} rows {start}–{end - 1} (zero-based): {reason}.")
                continue
            restored[start:end, side] = np.interp(
                np.arange(start, end), [start - 1, end], restored[[start - 1, end], side]
            )
    return restored


def restored_first_return_columns(labels: np.ndarray, image_name: str) -> np.ndarray:
    """Detect and restore boundaries before selecting any patch rows."""
    detected = np.empty((len(labels), 2), dtype=np.float32)
    for start in range(0, len(labels), 512):
        section = slice(start, start + 512)
        detected[section] = first_return_columns(labels[section] == 0)
    return interpolate_boundaries(detected, image_name)


def ranges_from_columns(columns: np.ndarray, width: int) -> np.ndarray:
    half = width // 2
    return np.abs(columns - (half - 0.5)) * (RANGE_M / half)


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
            ranges_by_image = {}
            for index in range(len(base)):
                metadata = base.patch_metadata(index)
                name = metadata["image_name"]
                if name not in ranges_by_image:
                    labels = base.image_labels(name)
                    restored = restored_first_return_columns(labels, name)
                    ranges_by_image[name] = ranges_from_columns(restored, labels.shape[1])
                self.heights.append(ranges_by_image[name][metadata["y_start"]:metadata["y_end"]])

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
