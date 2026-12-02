import numpy as np


def slice_horizontal(
    array: np.ndarray,
    patch_height: int = 512,
) -> list[tuple[int, np.ndarray]]:
    """Return full-width views of complete, non-overlapping horizontal patches."""
    if array.ndim != 2:
        raise ValueError(f"Expected a two-dimensional array, got shape {array.shape}.")
    if (
        isinstance(patch_height, bool)
        or not isinstance(patch_height, (int, np.integer))
        or patch_height <= 0
    ):
        raise ValueError("patch_height must be a positive integer.")

    patch_height = int(patch_height)
    height = array.shape[0]
    patches = []
    for y_start in range(0, height - patch_height + 1, patch_height):
        patch = array[y_start : y_start + patch_height, :]
        patches.append((y_start, patch))
    return patches
