from pathlib import Path

import numpy as np
from PIL import Image


def load_png_first_channel(path: Path) -> np.ndarray:
    """Read a PNG as a 2D array, keeping only the first channel if needed."""
    with Image.open(path) as image:
        pixels = np.array(image)

    if pixels.ndim == 2:
        return pixels
    if pixels.ndim == 3 and pixels.shape[2] > 0:
        return pixels[:, :, 0]
    raise ValueError(f"Expected a 2D or 3D image array, got shape {pixels.shape}: {path}")


def load_class_masks(mask_root: Path, image_filename: str) -> dict[int, np.ndarray]:
    """Read the five class PNG masks and preserve their pixel values."""
    masks = {}
    for class_id in range(5):
        path = mask_root / str(class_id) / image_filename
        try:
            masks[class_id] = load_png_first_channel(path)
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"Mask for class {class_id} was not found: {path}"
            ) from error

    return masks
