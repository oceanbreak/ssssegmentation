from pathlib import Path

import numpy as np
from PIL import Image


def load_class_masks(mask_root: Path, image_filename: str) -> dict[int, np.ndarray]:
    """Read the five class PNG masks and preserve their pixel values."""
    masks = {}
    for class_id in range(5):
        path = mask_root / str(class_id) / image_filename
        try:
            with Image.open(path) as image:
                mask = np.array(image)
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"Mask for class {class_id} was not found: {path}"
            ) from error

        if mask.ndim == 3 and mask.shape[2] == 3:
            red, green, blue = mask[:, :, 0], mask[:, :, 1], mask[:, :, 2]
            if not np.array_equal(red, green) or not np.array_equal(red, blue):
                raise ValueError(f"RGB channels differ in mask: {path}")
            mask = red

        if mask.ndim != 2:
            raise ValueError(f"Expected a single-channel or RGB mask: {path}")
        masks[class_id] = mask

    return masks
