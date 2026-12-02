import numpy as np


def merge_class_masks(masks: dict[int, np.ndarray]) -> np.ndarray:
    """Merge positive mask pixels, giving lower class IDs priority."""
    if not masks:
        raise ValueError("At least one class mask is required.")

    shape = next(iter(masks.values())).shape
    for class_id, mask in masks.items():
        if not isinstance(class_id, (int, np.integer)) or not 0 <= class_id <= 4:
            raise ValueError(f"Invalid class ID: {class_id!r}. Expected an integer from 0 to 4.")
        if mask.ndim != 2 or mask.shape != shape:
            raise ValueError("All class masks must be two-dimensional and have the same shape.")

    merged = np.full(shape, 5, dtype=np.uint8)
    # Write higher IDs first so lower IDs overwrite them where masks overlap.
    for class_id in sorted(masks, reverse=True):
        merged[masks[class_id] > 0] = class_id
    return merged
