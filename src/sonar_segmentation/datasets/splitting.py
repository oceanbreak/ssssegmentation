from numbers import Integral, Real


def split_patch_indices(
    num_patches: int, train_ratio: float = 0.75, gap_patches: int = 1
) -> dict[str, list[int]]:
    """Partition ordered patch indices into consecutive train, gap and validation blocks."""
    if isinstance(num_patches, bool) or not isinstance(num_patches, Integral) or num_patches < 0:
        raise ValueError("num_patches must be a non-negative integer.")
    if isinstance(train_ratio, bool) or not isinstance(train_ratio, Real) or not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be strictly between 0 and 1.")
    if isinstance(gap_patches, bool) or not isinstance(gap_patches, Integral) or gap_patches < 0:
        raise ValueError("gap_patches must be a non-negative integer.")

    num_patches, gap_patches = int(num_patches), int(gap_patches)
    if num_patches < gap_patches + 2:
        raise ValueError(
            f"{num_patches} complete patches cannot provide non-empty train and validation "
            f"with a gap of {gap_patches} patches."
        )

    train_end = max(1, min(int(num_patches * train_ratio), num_patches - gap_patches - 1))
    validation_start = train_end + gap_patches
    return {
        "train": list(range(train_end)),
        "gap": list(range(train_end, validation_start)),
        "validation": list(range(validation_start, num_patches)),
    }
