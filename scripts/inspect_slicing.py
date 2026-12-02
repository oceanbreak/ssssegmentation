import argparse
from pathlib import Path

import numpy as np

from sonar_segmentation.datasets.mask_io import load_class_masks, load_png_first_channel
from sonar_segmentation.datasets.masks import merge_class_masks
from sonar_segmentation.datasets.slicing import slice_horizontal

if __package__:
    from .inspect_annotations import CLASS_NAMES, load_paths, save_inspection
else:
    from inspect_annotations import CLASS_NAMES, load_paths, save_inspection


def select_patch_pair(
    image: np.ndarray, mask: np.ndarray, patch_height: int, patch_index: int
) -> tuple[int, np.ndarray, np.ndarray, int]:
    """Return the selected row offset, image patch, mask patch, and patch count."""
    if image.shape != mask.shape:
        raise ValueError(f"Sonar image shape {image.shape} does not match mask shape {mask.shape}.")

    image_patches = slice_horizontal(image, patch_height)
    mask_patches = slice_horizontal(mask, patch_height)
    patch_count = len(image_patches)
    if patch_count != len(mask_patches):
        raise ValueError("The image and mask have different numbers of patches.")

    for (image_y, image_patch), (mask_y, mask_patch) in zip(image_patches, mask_patches):
        if image_y != mask_y or image_patch.shape != mask_patch.shape:
            raise ValueError(f"The image and mask patches are misaligned at rows {image_y} and {mask_y}.")

    if patch_count == 0:
        raise ValueError(
            f"No complete patches available: image height {image.shape[0]} "
            f"is less than patch height {patch_height}."
        )
    if not 0 <= patch_index < patch_count:
        raise ValueError(f"Patch index {patch_index} is out of range. Available patches: {patch_count}.")

    y_start, image_patch = image_patches[patch_index]
    _, mask_patch = mask_patches[patch_index]
    return y_start, image_patch, mask_patch, patch_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect one horizontal patch of a sonar PNG and its mask.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--image-name", required=True)
    parser.add_argument("--patch-height", type=int, default=512)
    parser.add_argument("--patch-index", type=int, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    try:
        image_root, mask_root, inspection_root = load_paths(args.config)
        image_path = image_root / args.image_name
        image = load_png_first_channel(image_path)
        class_masks = load_class_masks(mask_root, args.image_name)
        mask = merge_class_masks(class_masks)
        y_start, image_patch, mask_patch, patch_count = select_patch_pair(
            image, mask, args.patch_height, args.patch_index
        )

        output = args.output or inspection_root / f"{Path(args.image_name).stem}_patch_{args.patch_index}.png"
        input_paths = [image_path, *(mask_root / str(class_id) / args.image_name for class_id in class_masks)]
        if output.exists() and any(output.samefile(path) for path in input_paths):
            raise ValueError(f"Output would overwrite an input image or mask: {output}")

        print(f"Sonar image shape: {image.shape}")
        print(f"Multiclass mask shape: {mask.shape}")
        print(f"Patch height: {args.patch_height}")
        print(f"Complete patches: {patch_count}")
        print(f"Discarded rows: {image.shape[0] - patch_count * args.patch_height}")
        print(f"Patch index: {args.patch_index}")
        print(f"Y range (end exclusive): [{y_start}, {y_start + image_patch.shape[0]})")
        print(f"Image patch shape: {image_patch.shape}")
        print(f"Mask patch shape: {mask_patch.shape}")

        counts = np.bincount(mask_patch.ravel(), minlength=len(CLASS_NAMES))
        for class_id, name in enumerate(CLASS_NAMES):
            print(f"{class_id} — {name}: {counts[class_id]} pixels")

        save_inspection(image_patch, mask_patch, output)
        print(f"Saved inspection: {output}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
