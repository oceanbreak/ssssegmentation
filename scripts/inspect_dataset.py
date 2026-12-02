import argparse
from pathlib import Path

import torch

from sonar_segmentation.datasets.sonar_dataset import SonarSegmentationDataset

if __package__:
    from .inspect_annotations import CLASS_NAMES, load_paths
else:
    from inspect_annotations import CLASS_NAMES, load_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Check a sonar Dataset patch on real data.")
    parser.add_argument("--config", type=Path, default=Path("configs/paths.toml"))
    parser.add_argument("--image-name", required=True)
    parser.add_argument("--patch-index", type=int, default=0)
    args = parser.parse_args()

    try:
        image_root, mask_root, _ = load_paths(args.config)
        dataset = SonarSegmentationDataset(image_root, mask_root, [args.image_name])
        print(f"Available patches: {len(dataset)}")
        if not 0 <= args.patch_index < len(dataset):
            raise ValueError(f"Patch index {args.patch_index} is out of range.")
        image, mask = dataset[args.patch_index]

        print(f"Image shape: {tuple(image.shape)}, dtype: {image.dtype}")
        print(f"Mask shape: {tuple(mask.shape)}, dtype: {mask.dtype}")
        if image.shape != (1, 512, 2400) or mask.shape != (512, 2400):
            raise ValueError("Expected image shape (1, 512, 2400) and mask shape (512, 2400).")
        if not torch.isfinite(image).all():
            raise ValueError("Image contains non-finite intensities.")

        minimum, maximum = image.min().item(), image.max().item()
        print(f"Intensity range: [{minimum}, {maximum}]")
        if minimum < 0 or maximum > 1:
            raise ValueError("Image intensities must be in [0, 1].")

        print(f"Unique mask values: {torch.unique(mask).tolist()}")
        if not ((mask >= 0) & (mask < len(CLASS_NAMES))).all():
            raise ValueError("Mask class IDs must be in [0, 5].")
        counts = torch.bincount(mask.flatten(), minlength=len(CLASS_NAMES))
        for class_id, name in enumerate(CLASS_NAMES):
            print(f"{class_id} — {name}: {counts[class_id].item()} pixels")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
