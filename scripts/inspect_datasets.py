import argparse
from collections import Counter
from pathlib import Path

import torch

from sonar_segmentation.datasets.sonar_dataset import SonarSegmentationDataset
from sonar_segmentation.datasets.split_io import load_split

if __package__:
    from .inspect_annotations import load_paths
else:
    from inspect_annotations import load_paths


def inspect_dataset(label, dataset, records, patch_height):
    actual = [dataset.patch_metadata(index) for index in range(len(dataset))]
    fields = ("image_name", "patch_index", "y_start", "y_end")
    actual_metadata = [tuple(record[field] for field in fields) for record in actual]
    expected_metadata = [tuple(record[field] for field in fields) for record in records]
    if actual_metadata != expected_metadata:
        raise ValueError(f"{label} Dataset metadata or counts do not match the split JSON.")

    print(f"{label}: {len(dataset)} patches")
    for name, count in Counter(record["image_name"] for record in actual).items():
        print(f"  {name}: {count}")

    for position, index in (("first", 0), ("last", len(dataset) - 1)):
        image, mask = dataset[index]
        if image.shape != (1, patch_height, 2400) or mask.shape != (patch_height, 2400):
            raise ValueError(f"{label} {position}: unexpected image or mask shape.")
        if image.dtype != torch.float32 or mask.dtype != torch.int64:
            raise ValueError(f"{label} {position}: unexpected image or mask dtype.")
        if not ((image >= 0) & (image <= 1)).all():
            raise ValueError(f"{label} {position}: expected image intensities in [0, 1].")
        if not ((mask >= 0) & (mask <= 5)).all():
            raise ValueError(f"{label} {position}: expected mask IDs in [0, 5].")
        print(f"  {position}: {actual[index]}")
        print(f"    image {tuple(image.shape)} {image.dtype}, mask {tuple(mask.shape)} {mask.dtype}")

    return {(record["image_name"], record["patch_index"]) for record in actual}


def main():
    parser = argparse.ArgumentParser(description="Check train and validation datasets from a saved split.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    args = parser.parse_args()

    try:
        split = load_split(args.split)
        image_root, mask_root, _ = load_paths(args.config)
        patch_height = split["patch_height"]
        train = SonarSegmentationDataset(image_root, mask_root, patch_height=patch_height, patch_records=split["train"])
        validation = SonarSegmentationDataset(
            image_root, mask_root, patch_height=patch_height, patch_records=split["validation"]
        )
        train_keys = inspect_dataset("Train", train, split["train"], patch_height)
        validation_keys = inspect_dataset("Validation", validation, split["validation"], patch_height)
        gap_keys = {(record["image_name"], record["patch_index"]) for record in split["gap"]}
        if train_keys & validation_keys or (train_keys | validation_keys) & gap_keys:
            raise ValueError("Train, validation and gap must be disjoint.")
        print(f"Overlap: none. Gap excluded: {len(gap_keys)} patches.")

        record = validation.patch_metadata(0)
        full = SonarSegmentationDataset(image_root, mask_root, [record["image_name"]], patch_height)
        selected_item = validation[0]
        full_item = full[record["patch_index"]]
        if not all(torch.equal(selected, original) for selected, original in zip(selected_item, full_item)):
            raise ValueError(f"Selected patch differs from the original Dataset: {record}.")
        print(f"Exact match with the original Dataset: {record}")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
