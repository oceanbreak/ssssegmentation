import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import BoundaryNorm, ListedColormap

from sonar_segmentation.datasets.geometry import MODES, RANGE_M, GeometryDataset, first_returns, ground_range, slant_profile
from sonar_segmentation.datasets.mask_io import load_class_masks, load_png_first_channel
from sonar_segmentation.datasets.masks import merge_class_masks
from sonar_segmentation.datasets.sonar_dataset import SonarSegmentationDataset
from sonar_segmentation.datasets.split_io import load_split

if __package__:
    from .inspect_annotations import CLASS_COLORS, load_paths
else:
    from inspect_annotations import CLASS_COLORS, load_paths


def audit_rows(image_root, mask_root, image_names, patch_height):
    ambiguous = 0
    for name in image_names:
        image = load_png_first_channel(image_root / name)
        labels = merge_class_masks(load_class_masks(mask_root, name))
        if image.shape != labels.shape:
            raise ValueError(f"{name}: image shape {image.shape} differs from labels {labels.shape}.")
        profile = slant_profile(image.shape[1])
        invalid_rows = []
        for start in range(0, labels.shape[0], patch_height):
            _, invalid = first_returns(labels[start : start + patch_height] == 0, profile)
            invalid_rows.extend((invalid + start).tolist())
        ambiguous += len(invalid_rows)
        print(f"{name}: {labels.shape[0]} rows checked, {len(invalid_rows)} ambiguous.")
        if invalid_rows:
            print(f"  Example rows (zero-based): {invalid_rows[:10]}")
            print("  All ambiguous rows: " + ", ".join(map(str, invalid_rows)))
    return ambiguous


def check_datasets(image_root, mask_root, split):
    for section in ("train", "validation"):
        base = SonarSegmentationDataset(
            image_root, mask_root, patch_height=split["patch_height"], patch_records=split[section]
        )
        datasets = {mode: GeometryDataset(base, mode) for mode in MODES}
        for index in dict.fromkeys((0, len(base) - 1)):
            reference, target = datasets["intensity"][index]
            for mode, dataset in datasets.items():
                image, labels = dataset[index]
                if (
                    image.dtype != torch.float32 or labels.dtype != torch.int64
                    or labels.shape != (split["patch_height"], 2400)
                    or image.shape != (1 + len(MODES[mode]), *target.shape)
                    or not ((image >= 0) & (image <= 1)).all()
                    or not torch.equal(reference[0], image[0]) or not torch.equal(target, labels)
                ):
                    raise ValueError(f"{section} {mode} patch {index}: inconsistent shape or values.")
                print(f"{section} {mode} patch {index}: image {tuple(image.shape)}, target {tuple(labels.shape)}")
        print(f"{section}: {len(base)} patches")
    print(f"Validated disjoint split sections, including {len(split['gap'])} excluded gap patches.")


def save_geometry(output, intensity, labels, profile, ground, heights, start):
    palette = ListedColormap(CLASS_COLORS)
    norm = BoundaryNorm(np.arange(len(CLASS_COLORS) + 1) - 0.5, palette.N)
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), layout="constrained")
    try:
        slant = np.broadcast_to(profile, labels.shape)
        axes[0, 0].imshow(intensity, cmap="gray")
        axes[0, 0].set_title("Intensity")
        axes[0, 1].imshow(labels, cmap=palette, norm=norm, interpolation="nearest")
        axes[0, 1].set_title("Ground truth")
        for axis, values, title in zip(axes[1], (slant, ground), ("Slant range (m)", "Ground range (m)")):
            rendered = axis.imshow(values, vmin=0, vmax=RANGE_M)
            axis.set_title(title)
            fig.colorbar(rendered, ax=axis)
        rows = np.arange(start, start + len(heights))
        for axis, values, side in zip(axes[2], heights.T, ("PORT", "STBD")):
            axis.plot(values, rows)
            axis.invert_yaxis()
            axis.set(title=f"{side} first return", xlabel="H (m)", ylabel="Original row")
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=140)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Inspect range channels on a selected validation patch.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=Path("configs/split_v1.json"))
    parser.add_argument("--patch-index", type=int, default=0, help="Index in the validation Dataset.")
    parser.add_argument("--output", type=Path, default=Path("outputs/geometry_inspection.png"))
    parser.add_argument("--check-all", action="store_true", help="Audit every original row and check all four Dataset modes.")
    args = parser.parse_args()
    try:
        split = load_split(args.split)
        image_root, mask_root, _ = load_paths(args.config)
        height = split["patch_height"]
        if args.check_all and audit_rows(image_root, mask_root, split["image_names"], height):
            raise ValueError("Ambiguous rows found. Inspect the reported annotations before using ground range.")
        if args.check_all:
            check_datasets(image_root, mask_root, split)
        if not 0 <= args.patch_index < len(split["validation"]):
            raise ValueError("Validation Dataset patch index is out of range.")
        record = split["validation"][args.patch_index]
        base = SonarSegmentationDataset(image_root, mask_root, patch_height=height, patch_records=[record])
        dataset = GeometryDataset(base, "both")
        channels, target = dataset[0]
        labels = base.patch_labels(0)
        profile = slant_profile(labels.shape[1])
        heights = dataset.heights[0]
        ground = ground_range(labels == 0, profile, heights)
        print(f"Patch: {record}; image {tuple(channels.shape)}, target {tuple(target.shape)}")
        for name, channel in zip(("intensity", "slant normalized", "ground normalized"), channels):
            print(f"{name}: min={channel.min().item():.6f}, max={channel.max().item():.6f}")
        print(f"Slant range (m): min={profile.min():.6f}, max={profile.max():.6f}")
        print(f"Ground range (m): min={ground.min():.6f}, max={ground.max():.6f}")
        print(f"Slant edges (m): {profile[0]:.6f}, {profile[-1]:.6f}")
        mid = len(profile) // 2
        print(f"Slant center samples (m): {profile[mid - 1]:.6f}, {profile[mid]:.6f}")
        for row in dict.fromkeys((0, height // 2, height - 1)):
            print(f"Row {record['y_start'] + row}: PORT H={heights[row, 0]:.6f} m, STBD H={heights[row, 1]:.6f} m")
        zero_inside = bool(np.all(ground[labels == 0] == 0))
        within_slant = bool(np.all(ground <= profile[None, :]))
        print(f"D=0 in blind zone: {zero_inside}; D<=L everywhere: {within_slant}")
        if not (zero_inside and within_slant):
            raise ValueError("Ground range failed physical bounds checks.")
        save_geometry(args.output, channels[0].numpy(), labels, profile, ground, heights, record["y_start"])
        print(f"Saved: {args.output}")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
