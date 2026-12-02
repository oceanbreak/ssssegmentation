import argparse
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from sonar_segmentation.datasets.mask_io import load_class_masks, load_png_first_channel
from sonar_segmentation.datasets.masks import merge_class_masks
from sonar_segmentation.datasets.slicing import slice_horizontal
from sonar_segmentation.datasets.splitting import split_patch_indices

if __package__:
    from .inspect_annotations import CLASS_NAMES, REPO_ROOT, load_paths
else:
    from inspect_annotations import CLASS_NAMES, REPO_ROOT, load_paths


def print_class_counts(label: str, patch_count: int, counts: np.ndarray) -> None:
    print(f"  {label}: {patch_count} patches")
    percentages = counts / counts.sum() * 100
    for class_id, name in enumerate(CLASS_NAMES):
        print(f"    {class_id} — {name}: {counts[class_id]} pixels ({percentages[class_id]:.2f}%)")
    print(f"    Ignored pixels: {percentages[5]:.2f}%")

    missing = [name for name, count in zip(CLASS_NAMES[:5], counts[:5]) if count == 0]
    if missing:
        print(f"    Warning: {label} has no pixels for {', '.join(missing)}")


def save_split_visualization(
    image: np.ndarray,
    regions: dict[str, list[dict]],
    image_name: str,
    output: Path,
) -> None:
    height, width = image.shape
    fig, axis = plt.subplots(figsize=(7, 11))
    try:
        axis.imshow(image, cmap="gray", extent=(0, width, height, 0), interpolation="nearest")
        for label, color in (("train", "green"), ("gap", "gray"), ("validation", "royalblue")):
            patches = regions[label]
            if not patches:
                continue
            start, end = patches[0]["y_start"], patches[-1]["y_end"]
            axis.axhspan(start, end, color=color, alpha=0.28, label=label)
            axis.axhline(end, color=color, linewidth=1)
        axis.set(title=image_name, xlabel="X (pixels)", ylabel="Y (pixels)")
        axis.set_ylim(height, 0)
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3)
        fig.tight_layout()
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a spatial train/validation split of sonar patches.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--image-names", nargs="+", default=["01.png", "03.png"])
    parser.add_argument("--patch-height", type=int, default=512)
    parser.add_argument("--train-ratio", type=float, default=0.75)
    parser.add_argument("--gap-patches", type=int, default=1)
    args = parser.parse_args()
    if len(set(args.image_names)) != len(args.image_names):
        parser.error("--image-names must not contain duplicates.")

    try:
        image_root, mask_root, _ = load_paths(args.config)
        output_root = REPO_ROOT / "outputs" / "splits"
        output_root.mkdir(parents=True, exist_ok=True)
        run_name = f"split_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex}"
        combined = {"train": [], "gap": [], "validation": []}
        totals = {label: np.zeros(len(CLASS_NAMES), dtype=np.int64) for label in ("train", "validation")}

        for image_number, image_name in enumerate(args.image_names, start=1):
            image = load_png_first_channel(image_root / image_name)
            mask = merge_class_masks(load_class_masks(mask_root, image_name))
            if image.shape != mask.shape:
                raise ValueError(f"{image_name}: image shape {image.shape} does not match mask shape {mask.shape}.")
            patches = slice_horizontal(mask, args.patch_height)
            try:
                indices = split_patch_indices(len(patches), args.train_ratio, args.gap_patches)
            except ValueError as error:
                raise ValueError(f"{image_name}: {error}") from error

            regions = {}
            print(f"{image_name}: {len(patches)} complete patches, {len(indices['gap'])} gap patches")
            for label, patch_indices in indices.items():
                entries = []
                counts = np.zeros(len(CLASS_NAMES), dtype=np.int64)
                for patch_index in patch_indices:
                    y_start, patch = patches[patch_index]
                    entries.append({
                        "image_name": image_name,
                        "patch_index": patch_index,
                        "y_start": y_start,
                        "y_end": y_start + patch.shape[0],
                    })
                    if label in totals:
                        counts += np.bincount(patch.ravel(), minlength=len(CLASS_NAMES))

                regions[label] = entries
                combined[label].extend(entries)
                if label in totals:
                    totals[label] += counts
                    print_class_counts(label, len(entries), counts)

            output = output_root / f"{run_name}_{image_number}_{Path(image_name).stem}.png"
            save_split_visualization(image, regions, image_name, output)
            print(f"  Visualization: {output}")

        print("Totals:")
        for label, counts in totals.items():
            print_class_counts(label, len(combined[label]), counts)

        result = {
            "image_names": args.image_names,
            "patch_height": args.patch_height,
            "train_ratio": args.train_ratio,
            "gap_patches": args.gap_patches,
            **combined,
        }
        output = output_root / f"{run_name}.json"
        with output.open("x", encoding="utf-8") as file:
            json.dump(result, file, indent=2)
            file.write("\n")
        print(f"Split JSON: {output}")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
