import argparse
import tomllib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from PIL import Image

from sonar_segmentation.datasets.mask_io import load_class_masks
from sonar_segmentation.datasets.masks import merge_class_masks


REPO_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ("blind zone", "mud", "ripple sand", "sand", "stone", "other")
CLASS_COLORS = ("#222222", "#8c564b", "#56b4e9", "#e69f00", "#009e73", "#cc79a7")


def load_paths(config_path: Path) -> tuple[Path, Path, Path]:
    """Read dataset and output paths, resolving relative paths from the repo root."""
    with config_path.open("rb") as config_file:
        config = tomllib.load(config_file)

    return (
        REPO_ROOT / config["dataset"]["image_root"],
        REPO_ROOT / config["dataset"]["mask_root"],
        REPO_ROOT / config["outputs"]["inspection_root"],
    )


def load_sonar_image(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        pixels = np.array(image)

    if pixels.ndim == 3 and pixels.shape[2] == 3:
        red, green, blue = pixels[:, :, 0], pixels[:, :, 1], pixels[:, :, 2]
        if not np.array_equal(red, green) or not np.array_equal(red, blue):
            raise ValueError(f"RGB channels differ in sonar image: {path}")
        pixels = red

    if pixels.ndim != 2:
        raise ValueError(f"Expected a single-channel or RGB sonar image: {path}")
    return pixels


def annotation_statistics(
    merged_mask: np.ndarray, class_masks: dict[int, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Return class counts and percentages, then the overlap count and percentage."""
    total = merged_mask.size
    counts = np.bincount(merged_mask.ravel(), minlength=len(CLASS_NAMES))

    memberships = np.zeros(merged_mask.shape, dtype=np.uint8)
    for mask in class_masks.values():
        memberships += mask > 0
    overlap_count = int(np.count_nonzero(memberships >= 2))

    return counts, counts / total * 100, overlap_count, overlap_count / total * 100


def save_inspection(image: np.ndarray, merged_mask: np.ndarray, output: Path) -> None:
    palette = ListedColormap(CLASS_COLORS)
    norm = BoundaryNorm(np.arange(len(CLASS_NAMES) + 1) - 0.5, palette.N)
    legend = [
        Patch(facecolor=color, label=f"{class_id} — {name}")
        for class_id, (name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS))
    ]

    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9))
    try:
        axes[0].imshow(image, cmap="gray", origin="upper")
        axes[1].imshow(merged_mask, cmap=palette, norm=norm, origin="upper", interpolation="nearest")
        axes[2].imshow(image, cmap="gray", origin="upper")
        axes[2].imshow(
            merged_mask, cmap=palette, norm=norm, origin="upper", interpolation="nearest", alpha=0.45
        )

        for axis, title in zip(axes, ("Sonar image", "Class mask", "Overlay")):
            axis.set_title(title)
            axis.set_axis_off()

        fig.legend(handles=legend, loc="lower center", ncol=3)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.savefig(output, format="png", dpi=150)
    finally:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect binary class annotations for one sonar PNG.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--image-name", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    try:
        image_root, mask_root, inspection_root = load_paths(args.config)
        image_path = image_root / args.image_name
        image = load_sonar_image(image_path)
        class_masks = load_class_masks(mask_root, args.image_name)
        merged_mask = merge_class_masks(class_masks)
        if image.shape != merged_mask.shape:
            raise ValueError(
                f"Sonar image shape {image.shape} does not match mask shape {merged_mask.shape}."
            )

        counts, percentages, overlap_count, overlap_percentage = annotation_statistics(
            merged_mask, class_masks
        )
        print(f"Total pixels: {image.size}")
        for class_id, name in enumerate(CLASS_NAMES):
            print(f"{class_id} — {name}: {counts[class_id]} ({percentages[class_id]:.2f}%)")
        print(f"Overlapping pixels: {overlap_count} ({overlap_percentage:.2f}%)")

        output = args.output or inspection_root / f"{Path(args.image_name).stem}_inspection.png"
        input_paths = [image_path, *(mask_root / str(class_id) / args.image_name for class_id in class_masks)]
        if output.exists() and any(output.samefile(path) for path in input_paths):
            raise ValueError(f"Output would overwrite an input image or mask: {output}")

        save_inspection(image, merged_mask, output)
        print(f"Saved inspection: {output}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
