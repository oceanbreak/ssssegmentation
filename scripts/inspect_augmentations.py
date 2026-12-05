import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

from sonar_segmentation.datasets.augmentations import apply_augmentation, sample_augmentation
from sonar_segmentation.datasets.geometry import GeometryDataset, SOIL_IDS
from sonar_segmentation.datasets.sonar_dataset import SonarSegmentationDataset
from sonar_segmentation.datasets.split_io import load_split

if __package__:
    from .inspect_annotations import CLASS_COLORS, CLASS_NAMES, load_paths
else:
    from inspect_annotations import CLASS_COLORS, CLASS_NAMES, load_paths


def save_examples(output, image, target, examples, record):
    colors = ("#eeeeee", *(CLASS_COLORS[class_id] for class_id in SOIL_IDS))
    palette = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(len(colors) + 1) - 0.5, len(colors))
    fig, axes = plt.subplots(len(examples) + 1, 2, figsize=(15, 2.4 * (len(examples) + 1)), layout="constrained")
    try:
        for index, (pixels, labels, title) in enumerate([(image, target, "Original train patch"), *examples]):
            axes[index, 0].imshow(pixels[0].numpy(), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[index, 1].imshow(np.where(labels.numpy() >= 0, labels.numpy() + 1, 0),
                                  cmap=palette, norm=norm, interpolation="nearest")
            axes[index, 0].set_title(title)
            axes[index, 1].set_title("Soil target")
            for axis in axes[index]:
                axis.set_axis_off()
        legend_names = ("Ignored", *(CLASS_NAMES[class_id] for class_id in SOIL_IDS))
        fig.legend(handles=[Patch(color=color, label=name) for color, name in zip(colors, legend_names)],
                   loc="outside lower center", ncol=len(colors))
        fig.suptitle(f"{record['image_name']} · patch {record['patch_index']} · rows {record['y_start']}–{record['y_end'] - 1}")
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=145)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Preview seeded augmentations of one training patch.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=Path("configs/split_v1.json"))
    parser.add_argument("--patch-index", type=int, default=0, help="Index within the train split.")
    parser.add_argument("--examples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs/augmentation_inspection.png"))
    args = parser.parse_args()
    if args.examples < 1:
        parser.error("--examples must be positive.")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must fit uint32.")
    try:
        split = load_split(args.split)
        records = split["train"]
        if not 0 <= args.patch_index < len(records):
            raise ValueError("Train Dataset patch index is out of range.")
        record = records[args.patch_index]
        image_root, mask_root, _ = load_paths(args.config)
        base = SonarSegmentationDataset(image_root, mask_root, patch_height=split["patch_height"], patch_records=[record])
        image, target = GeometryDataset(base, "intensity")[0]
        generator = torch.Generator().manual_seed(args.seed)
        examples = []
        for index in range(1, args.examples + 1):
            params = sample_augmentation(generator)
            pixels, labels = apply_augmentation(image, target, params)
            scale = "off" if params.vertical_scale is None else f"{params.vertical_scale:.3f}"
            delta = "off" if params.brightness_delta is None else f"{params.brightness_delta * 255:+.2f}/255"
            title = f"{index} · vertical scale {scale} · horizontal flip {params.horizontal_flip} · brightness {delta}"
            print(title)
            examples.append((pixels, labels, title))
        save_examples(args.output, image, target, examples, record)
        print(f"Saved: {args.output}")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
