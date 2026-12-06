import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

from sonar_segmentation.datasets.augmentations import (
    DEFAULT_BRIGHTNESS_MAX_DELTA, apply_augmentation, sample_augmentation,
)
from sonar_segmentation.datasets.camera_hints import CameraHintDataset, hint_class_map
from sonar_segmentation.datasets.geometry import GeometryDataset, MODES, SOIL_IDS
from sonar_segmentation.datasets.sonar_dataset import SonarSegmentationDataset
from sonar_segmentation.datasets.split_io import load_split

if __package__:
    from .inspect_annotations import CLASS_COLORS, CLASS_NAMES, load_paths
else:
    from inspect_annotations import CLASS_COLORS, CLASS_NAMES, load_paths


def save_examples(output, image, target, examples, record, feature_names=(), *, camera=False):
    colors = ("#eeeeee", *(CLASS_COLORS[class_id] for class_id in SOIL_IDS))
    palette = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(len(colors) + 1) - 0.5, len(colors))
    channels = ("Intensity", *feature_names)
    columns = len(channels) + 1 + int(camera)
    fig, axes = plt.subplots(len(examples) + 1, columns,
                             figsize=(4.0 * columns, 2.4 * (len(examples) + 1)),
                             layout="constrained")
    try:
        for index, (pixels, labels, title) in enumerate([(image, target, "Original train patch"), *examples]):
            for column, channel in enumerate(channels):
                axis = axes[index, column]
                axis.imshow(pixels[column].numpy(), cmap="gray" if column == 0 else "viridis",
                            vmin=0, vmax=1, interpolation="nearest")
                axis.set_title(title if column == 0 else channel.capitalize(), fontsize=9)
                if column == 0:
                    axis.set_xlabel(channel)
            if camera:
                class_map = np.maximum(hint_class_map(pixels[1:].numpy()), 0)
                axes[index, -2].imshow(class_map, cmap=palette, norm=norm, interpolation="nearest")
                axes[index, -2].set_title("Camera hints")
            axes[index, -1].imshow(np.where(labels.numpy() >= 0, labels.numpy() + 1, 0),
                                   cmap=palette, norm=norm, interpolation="nearest")
            axes[index, -1].set_title("Soil target")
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
    parser.add_argument("--geometry-mode", choices=(*MODES, "camera_hint"), default="intensity")
    parser.add_argument("--brightness-max-delta", type=int, default=DEFAULT_BRIGHTNESS_MAX_DELTA)
    args = parser.parse_args()
    if not 0 <= args.brightness_max_delta <= 255:
        parser.error("--brightness-max-delta must be in [0, 255].")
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
        camera = args.geometry_mode == "camera_hint"
        dataset = CameraHintDataset(base, "camera_hint") if camera else GeometryDataset(base, args.geometry_mode)
        image, target = dataset[0]
        generator = torch.Generator().manual_seed(args.seed)
        examples = []
        for index in range(1, args.examples + 1):
            params = sample_augmentation(generator, args.brightness_max_delta)
            pixels, labels = apply_augmentation(image, target, params, categorical_hints=camera)
            scale = "off" if params.vertical_scale is None else f"{params.vertical_scale:.3f}"
            delta = "off" if params.brightness_delta is None else f"{params.brightness_delta * 255:+.2f}/255"
            title = f"{index} · vertical scale {scale} · horizontal flip {params.horizontal_flip} · brightness {delta}"
            print(title)
            examples.append((pixels, labels, title))
        names = tuple(CLASS_NAMES[class_id] for class_id in SOIL_IDS) if camera else MODES[args.geometry_mode]
        save_examples(args.output, image, target, examples, record, names, camera=camera)
        print(f"Saved: {args.output}")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
