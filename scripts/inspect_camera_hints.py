import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

from sonar_segmentation.datasets.camera_hints import (
    DEFAULT_WINDOW_PIXELS, UNKNOWN, CameraHintDataset, validate_window,
)
from sonar_segmentation.datasets.geometry import SOIL_IDS
from sonar_segmentation.datasets.sonar_dataset import SonarSegmentationDataset
from sonar_segmentation.datasets.split_io import load_split

if __package__:
    from .inspect_annotations import CLASS_COLORS, CLASS_NAMES, load_paths
else:
    from inspect_annotations import CLASS_COLORS, CLASS_NAMES, load_paths


def side_statistics(labels, row_start):
    known = labels != UNKNOWN
    adjacent_known = known[:-1] & known[1:]
    spikes = (
        known[:-2] & known[1:-1] & known[2:]
        & (labels[:-2] == labels[2:]) & (labels[1:-1] != labels[:-2])
    )
    spike_rows = np.flatnonzero(spikes) + 1
    return {
        "known_rows": int(np.count_nonzero(known)),
        "unknown_rows": int(np.count_nonzero(~known)),
        "class_counts": {str(class_id): int(np.count_nonzero(labels == class_id)) for class_id in SOIL_IDS},
        "adjacent_known_transitions": int(np.count_nonzero(adjacent_known & (labels[:-1] != labels[1:]))),
        "one_row_reversals": len(spike_rows),
        "reversal_examples": [
            {"row": int(row + row_start), "classes": labels[row - 1:row + 2].tolist()}
            for row in spike_rows[:5]
        ],
    }


def hint_statistics(port, starboard, row_start=0):
    both_known = (port != UNKNOWN) & (starboard != UNKNOWN)
    return {
        "rows": len(port),
        "rows_with_unknown": int(np.count_nonzero(~both_known)),
        "rows_with_different_known_classes": int(np.count_nonzero(both_known & (port != starboard))),
        "PORT": side_statistics(port, row_start),
        "STBD": side_statistics(starboard, row_start),
    }


def save_plot(output, inputs, target, port, starboard, record):
    colors = ("#a5a5a5", *CLASS_COLORS)
    palette = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(len(colors) + 1) - 1.5, len(colors))
    height, width = target.shape
    maps = np.empty((height, width), dtype=np.int8)
    maps[:, :width // 2] = port[:, None]
    maps[:, width // 2:] = starboard[:, None]

    fig = plt.figure(figsize=(16, 11), layout="constrained")
    grid = fig.add_gridspec(5, 2, height_ratios=(1, 1, 1, 1, 0.25))
    try:
        # Use the same row coordinates across the map and its two side strips.
        extent = (0, width, record["y_end"], record["y_start"])
        plots = [(inputs[0], "Intensity", "gray"), (target, "Ground truth", palette)]
        for col, (values, title, cmap) in enumerate(plots):
            axis = fig.add_subplot(grid[0, col])
            if col == 0:
                axis.imshow(values, cmap=cmap, vmin=0, vmax=1, extent=extent, aspect="auto")
            else:
                axis.imshow(values, cmap=cmap, norm=norm, extent=extent,
                            aspect="auto", interpolation="nearest")
            axis.axvline(width / 2, color="white", linestyle=":", linewidth=1)
            axis.set_title(title)

        strips = grid[1, 0].subgridspec(1, 2, wspace=0.1)
        for col, (side, values) in enumerate((("PORT", port), ("STBD", starboard))):
            axis = fig.add_subplot(strips[0, col])
            axis.imshow(values[:, None], cmap=palette, norm=norm, aspect="auto", interpolation="nearest",
                        extent=(0, 1, record["y_end"], record["y_start"]))
            axis.set_title(f"{side} first-return class")
            axis.set_xticks([])
        axis = fig.add_subplot(grid[1, 1])
        axis.imshow(maps, cmap=palette, norm=norm, extent=extent, aspect="auto", interpolation="nearest")
        axis.axvline(width / 2, color="white", linestyle=":", linewidth=1)
        axis.set_title("PORT ← camera hints → STBD")

        for index, class_id in enumerate(SOIL_IDS):
            axis = fig.add_subplot(grid[2 + index // 2, index % 2])
            binary = ListedColormap(("#f3f3f3", CLASS_COLORS[class_id]))
            axis.imshow(inputs[index + 1], cmap=binary, vmin=0, vmax=1,
                        extent=extent, aspect="auto", interpolation="nearest")
            axis.axvline(width / 2, color="black", linestyle=":", linewidth=1)
            axis.set_title(f"{CLASS_NAMES[class_id]} hint (0 or 1)")

        legend = fig.add_subplot(grid[4, :])
        legend.set_axis_off()
        legend.legend(handles=[Patch(color=color, label=name) for color, name in
                               zip(colors, ("unknown", *CLASS_NAMES))], loc="upper center", ncol=len(colors))
        fig.suptitle(f"{record['image_name']} · patch {record['patch_index']} · rows {record['y_start']}–{record['y_end'] - 1}")
        fig.savefig(output, dpi=145, format="png")
    finally:
        plt.close(fig)


def save_patch(output, base, camera, index, section, split_index, window_pixels):
    record = base.patch_metadata(index)
    inputs, _ = camera[index]
    port, starboard = camera.patch_hints(index)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_plot(output, inputs.numpy(), base.patch_labels(index), port, starboard, record)
    stats = {
        "dataset": section, "dataset_index": split_index, "patch": record,
        "window_pixels": window_pixels, **hint_statistics(port, starboard, record["y_start"]),
    }
    output.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"{section}[{split_index}]: {record['image_name']} {tuple(inputs.shape)}, {inputs.dtype} · {output}")


def check_patch(base, intensity, camera, index, patch_height, width=2400):
    old_image, _ = base[index]
    plain, target = intensity[index]
    inputs, guided_target = camera[index]
    if (
        inputs.shape != (5, patch_height, width) or guided_target.shape != (patch_height, width)
        or inputs.dtype != torch.float32 or guided_target.dtype != torch.int64
        or not torch.equal(plain, old_image) or not torch.equal(inputs[:1], plain)
        or not torch.equal(target, guided_target)
    ):
        raise ValueError(f"Dataset mismatch for {base.patch_metadata(index)}.")
    port, starboard = camera.patch_hints(index)
    half = inputs.shape[-1] // 2
    for hints, side in ((port, inputs[1:, :, :half]), (starboard, inputs[1:, :, half:])):
        expected = torch.from_numpy(np.asarray(SOIL_IDS)[:, None] == hints)[..., None]
        if not bool((side == expected).all()):
            raise ValueError(f"Hint channels do not match their source side for {base.patch_metadata(index)}.")


def main():
    parser = argparse.ArgumentParser(description="Inspect reference soil hints in the first-return window.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=Path("configs/split_v1.json"))
    parser.add_argument("--dataset", choices=("train", "validation"), default="validation")
    parser.add_argument("--patch-index", type=int, default=0)
    parser.add_argument("--window-pixels", type=int, default=DEFAULT_WINDOW_PIXELS)
    parser.add_argument("--output", type=Path, default=Path("outputs/camera_hints/patch.png"))
    parser.add_argument("--check-all", action="store_true", help="Audit complete images and preview both ends of each split.")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("--output must end in .png.")
    try:
        validate_window(args.window_pixels)
        split = load_split(args.split)
        image_root, mask_root, _ = load_paths(args.config)
        selected = split[args.dataset]
        if not 0 <= args.patch_index < len(selected):
            raise ValueError(f"{args.dataset} patch index is out of range ({len(selected)} patches).")
        train_count = len(split["train"])
        records = split["train"] + split["validation"] if args.check_all else [selected[args.patch_index]]
        base = SonarSegmentationDataset(image_root, mask_root, patch_height=split["patch_height"], patch_records=records)
        camera = CameraHintDataset(base, "camera_hint", args.window_pixels)
        index = 0
        if args.check_all:
            index = args.patch_index + (train_count if args.dataset == "validation" else 0)
            intensity = CameraHintDataset(base, "intensity")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            full = {}
            for name in split["image_names"]:
                full[name] = hint_statistics(*camera.image_hints(name))
                print(f"{name}: {json.dumps(full[name], ensure_ascii=False)}")
            (args.output.parent / f"{args.output.stem}_full_images.json").write_text(
                json.dumps({"window_pixels": args.window_pixels, "images": full}, indent=2) + "\n", encoding="utf-8"
            )
            for offset, section in ((0, "train"), (train_count, "validation")):
                for split_index in dict.fromkeys((0, len(split[section]) - 1)):
                    position = offset + split_index
                    check_patch(base, intensity, camera, position, split["patch_height"])
                    if position != index:
                        output = args.output.with_name(f"{args.output.stem}_{section}_{split_index:03d}.png")
                        save_patch(output, base, camera, position, section, split_index, args.window_pixels)
            print(f"Train and validation are disjoint: {train_count} train, {len(split['validation'])} validation, "
                  f"{len(split['gap'])} excluded gap patches.")
        save_patch(args.output, base, camera, index, args.dataset, args.patch_index, args.window_pixels)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
