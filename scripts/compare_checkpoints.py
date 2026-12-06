import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import BoundaryNorm, ListedColormap

from sonar_segmentation.datasets.sonar_dataset import SonarSegmentationDataset
from sonar_segmentation.datasets.split_io import load_split
from sonar_segmentation.evaluation.metrics import IGNORE_INDEX, NUM_CLASSES, summarize_segmentation_counts
from sonar_segmentation.models.unet import UNet

if __package__:
    from .inspect_annotations import CLASS_COLORS, CLASS_NAMES, load_paths
else:
    from inspect_annotations import CLASS_COLORS, CLASS_NAMES, load_paths


def load_checkpoint(path, device, base_channels):
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    model = UNet(in_channels=1, num_classes=NUM_CLASSES, base_channels=base_channels).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


@torch.inference_mode()
def evaluate_checkpoint(model, dataset, selected_patches, device):
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    predictions = {}
    ignored = 0
    for index in range(len(dataset)):
        image, target = selected_patches[index] if index in selected_patches else dataset[index]
        prediction = model(image.unsqueeze(0).to(device)).argmax(dim=1)[0].cpu().numpy()
        if index in selected_patches:
            predictions[index] = prediction.astype(np.uint8)

        target = target.numpy()
        valid = target != IGNORE_INDEX
        ignored += valid.size - np.count_nonzero(valid)
        pairs = NUM_CLASSES * target[valid] + prediction[valid]
        confusion += np.bincount(pairs, minlength=NUM_CLASSES**2).reshape(confusion.shape)

    if not confusion.any():
        raise ValueError(f"Validation has no pixels outside ignore_index={IGNORE_INDEX}.")
    tp = confusion.diagonal()
    counts = np.column_stack((tp, confusion.sum(axis=0) - tp, confusion.sum(axis=1) - tp))
    return confusion, summarize_segmentation_counts(counts, int(ignored)), predictions


def save_comparison(output, index, image, target, metadata, predictions, *, camera_hints=None):
    palette = ListedColormap(CLASS_COLORS)
    norm = BoundaryNorm(np.arange(len(CLASS_COLORS) + 1) - 0.5, palette.N)
    panels = [("Sonar image", image[0], "gray"), ("Ground truth", target, palette)]
    if camera_hints is not None:
        palette.set_bad("#a5a5a5")
        panels.append(("Correct camera hints (gray: unknown)", np.ma.masked_less(camera_hints, 0), palette))
    panels.extend((f"Prediction — {name}", prediction, palette) for name, prediction in predictions)
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 2.8 * len(panels)))
    try:
        for axis, (title, pixels, cmap) in zip(axes, panels):
            if cmap == "gray":
                axis.imshow(pixels, cmap=cmap, origin="upper")
            else:
                axis.imshow(pixels, cmap=cmap, norm=norm, interpolation="nearest", origin="upper")
            axis.set_title(title)
            axis.set_axis_off()
        fig.suptitle(
            f"Validation index {index} | image_name={metadata['image_name']} | "
            f"patch_index={metadata['patch_index']} | y_start={metadata['y_start']} | y_end={metadata['y_end']}"
        )
        fig.tight_layout()
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def save_confusion(output, label, confusion):
    fig, axis = plt.subplots(figsize=(7, 6))
    try:
        plot = axis.imshow(confusion, cmap="Blues")
        for row, column in np.ndindex(confusion.shape):
            count = confusion[row, column]
            color = "white" if count > confusion.max() / 2 else "black"
            axis.text(column, row, str(count), ha="center", va="center", color=color)
        ticks = range(NUM_CLASSES)
        axis.set(xticks=ticks, yticks=ticks, xlabel="Prediction", ylabel="Ground truth", title=label)
        axis.set_xticklabels(CLASS_NAMES[:NUM_CLASSES], rotation=30, ha="right")
        axis.set_yticklabels(CLASS_NAMES[:NUM_CLASSES])
        fig.colorbar(plot, ax=axis, label="Pixels")
        fig.tight_layout()
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def save_metrics_comparison(output, summaries):
    with (output / "metrics_comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("checkpoint", "class_id", "class_name", "dice", "iou"))
        for label, metrics in summaries.items():
            for class_id, scores in metrics["per_class"].items():
                writer.writerow((label, class_id, CLASS_NAMES[int(class_id)], scores["dice"], scores["iou"]))
            writer.writerow((label, "", "macro", metrics["macro_dice"], metrics["macro_iou"]))

    fig, axis = plt.subplots(figsize=(9, 5))
    try:
        centers = np.arange(NUM_CLASSES)
        width = 0.8 / len(summaries)
        for index, (label, metrics) in enumerate(summaries.items()):
            offset = (index - (len(summaries) - 1) / 2) * width
            dice = np.array([scores["dice"] for scores in metrics["per_class"].values()], dtype=float)
            axis.bar(centers + offset, dice, width, label=label)
        axis.set(xticks=centers, xticklabels=CLASS_NAMES[:NUM_CLASSES], ylabel="Dice", ylim=(0, 1))
        axis.legend()
        fig.tight_layout()
        fig.savefig(output / "metrics_comparison.png", dpi=150)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare U-Net checkpoints on a saved validation split.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--patch-indices", type=int, nargs="+", default=[0, 5, 10])
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if len(args.checkpoints) < 2:
        parser.error("--checkpoints requires at least two files.")
    if args.base_channels < 1:
        parser.error("--base-channels must be positive.")
    if len(set(args.patch_indices)) != len(args.patch_indices):
        parser.error("--patch-indices must not contain duplicates.")

    try:
        for path in args.checkpoints:
            if not path.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {path}")
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError(f"CUDA device {device} is unavailable.")
        split = load_split(args.split)
        image_root, mask_root, _ = load_paths(args.config)
        dataset = SonarSegmentationDataset(
            image_root, mask_root, patch_height=split["patch_height"], patch_records=split["validation"]
        )
        for index in args.patch_indices:
            if not 0 <= index < len(dataset):
                raise ValueError(f"Validation Dataset index {index} is out of range for {len(dataset)} patches.")

        selected_patches = {index: dataset[index] for index in args.patch_indices}
        summaries = {}
        selected_predictions = {index: [] for index in args.patch_indices}
        args.output.mkdir(parents=True, exist_ok=True)
        for path in args.checkpoints:
            label = path.stem
            suffix = 2
            while label in summaries:
                label = f"{path.stem}_{suffix}"
                suffix += 1
            model = load_checkpoint(path, device, args.base_channels)
            confusion, metrics, predictions = evaluate_checkpoint(model, dataset, selected_patches, device)
            del model

            summaries[label] = metrics
            for index, prediction in predictions.items():
                selected_predictions[index].append((label, prediction))
            save_confusion(args.output / f"confusion_{label}.png", label, confusion)
            print(
                f"{label} ({path}): {len(dataset)} validation patches | "
                f"macro Dice {metrics['macro_dice']:.4f} | macro IoU {metrics['macro_iou']:.4f}"
            )

        for index, (image, target) in selected_patches.items():
            save_comparison(
                args.output / f"comparison_patch_{index:03d}.png",
                index, image.numpy(), target.numpy(), dataset.patch_metadata(index), selected_predictions[index],
            )
        save_metrics_comparison(args.output, summaries)
        print(f"Saved comparison: {args.output}")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
