import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from sonar_segmentation.datasets.geometry import MODES, RANGE_M, SOIL_IDS, SOIL_IGNORE_INDEX, GeometryDataset, original_prediction
from sonar_segmentation.datasets.sonar_dataset import SonarSegmentationDataset
from sonar_segmentation.datasets.split_io import load_split
from sonar_segmentation.models.unet import UNet

if __package__:
    from .compare_checkpoints import save_comparison
    from .inspect_annotations import CLASS_NAMES, load_paths
    from .train_geometry import METRIC_RULE, split_digest
else:
    from compare_checkpoints import save_comparison
    from inspect_annotations import CLASS_NAMES, load_paths
    from train_geometry import METRIC_RULE, split_digest

import matplotlib.pyplot as plt


def read_run(run, expected_split):
    config = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    expected = {
        "num_classes": len(SOIL_IDS), "class_ids": list(SOIL_IDS),
        "ignore_index": SOIL_IGNORE_INDEX, "metric_rule": METRIC_RULE,
        "split_sha256": expected_split, "range_m": RANGE_M,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"{run}: incompatible {key}; expected {value!r}. Old five-class runs cannot be compared here.")
    mode = config.get("geometry_mode")
    if mode not in MODES or config.get("in_channels") != 1 + len(MODES[mode]):
        raise ValueError(f"{run}: invalid geometry mode or channel count.")
    metrics = json.loads((run / "best_metrics.json").read_text(encoding="utf-8"))
    if set(metrics["per_class"]) != {str(class_id) for class_id in SOIL_IDS}:
        raise ValueError(f"{run}: expected metrics for original soil classes 1–4.")
    return config, metrics


def save_tables(output, summaries):
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("run", "mode", "macro_dice", "macro_iou", "best_loss_epoch", "best_dice_epoch"))
        for label, config, metrics in summaries:
            writer.writerow((label, config["geometry_mode"], metrics["macro_dice"], metrics["macro_iou"],
                             metrics["best_loss_epoch"], metrics["best_dice_epoch"]))
            print(f"{label}: Dice {metrics['macro_dice']:.4f}, IoU {metrics['macro_iou']:.4f}; "
                  f"best loss epoch {metrics['best_loss_epoch']}, best Dice epoch {metrics['best_dice_epoch']}")

    with (output / "per_class.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("run", "class_id", "class_name", "dice", "iou"))
        for label, _, metrics in summaries:
            for class_id in SOIL_IDS:
                scores = metrics["per_class"][str(class_id)]
                writer.writerow((label, class_id, CLASS_NAMES[class_id], scores["dice"], scores["iou"]))

    fig, axis = plt.subplots(figsize=(10, 5))
    try:
        centers = np.arange(len(SOIL_IDS))
        width = 0.8 / len(summaries)
        for index, (label, _, metrics) in enumerate(summaries):
            offset = (index - (len(summaries) - 1) / 2) * width
            scores = [metrics["per_class"][str(class_id)]["dice"] for class_id in SOIL_IDS]
            axis.bar(centers + offset, np.array(scores, dtype=float), width, label=label)
        axis.set(xticks=centers, xticklabels=[CLASS_NAMES[index] for index in SOIL_IDS], ylabel="Dice", ylim=(0, 1))
        axis.legend()
        fig.tight_layout()
        fig.savefig(output / "dice_comparison.png", dpi=150)
    finally:
        plt.close(fig)


@torch.inference_mode()
def compare_predictions(args, split, runs, summaries):
    available = []
    for run, (label, config, _) in zip(runs, summaries):
        path = run / "best_dice.pt"
        if path.is_file():
            available.append((path, label, config))
        else:
            print(f"Warning: missing {path}; omitting its prediction.")
    if len(available) < 2:
        print("Need at least two available checkpoints for visual comparison.")
        return

    records = split["validation"]
    if len(set(args.patch_indices)) != len(args.patch_indices) or any(
        not 0 <= index < len(records) for index in args.patch_indices
    ):
        raise ValueError("Provide unique patch indices within the validation Dataset.")
    image_root, mask_root, _ = load_paths(args.config)
    base = SonarSegmentationDataset(
        image_root, mask_root, patch_height=split["patch_height"],
        patch_records=[records[index] for index in args.patch_indices],
    )
    device = torch.device(args.device)
    predictions = [[] for _ in args.patch_indices]
    for path, label, config in available:
        dataset = GeometryDataset(base, config["geometry_mode"])
        model = UNet(in_channels=config["in_channels"], num_classes=len(SOIL_IDS),
                     base_channels=config["base_channels"]).to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        model.eval()
        for index in range(len(base)):
            inputs, _ = dataset[index]
            prediction = model(inputs.unsqueeze(0).to(device)).argmax(1)[0].cpu().numpy()
            predictions[index].append((label, original_prediction(prediction, base.patch_labels(index))))
        del model

    for offset, index in enumerate(args.patch_indices):
        image, _ = base[offset]
        save_comparison(args.output / f"comparison_patch_{index:03d}.png", index, image.numpy(),
                        base.patch_labels(offset), base.patch_metadata(offset), predictions[offset])


def main():
    parser = argparse.ArgumentParser(description="Compare compatible completed geometry experiments.")
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=Path("configs/split_v1.json"))
    parser.add_argument("--config", type=Path, help="Dataset paths for optional prediction comparisons.")
    parser.add_argument("--patch-indices", type=int, nargs="+", default=[0, 5, 10])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if len(args.runs) < 2 or len({run.resolve() for run in args.runs}) != len(args.runs):
        parser.error("--runs requires at least two distinct run directories.")
    try:
        split = load_split(args.split)
        digest = split_digest(args.split)
        names = [run.name for run in args.runs]
        summaries = [
            (run.name if names.count(run.name) == 1 else str(run.resolve()), *read_run(run, digest))
            for run in args.runs
        ]
        args.output.mkdir(parents=True, exist_ok=True)
        save_tables(args.output, summaries)
        if args.config is not None:
            compare_predictions(args, split, args.runs, summaries)
        print(f"Saved comparison: {args.output}")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
