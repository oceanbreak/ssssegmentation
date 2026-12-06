import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from sonar_segmentation.datasets.camera_hints import DEFAULT_WINDOW_PIXELS, CameraHintDataset, hint_class_map
from sonar_segmentation.datasets.geometry import SOIL_IDS, SOIL_IGNORE_INDEX, original_prediction, soil_target
from sonar_segmentation.datasets.sonar_dataset import SonarSegmentationDataset
from sonar_segmentation.datasets.split_io import load_split
from sonar_segmentation.models.unet import UNet

if __package__:
    from .compare_checkpoints import save_comparison
    from .inspect_annotations import CLASS_NAMES, REPO_ROOT, load_paths
    from .train import run_epoch
    from .train_geometry import EPOCH_OPTIONS, soil_metrics, split_digest
else:
    from compare_checkpoints import save_comparison
    from inspect_annotations import CLASS_NAMES, REPO_ROOT, load_paths
    from train import run_epoch
    from train_geometry import EPOCH_OPTIONS, soil_metrics, split_digest


MODES = ("correct_hints", "zero_hints", "swapped_mud_sand")
BASELINE = "intensity_baseline"


def ablate_inputs(inputs, mode):
    """Transform a batched input without writing to Dataset tensors."""
    if inputs.ndim != 4 or inputs.shape[1] != 5:
        raise ValueError(f"Expected (batch, 5, height, width), got {tuple(inputs.shape)}.")
    if mode == "correct_hints":
        return inputs
    if mode == BASELINE:
        return inputs[:, :1]
    if mode == "zero_hints":
        result = inputs.clone()
        result[:, 1:] = 0
        return result
    if mode == "swapped_mud_sand":
        return inputs[:, [0, 3, 2, 1, 4]]
    raise ValueError(f"Unknown ablation mode: {mode!r}")


def fixed_changed_masks(dataset):
    """Cache only boolean masks, using source hints and source window coordinates."""
    masks = []
    for index in range(len(dataset)):
        _, labels = dataset.base[index]
        target = soil_target(labels).unsqueeze(0).numpy()
        subset = dataset.changed_soil_targets(index, target)[0]
        mask = subset != SOIL_IGNORE_INDEX
        mask.setflags(write=False)
        masks.append(mask)
    return masks


def load_weights(path, device, in_channels, base_channels):
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    model = UNet(in_channels=in_channels, num_classes=len(SOIL_IDS), base_channels=base_channels)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def evaluate_mode(model, dataset, masks, mode, device):
    def batches():
        for index in range(len(dataset)):
            inputs, target = dataset[index]
            yield ablate_inputs(inputs.unsqueeze(0), mode), target.unsqueeze(0)

    def filter_targets(start, targets):
        return np.stack([
            np.where(masks[start + offset], target, SOIL_IGNORE_INDEX)
            for offset, target in enumerate(targets)
        ])

    def check_logits(_module, _inputs, logits):
        if not torch.isfinite(logits).all():
            raise ValueError(f"{mode}: non-finite logits on validation.")

    # Use the same loss and global TP/FP/FN aggregation as training validation.
    with model.register_forward_hook(check_logits):
        loss, metrics = run_epoch(model, batches(), device, mode, changed_targets=filter_targets, **EPOCH_OPTIONS)
    scored = soil_metrics(metrics)
    for result in (scored, scored["changed_soil"]):
        result["evaluated_pixels_by_class"] = {
            class_id: scores["tp"] + scores["fn"] for class_id, scores in result["per_class"].items()
        }
        result["evaluated_pixels"] = sum(result["evaluated_pixels_by_class"].values())
    return {
        "validation_loss": loss,
        **scored,
        "changed_soil_macro_iou": scored["changed_soil"]["macro_iou"],
    }


@torch.inference_mode()
def predict_sample(model, inputs, labels, mode, device):
    logits = model(ablate_inputs(inputs.unsqueeze(0), mode).to(device))
    if not torch.isfinite(logits).all():
        raise ValueError(f"Non-finite logits in the selected patch for {mode}.")
    return original_prediction(logits.argmax(dim=1)[0].cpu().numpy(), labels)


def save_scores(output, results):
    fields = ("validation_loss", "macro_dice", "macro_iou", "changed_soil_macro_dice", "changed_soil_macro_iou")
    rows = []
    for mode, scores in results.items():
        row = {"mode": mode, **{key: scores[key] for key in fields},
               "evaluated_pixels": scores["evaluated_pixels"],
               "changed_soil_evaluated_pixels": scores["changed_soil"]["evaluated_pixels"]}
        for class_id, per_class in scores["per_class"].items():
            name = CLASS_NAMES[int(class_id)].replace(" ", "_")
            row[f"dice_{name}"] = per_class["dice"]
            row[f"iou_{name}"] = per_class["iou"]
            row[f"changed_soil_pixels_{name}"] = scores["changed_soil"]["evaluated_pixels_by_class"][class_id]
        rows.append(row)
    with (output / "ablation_comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(2, 1, figsize=(11, 9), layout="constrained")
    try:
        labels = [mode.replace("_", " ") for mode in results]
        positions = np.arange(len(results))
        axes[0].bar(positions - 0.18, [row["macro_dice"] for row in rows], width=0.36, label="Macro Dice")
        axes[0].bar(positions + 0.18, np.asarray([row["changed_soil_macro_dice"] for row in rows], dtype=float),
                    width=0.36, label="Changed-soil macro Dice")
        axes[0].set(xticks=positions, xticklabels=labels, ylim=(0, 1), ylabel="Dice")
        axes[0].legend()

        classes = np.arange(len(SOIL_IDS))
        width = 0.8 / len(results)
        for index, (label, scores) in enumerate(zip(labels, results.values())):
            dice = [scores["per_class"][str(class_id)]["dice"] for class_id in SOIL_IDS]
            offset = (index - (len(results) - 1) / 2) * width
            axes[1].bar(classes + offset, np.asarray(dice, dtype=float), width=width, label=label)
        axes[1].set(xticks=classes, xticklabels=[CLASS_NAMES[i] for i in SOIL_IDS], ylim=(0, 1), ylabel="Per-class Dice")
        axes[1].legend(ncol=2)
        fig.savefig(output / "ablation_metrics.png", dpi=150)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained Camera-guided U-Net with modified hints.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=REPO_ROOT / "configs/split_v1.json")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, help="New directory for these evaluation results.")
    parser.add_argument("--patch-index", type=int, default=0, help="Index within the validation Dataset.")
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.base_channels < 1 or not 0 <= args.seed < 2**32:
        parser.error("Expected positive --base-channels and a uint32 --seed.")
    try:
        for path in (args.checkpoint, args.baseline_checkpoint):
            if path is not None and not path.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {path}")
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError(f"CUDA device {device} is unavailable.")
        torch.manual_seed(args.seed)
        split = load_split(args.split)
        image_root, mask_root, _ = load_paths(args.config)
        records = split["validation"]
        if not 0 <= args.patch_index < len(records):
            raise ValueError(f"Validation patch index out of range ({len(records)} patches).")
        if args.output is not None and args.output.exists():
            raise FileExistsError(f"Output directory already exists: {args.output}")

        base = SonarSegmentationDataset(image_root, mask_root, patch_height=split["patch_height"], patch_records=records)
        dataset = CameraHintDataset(base, "camera_hint", DEFAULT_WINDOW_PIXELS)
        masks = fixed_changed_masks(dataset)
        inputs, _ = dataset[args.patch_index]
        target = base.patch_labels(args.patch_index)
        model = load_weights(args.checkpoint, device, 5, args.base_channels)
        results = {}
        predictions = []
        print(f"Evaluating {len(dataset)} validation patches with a fixed changed-soil mask.", flush=True)
        for mode in MODES:
            results[mode] = evaluate_mode(model, dataset, masks, mode, device)
            predictions.append((mode, predict_sample(model, inputs, target, mode, device)))
        del model
        if args.baseline_checkpoint is not None:
            model = load_weights(args.baseline_checkpoint, device, 1, args.base_channels)
            results[BASELINE] = evaluate_mode(model, dataset, masks, BASELINE, device)
            predictions.append((BASELINE, predict_sample(model, inputs, target, BASELINE, device)))
        else:
            print("Intensity baseline skipped: --baseline-checkpoint was not supplied.")

        if args.output is None:
            parent = REPO_ROOT / "outputs/camera_ablation"
            parent.mkdir(parents=True, exist_ok=True)
            output = Path(mkdtemp(prefix=f"ablation_{datetime.now():%Y%m%d_%H%M%S}_", dir=parent))
        else:
            output = args.output.resolve()
            output.mkdir(parents=True, exist_ok=False)

        config = {
            "checkpoint": str(args.checkpoint.resolve()),
            "baseline_checkpoint": str(args.baseline_checkpoint.resolve()) if args.baseline_checkpoint else None,
            "baseline_evaluated": args.baseline_checkpoint is not None,
            "split": str(args.split.resolve()), "split_sha256": split_digest(args.split),
            "modes": list(results), "validation_patches": len(dataset),
            "patch_index": args.patch_index, "patch": records[args.patch_index],
            "base_channels": args.base_channels, "camera_in_channels": 5, "baseline_in_channels": 1,
            "num_classes": len(SOIL_IDS), "ignore_index": SOIL_IGNORE_INDEX,
            "window_pixels": DEFAULT_WINDOW_PIXELS, "seed": args.seed, "device": str(device),
        }
        for name, data in (("ablation_config.json", config),
                           ("ablation_metrics.json", {"config": config, "results": results})):
            (output / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        save_scores(output, results)
        save_comparison(output / "ablation_predictions.png", args.patch_index, inputs[:1].numpy(), target,
                        records[args.patch_index], predictions, camera_hints=hint_class_map(inputs[1:].numpy()))
        print(f"{'Mode':24} {'Loss':>8} {'Dice':>8} {'IoU':>8} {'Changed Dice':>14} {'Changed IoU':>14}")
        for mode, scores in results.items():
            changed_dice, changed_iou = [f"{value:.4f}" if value is not None else "n/a" for value in
                                         (scores["changed_soil_macro_dice"], scores["changed_soil_macro_iou"])]
            print(f"{mode:24} {scores['validation_loss']:8.4f} {scores['macro_dice']:8.4f} "
                  f"{scores['macro_iou']:8.4f} {changed_dice:>14} {changed_iou:>14}")
        print(f"Saved: {output}")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
