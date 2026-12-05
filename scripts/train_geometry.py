import argparse
import csv
import hashlib
import json
import math
import random
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch
from torch.utils.data import DataLoader

from sonar_segmentation.datasets.geometry import (
    MODES, RANGE_M, SOIL_IDS, SOIL_IGNORE_INDEX, GeometryDataset, original_prediction,
)
from sonar_segmentation.datasets.sonar_dataset import SonarSegmentationDataset
from sonar_segmentation.datasets.split_io import load_split
from sonar_segmentation.models.unet import UNet

if __package__:
    from .inspect_annotations import CLASS_NAMES, REPO_ROOT, load_paths
    from .overfit_one_patch import save_prediction
    from .train import run_epoch, save_epoch_plot
else:
    from inspect_annotations import CLASS_NAMES, REPO_ROOT, load_paths
    from overfit_one_patch import save_prediction
    from train import run_epoch, save_epoch_plot


METRIC_RULE = "global_soil_counts_exclude_absent_classes_v1"
EPOCH_OPTIONS = {"num_classes": len(SOIL_IDS), "ignore_index": SOIL_IGNORE_INDEX}


def split_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def soil_metrics(metrics):
    return metrics | {
        "per_class": {
            str(class_id): {"name": CLASS_NAMES[class_id], **metrics["per_class"][str(class_id - 1)]}
            for class_id in SOIL_IDS
        }
    }


def train_geometry(model, train_loader, val_loader, device, epochs, lr, output):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    best_loss = math.inf
    best_dice = -math.inf
    best_loss_epoch = best_dice_epoch = None
    best_metrics = None
    fields = ("epoch", "train_loss", "val_loss", "macro_dice", "macro_iou")
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            train_loss, _ = run_epoch(model, train_loader, device, f"Train {epoch}/{epochs}", optimizer, **EPOCH_OPTIONS)
            val_loss, metrics = run_epoch(model, val_loader, device, f"Validation {epoch}/{epochs}", **EPOCH_OPTIONS)
            dice, iou = metrics["macro_dice"], metrics["macro_iou"]
            row = dict(zip(fields, (epoch, train_loss, val_loss, dice, iou)))
            history.append(row)
            writer.writerow(row)
            file.flush()
            print(f"Epoch {epoch}: train loss {train_loss:.6f}, val loss {val_loss:.6f}, macro Dice {dice:.4f}, macro IoU {iou:.4f}")
            if val_loss < best_loss:
                best_loss, best_loss_epoch = val_loss, epoch
                torch.save(model.state_dict(), output / "best_loss.pt")
            if dice > best_dice:
                best_dice, best_dice_epoch = dice, epoch
                best_metrics = soil_metrics(metrics)
                torch.save(model.state_dict(), output / "best_dice.pt")
            save_epoch_plot(history, ("train_loss", "val_loss"), "CrossEntropyLoss", output / "loss.png")
            save_epoch_plot(history, ("macro_dice", "macro_iou"), "Score", output / "metrics.png")

    torch.save(model.state_dict(), output / "last.pt")
    (output / "best_metrics.json").write_text(
        json.dumps(best_metrics | {"best_loss_epoch": best_loss_epoch, "best_dice_epoch": best_dice_epoch},
                   indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    model.load_state_dict(torch.load(output / "best_dice.pt", map_location=device, weights_only=True))
    model.eval()
    data = val_loader.dataset
    image, _ = data[0]
    labels = data.base.patch_labels(0)
    with torch.inference_mode():
        prediction = model(image.unsqueeze(0).to(device)).argmax(dim=1)[0].cpu().numpy()
    save_prediction(image[0].numpy(), labels, original_prediction(prediction, labels), output / "prediction.png")


def first_supervised_batch(dataset):
    for index in range(len(dataset)):
        image, target = dataset[index]
        if (target != SOIL_IGNORE_INDEX).any():
            return [(image.unsqueeze(0), target.unsqueeze(0))]
    raise ValueError("No supervised soil pixels in this split.")


def main():
    parser = argparse.ArgumentParser(description="Train a soil-only U-Net on the existing spatial split.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=REPO_ROOT / "configs/split_v1.json")
    parser.add_argument("--geometry-mode", choices=MODES, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true", help="Run one training step and one validation forward.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.base_channels) < 1:
        parser.error("--epochs, --batch-size and --base-channels must be positive.")
    if not math.isfinite(args.lr) or args.lr <= 0 or not 0 <= args.seed < 2**32:
        parser.error("--lr must be finite and positive and --seed must fit uint32.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    try:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError(f"CUDA device {device} is unavailable.")
        split = load_split(args.split)
        image_root, mask_root, _ = load_paths(args.config)
        datasets = [
            GeometryDataset(
                SonarSegmentationDataset(image_root, mask_root, patch_height=split["patch_height"],
                                         patch_records=split[section]),
                args.geometry_mode,
            )
            for section in ("train", "validation")
        ]
        channels = 1 + len(MODES[args.geometry_mode])
        model = UNet(in_channels=channels, num_classes=len(SOIL_IDS), base_channels=args.base_channels).to(device)
        print(f"{args.geometry_mode}: {len(datasets[0])} train, {len(datasets[1])} validation, {len(split['gap'])} gap")
        if args.check_only:
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
            loss, _ = run_epoch(model, first_supervised_batch(datasets[0]), device, "Train check", optimizer, **EPOCH_OPTIONS)
            val_loss, metrics = run_epoch(model, first_supervised_batch(datasets[1]), device, "Validation check", **EPOCH_OPTIONS)
            print(f"Train loss {loss:.6f}, val loss {val_loss:.6f}, macro Dice {metrics['macro_dice']:.4f}, macro IoU {metrics['macro_iou']:.4f}")
            return

        output_root = REPO_ROOT / "outputs" / "geometry"
        output_root.mkdir(parents=True, exist_ok=True)
        output = Path(mkdtemp(prefix=f"{args.geometry_mode}_{datetime.now():%Y%m%d_%H%M%S}_", dir=output_root))
        config = vars(args) | {
            "config": str(args.config.resolve()), "split": str(args.split.resolve()),
            "split_sha256": split_digest(args.split), "in_channels": channels,
            "class_ids": list(SOIL_IDS), "range_m": RANGE_M, "metric_rule": METRIC_RULE,
            "torch_version": torch.__version__, "cuda_version": torch.version.cuda, **EPOCH_OPTIONS,
        }
        (output / "run_config.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Run directory: {output}", flush=True)
        train_loader = DataLoader(datasets[0], batch_size=args.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(datasets[1], batch_size=args.batch_size, shuffle=False, num_workers=0)
        train_geometry(model, train_loader, val_loader, device, args.epochs, args.lr, output)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
