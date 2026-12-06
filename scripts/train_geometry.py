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

from sonar_segmentation.datasets.augmentations import (
    DEFAULT_BRIGHTNESS_MAX_DELTA, AugmentedDataset, augmentation_config,
)
from sonar_segmentation.datasets.camera_hints import DEFAULT_WINDOW_PIXELS, CameraHintDataset, hint_class_map
from sonar_segmentation.datasets.geometry import (
    MODES, RANGE_M, SOIL_IDS, SOIL_IGNORE_INDEX, GeometryDataset, original_prediction,
)
from sonar_segmentation.datasets.sonar_dataset import SonarSegmentationDataset
from sonar_segmentation.datasets.split_io import load_split
from sonar_segmentation.models.unet import UNet

if __package__:
    from .inspect_camera_hints import check_patch
    from .inspect_annotations import CLASS_NAMES, REPO_ROOT, load_paths
    from .overfit_one_patch import save_prediction
    from .train import run_epoch, save_epoch_plot
else:
    from inspect_camera_hints import check_patch
    from inspect_annotations import CLASS_NAMES, REPO_ROOT, load_paths
    from overfit_one_patch import save_prediction
    from train import run_epoch, save_epoch_plot


INPUT_CHANNELS = {mode: 1 + len(channels) for mode, channels in MODES.items()} | {"camera_hint": 5}
ETA_MIN = 0.00002
METRIC_RULE = "global_soil_counts_exclude_absent_classes_v1"
EPOCH_OPTIONS = {"num_classes": len(SOIL_IDS), "ignore_index": SOIL_IGNORE_INDEX}


def split_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def soil_metrics(metrics):
    if "changed_soil" in metrics:
        metrics = metrics | {"changed_soil": soil_metrics(metrics["changed_soil"])}
    return metrics | {
        "per_class": {
            str(class_id): {"name": CLASS_NAMES[class_id], **metrics["per_class"][str(class_id - 1)]}
            for class_id in SOIL_IDS
        }
    }


def build_scheduler(optimizer, epochs, enabled):
    if enabled:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=ETA_MIN)
    return None


def experiment_variant(scheduler, augment):
    return {
        (False, False): "control", (True, False): "scheduler",
        (False, True): "augmentation", (True, True): "scheduler_aug",
    }[scheduler, augment]


def run_prefix(geometry_mode, variant, timestamp):
    return f"{geometry_mode}_{variant}_{timestamp}_"


def configure_datasets(train_dataset, val_dataset, augment, seed, brightness_max_delta=DEFAULT_BRIGHTNESS_MAX_DELTA):
    if augment:
        train_dataset = AugmentedDataset(train_dataset, seed, brightness_max_delta)
    return train_dataset, val_dataset


def train_geometry(model, train_loader, val_loader, device, epochs, lr, output, *, use_scheduler=False):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = build_scheduler(optimizer, epochs, use_scheduler)
    history = []
    best_loss = math.inf
    best_dice = -math.inf
    best_loss_epoch = best_dice_epoch = None
    best_metrics = None
    fields = ("epoch", "train_loss", "val_loss", "macro_dice", "macro_iou", "lr")
    camera = getattr(val_loader.dataset, "mode", None) == "camera_hint"
    validation_options = EPOCH_OPTIONS.copy()
    if camera:
        fields += ("changed_soil_macro_dice",)
        validation_options["changed_targets"] = val_loader.dataset.changed_soil_targets
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            epoch_lr = optimizer.param_groups[0]["lr"]
            train_loss, _ = run_epoch(model, train_loader, device, f"Train {epoch}/{epochs}", optimizer, **EPOCH_OPTIONS)
            val_loss, metrics = run_epoch(model, val_loader, device, f"Validation {epoch}/{epochs}", **validation_options)
            dice, iou = metrics["macro_dice"], metrics["macro_iou"]
            row = dict(zip(fields, (epoch, train_loss, val_loss, dice, iou, epoch_lr)))
            if camera:
                row["changed_soil_macro_dice"] = metrics["changed_soil_macro_dice"]
                print_changed_soil(metrics)
            history.append(row)
            writer.writerow(row)
            file.flush()
            print(f"Epoch {epoch}: train loss {train_loss:.6f}, val loss {val_loss:.6f}, macro Dice {dice:.4f}, macro IoU {iou:.4f}, lr {epoch_lr:.8g}")
            if val_loss < best_loss:
                best_loss, best_loss_epoch = val_loss, epoch
                torch.save(model.state_dict(), output / "best_loss.pt")
            if dice > best_dice:
                best_dice, best_dice_epoch = dice, epoch
                best_metrics = soil_metrics(metrics)
                torch.save(model.state_dict(), output / "best_dice.pt")
            save_epoch_plot(history, ("train_loss", "val_loss"), "CrossEntropyLoss", output / "loss.png")
            metric_fields = ("macro_dice", "macro_iou")
            if camera:
                metric_fields += ("changed_soil_macro_dice",)
            save_epoch_plot(history, metric_fields, "Score", output / "metrics.png")
            if scheduler is not None:
                scheduler.step()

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
    visual_options = {"camera_hints": hint_class_map(image[1:].numpy())} if camera else {}
    save_prediction(image[0].numpy(), labels, original_prediction(prediction, labels),
                    output / "prediction.png", **visual_options)


def first_supervised_batch(dataset, channels, height):
    for index in range(len(dataset)):
        image, target = dataset[index]
        if (image.shape != (channels, height, target.shape[-1]) or target.shape[0] != height
                or image.dtype != torch.float32 or target.dtype != torch.int64
                or not ((image >= 0) & (image <= 1)).all()
                or not ((target == SOIL_IGNORE_INDEX) | ((target >= 0) & (target < len(SOIL_IDS)))).all()):
            raise ValueError(f"Invalid image or target in patch {index}: {tuple(image.shape)}, {tuple(target.shape)}.")
        if (target != SOIL_IGNORE_INDEX).any():
            print(f"Checked patch {index}: image {tuple(image.shape)}, target {tuple(target.shape)}")
            return index, [(image.unsqueeze(0), target.unsqueeze(0))]
    raise ValueError("No supervised soil pixels in this split.")


def print_changed_soil(metrics):
    value = metrics["changed_soil_macro_dice"]
    print(f"Changed-soil macro Dice: {value:.4f}" if value is not None
          else "Changed-soil macro Dice: n/a (no eligible pixels)")


def main():
    parser = argparse.ArgumentParser(description="Train a soil-only U-Net on the existing spatial split.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=REPO_ROOT / "configs/split_v1.json")
    parser.add_argument("--geometry-mode", choices=INPUT_CHANNELS, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true", help="Run one training step and one validation forward.")
    parser.add_argument("--scheduler", action="store_true", help="Enable cosine LR annealing.")
    parser.add_argument("--augment", action="store_true", help="Augment training patches in any geometry mode.")
    parser.add_argument("--brightness-max-delta", type=int, default=DEFAULT_BRIGHTNESS_MAX_DELTA)
    parser.add_argument("--output", type=Path, help="New directory for this training run.")
    args = parser.parse_args()
    if not 0 <= args.brightness_max_delta <= 255:
        parser.error("--brightness-max-delta must be in [0, 255].")
    if args.scheduler and args.lr < ETA_MIN:
        parser.error(f"--lr must be at least {ETA_MIN} when using --scheduler.")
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
        camera = args.geometry_mode == "camera_hint"
        datasets = []
        for section in ("train", "validation"):
            base = SonarSegmentationDataset(image_root, mask_root, patch_height=split["patch_height"],
                                            patch_records=split[section])
            if camera:
                dataset = CameraHintDataset(base, "camera_hint")
                if args.check_only:
                    intensity = CameraHintDataset(base)
                    for index in dict.fromkeys((0, len(base) - 1)):
                        width = base.patch_labels(index).shape[1]
                        check_patch(base, intensity, dataset, index, split["patch_height"], width)
                datasets.append(dataset)
            else:
                datasets.append(GeometryDataset(base, args.geometry_mode))
        datasets = configure_datasets(*datasets, args.augment, args.seed, args.brightness_max_delta)
        variant = experiment_variant(args.scheduler, args.augment)
        channels = INPUT_CHANNELS[args.geometry_mode]
        model = UNet(in_channels=channels, num_classes=len(SOIL_IDS), base_channels=args.base_channels).to(device)
        print(f"{args.geometry_mode}: {len(datasets[0])} train, {len(datasets[1])} validation, {len(split['gap'])} gap")
        if args.check_only:
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
            scheduler = build_scheduler(optimizer, args.epochs, args.scheduler)
            height = split["patch_height"]
            _, train_batch = first_supervised_batch(datasets[0], channels, height)
            val_index, val_batch = first_supervised_batch(datasets[1], channels, height)
            loss, _ = run_epoch(model, train_batch, device, "Train check", optimizer, **EPOCH_OPTIONS)
            validation_options = EPOCH_OPTIONS.copy()
            if camera:
                validation_options["changed_targets"] = lambda start, targets: datasets[1].changed_soil_targets(
                    val_index + start, targets
                )
            val_loss, metrics = run_epoch(model, val_batch, device, "Validation check", **validation_options)
            if camera:
                print_changed_soil(metrics)
            if scheduler is not None:
                scheduler.step()
            print(f"{variant}: learning rate after check {optimizer.param_groups[0]['lr']:.8g}")
            print(f"Train loss {loss:.6f}, val loss {val_loss:.6f}, macro Dice {metrics['macro_dice']:.4f}, macro IoU {metrics['macro_iou']:.4f}")
            return

        if args.output is None:
            output_root = REPO_ROOT / "outputs" / "geometry"
            output_root.mkdir(parents=True, exist_ok=True)
            output = Path(mkdtemp(prefix=run_prefix(args.geometry_mode, variant, datetime.now().strftime("%Y%m%d_%H%M%S")), dir=output_root))
        else:
            output = args.output.resolve()
            output.mkdir(parents=True, exist_ok=False)
        config = vars(args) | {
            "variant": variant,
            "scheduler_type": "CosineAnnealingLR" if args.scheduler else None,
            "eta_min": ETA_MIN,
            "augmentation": args.augment,
            "augmentation_parameters": augmentation_config(args.brightness_max_delta),
            "output": str(output),
            "config": str(args.config.resolve()), "split": str(args.split.resolve()),
            "split_sha256": split_digest(args.split), "in_channels": channels,
            "class_ids": list(SOIL_IDS), "range_m": RANGE_M, "metric_rule": METRIC_RULE,
            "torch_version": torch.__version__, "cuda_version": torch.version.cuda, **EPOCH_OPTIONS,
        }
        if camera:
            config["camera_window_pixels"] = DEFAULT_WINDOW_PIXELS
        (output / "run_config.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Run directory: {output}", flush=True)
        train_loader = DataLoader(datasets[0], batch_size=args.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(datasets[1], batch_size=args.batch_size, shuffle=False, num_workers=0)
        train_geometry(model, train_loader, val_loader, device, args.epochs, args.lr, output,
                       use_scheduler=args.scheduler)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
