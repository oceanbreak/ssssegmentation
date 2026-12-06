import argparse
import csv
import json
import math
import random
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from sonar_segmentation.datasets.sonar_dataset import SonarSegmentationDataset
from sonar_segmentation.datasets.split_io import load_split
from sonar_segmentation.evaluation.metrics import (
    IGNORE_INDEX,
    NUM_CLASSES,
    segmentation_counts,
    summarize_segmentation_counts,
)
from sonar_segmentation.models.unet import UNet

if __package__:
    from .inspect_annotations import REPO_ROOT, load_paths
    from .overfit_one_patch import save_prediction
else:
    from inspect_annotations import REPO_ROOT, load_paths
    from overfit_one_patch import save_prediction


def run_epoch(model, loader, device, description, optimizer=None, *,
              num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX, changed_targets=None):
    """Return the pixel-weighted loss and, for validation, global metrics."""
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss(ignore_index=ignore_index, reduction="sum")
    total_loss = 0.0
    total_valid = 0
    ignored = 0
    counts = np.zeros((num_classes, 3), dtype=np.int64)

    if changed_targets is not None:
        if training:
            raise ValueError("Changed-soil metrics require unaugmented validation batches.")
        changed_counts = np.zeros_like(counts)
        changed_ignored = 0
        next_sample = 0

    with torch.inference_mode(not training), tqdm(loader, desc=description, unit="batch") as progress:
        for batch_index, (images, masks) in enumerate(progress, start=1):
            valid = int((masks != ignore_index).sum().item())
            ignored += masks.numel() - valid
            if changed_targets is not None:
                start_sample = next_sample
                next_sample += len(masks)
                if valid == 0:
                    changed_ignored += masks.numel()
            if valid == 0:
                continue

            images, masks = images.to(device), masks.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(images)
            summed_loss = criterion(logits, masks)
            batch_loss = summed_loss.item()
            if not math.isfinite(batch_loss):
                raise ValueError(f"{description}: non-finite loss in batch {batch_index}.")

            if training:
                (summed_loss / valid).backward()
                optimizer.step()
            else:
                prediction = logits.argmax(dim=1).cpu().numpy()
                target = masks.cpu().numpy()
                batch_counts, _ = segmentation_counts(prediction, target, num_classes, ignore_index)
                counts += batch_counts
                if changed_targets is not None:
                    subset = changed_targets(start_sample, target)
                    excluded = int(np.count_nonzero(subset == ignore_index))
                    changed_ignored += excluded
                    if excluded < subset.size:
                        subset_counts, _ = segmentation_counts(prediction, subset, num_classes, ignore_index)
                        changed_counts += subset_counts

            total_loss += batch_loss
            total_valid += valid
            progress.set_postfix(loss=f"{total_loss / total_valid:.6f}")

    if total_valid == 0:
        raise ValueError(f"{description}: no pixels outside ignore_index={ignore_index}.")
    metrics = None if training else summarize_segmentation_counts(counts, ignored)
    if changed_targets is not None:
        changed = summarize_segmentation_counts(changed_counts, changed_ignored)
        metrics["changed_soil_macro_dice"] = changed["macro_dice"]
        metrics["changed_soil"] = changed
    return total_loss / total_valid, metrics


def save_epoch_plot(history, fields, ylabel, output):
    fig, axis = plt.subplots(figsize=(7, 4))
    try:
        for field in fields:
            axis.plot([row["epoch"] for row in history], [row[field] for row in history], label=field)
        axis.set(xlabel="Epoch", ylabel=ylabel)
        axis.legend()
        fig.tight_layout()
        temporary = output.with_suffix(".tmp")
        fig.savefig(temporary, format="png")
        temporary.replace(output)
    finally:
        plt.close(fig)


def train(model, train_loader, val_loader, device, epochs, lr, run_dir):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    best_val_loss = math.inf
    best_macro_dice = -math.inf
    best_epochs = {}

    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["epoch", "train_loss", "val_loss", "macro_dice", "macro_iou"])
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            train_loss, _ = run_epoch(model, train_loader, device, f"Epoch {epoch}/{epochs} train", optimizer)
            val_loss, metrics = run_epoch(model, val_loader, device, f"Epoch {epoch}/{epochs} validation")
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "macro_dice": metrics["macro_dice"],
                "macro_iou": metrics["macro_iou"],
            }
            history.append(row)
            writer.writerow(row)
            file.flush()
            print(
                f"Epoch {epoch}/{epochs} | train loss {train_loss:.6f} | validation loss {val_loss:.6f} "
                f"| macro Dice {metrics['macro_dice']:.4f} | macro IoU {metrics['macro_iou']:.4f}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epochs["best_loss_epoch"] = epoch
                torch.save(model.state_dict(), run_dir / "best.pt")
                best_metrics = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **metrics}
                (run_dir / "best_metrics.json").write_text(
                    json.dumps(best_metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )

            if metrics["macro_dice"] > best_macro_dice:
                best_macro_dice = metrics["macro_dice"]
                best_epochs["best_dice_epoch"] = epoch
                torch.save(model.state_dict(), run_dir / "best_dice.pt")

            save_epoch_plot(history, ("train_loss", "val_loss"), "CrossEntropyLoss", run_dir / "loss.png")
            save_epoch_plot(history, ("macro_dice", "macro_iou"), "Score", run_dir / "metrics.png")

    torch.save(model.state_dict(), run_dir / "last.pt")
    (run_dir / "best_epochs.json").write_text(
        json.dumps(best_epochs, indent=2) + "\n", encoding="utf-8"
    )
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    model.eval()
    image, mask = val_loader.dataset[0]
    with torch.inference_mode():
        prediction = model(image.unsqueeze(0).to(device)).argmax(dim=1)[0].cpu().numpy()
    save_prediction(image[0].numpy(), mask.numpy(), prediction, run_dir / "prediction.png")


def main():
    parser = argparse.ArgumentParser(description="Train U-Net on a saved sonar train/validation split.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.base_channels) < 1:
        parser.error("--epochs, --batch-size and --base-channels must be positive.")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive.")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295.")
    try:
        device = torch.device(args.device)
    except (ValueError, RuntimeError) as error:
        parser.error(f"Invalid --device: {error}")
    if device.type not in ("cpu", "cuda"):
        parser.error("--device must select CPU or CUDA.")
    if device.type == "cuda" and (
        not torch.cuda.is_available()
        or (device.index is not None and device.index >= torch.cuda.device_count())
    ):
        parser.error(f"CUDA device {device} is unavailable.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    try:
        split = load_split(args.split)
        image_root, mask_root, _ = load_paths(args.config)
        train_dataset = SonarSegmentationDataset(
            image_root, mask_root, patch_height=split["patch_height"], patch_records=split["train"]
        )
        val_dataset = SonarSegmentationDataset(
            image_root, mask_root, patch_height=split["patch_height"], patch_records=split["validation"]
        )
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
        print(f"Train: {len(train_dataset)} patches | validation: {len(val_dataset)} patches | gap: {len(split['gap'])}")

        model = UNet(in_channels=1, num_classes=NUM_CLASSES, base_channels=args.base_channels).to(device)
        output_root = REPO_ROOT / "outputs" / "training"
        output_root.mkdir(parents=True, exist_ok=True)
        run_dir = Path(mkdtemp(prefix=f"train_{datetime.now():%Y%m%d_%H%M%S}_", dir=output_root))
        print(f"Run directory: {run_dir}", flush=True)

        config = vars(args) | {
            "config": str(args.config.resolve()),
            "split": str(args.split.resolve()),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "num_classes": NUM_CLASSES,
            "ignore_index": IGNORE_INDEX,
            "patch_height": split["patch_height"],
        }
        (run_dir / "run_config.json").write_text(
            json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        train(model, train_loader, val_loader, device, args.epochs, args.lr, run_dir)
        print(f"Saved results: {run_dir}")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
