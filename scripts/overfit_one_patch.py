import argparse
import csv
import json
import math
import random
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from torch import nn
from tqdm import tqdm

from sonar_segmentation.datasets.sonar_dataset import SonarSegmentationDataset
from sonar_segmentation.evaluation.metrics import IGNORE_INDEX, NUM_CLASSES, segmentation_metrics
from sonar_segmentation.models.unet import UNet

if __package__:
    from .inspect_annotations import CLASS_COLORS, CLASS_NAMES, REPO_ROOT, load_paths
else:
    from inspect_annotations import CLASS_COLORS, CLASS_NAMES, REPO_ROOT, load_paths


def save_loss_plot(losses: list[float], output: Path) -> None:
    fig, axis = plt.subplots(figsize=(7, 4))
    try:
        axis.plot(range(1, len(losses) + 1), losses)
        axis.set(xlabel="Training step", ylabel="CrossEntropyLoss")
        fig.tight_layout()
        temporary = output.with_suffix(".tmp")
        fig.savefig(temporary, format="png")
        temporary.replace(output)
    finally:
        plt.close(fig)


def train_patch(
    model: nn.Module,
    images: torch.Tensor,
    masks: torch.Tensor,
    steps: int,
    lr: float,
    run_dir: Path,
) -> list[float]:
    if not (masks != IGNORE_INDEX).any():
        raise ValueError(f"Selected patch has no trainable pixels (ignore_index={IGNORE_INDEX}).")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    losses = []
    model.train()

    with (run_dir / "loss.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("step", "loss"))
        with tqdm(range(1, steps + 1), desc="Training", unit="step") as progress:
            for step in progress:
                optimizer.zero_grad()
                logits = model(images)
                loss = criterion(logits, masks)
                value = loss.item()
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite loss at step {step}: {value}")

                loss.backward()
                optimizer.step()

                losses.append(value)
                writer.writerow((step, value))
                file.flush()
                progress.set_postfix(step=f"{step}/{steps}", loss=f"{value:.6f}", initial=f"{losses[0]:.6f}")
                if step % 10 == 0 or step == steps:
                    save_loss_plot(losses, run_dir / "loss.png")

    return losses


def save_prediction(
    image: np.ndarray, mask: np.ndarray, prediction: np.ndarray, output: Path, *, camera_hints: np.ndarray | None = None
) -> None:
    palette = ListedColormap(CLASS_COLORS)
    norm = BoundaryNorm(np.arange(len(CLASS_NAMES) + 1) - 0.5, palette.N)
    class_style = dict(cmap=palette, norm=norm, origin="upper", interpolation="nearest")
    legend = [
        Patch(facecolor=color, label=f"{class_id} — {name}")
        for class_id, (name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS))
    ]

    titles = ["Sonar patch", "Ground truth", "Prediction", "Overlay"]
    if camera_hints is not None:
        titles.append("Camera hints")
        palette.set_bad("#a5a5a5")
        legend.append(Patch(facecolor="#a5a5a5", label="Unknown hint"))
    fig, axes = plt.subplots(1, len(titles), figsize=(18 if camera_hints is None else 22, 5))
    try:
        axes[0].imshow(image, cmap="gray", origin="upper")
        axes[1].imshow(mask, **class_style)
        axes[2].imshow(prediction, **class_style)
        axes[3].imshow(image, cmap="gray", origin="upper")
        axes[3].imshow(prediction, alpha=0.45, **class_style)

        if camera_hints is not None:
            axes[4].imshow(np.ma.masked_less(camera_hints, 0), **class_style)
        for axis, title in zip(axes, titles):
            axis.set_title(title)
            axis.set_axis_off()
        fig.legend(handles=legend, loc="lower center", ncol=3)
        fig.tight_layout(rect=(0, 0.13, 1, 1))
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train U-Net on one sonar patch.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--image-name", required=True)
    parser.add_argument("--patch-index", type=int, default=0)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.steps <= 0 or args.base_channels <= 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--steps, --base-channels and --lr must be positive.")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.exit(1, f"CUDA is unavailable (requested {device}).\n")

    image_root, mask_root, _ = load_paths(args.config)
    dataset = SonarSegmentationDataset(image_root, mask_root, [args.image_name])
    if not 0 <= args.patch_index < len(dataset):
        parser.exit(1, f"Patch index {args.patch_index} is out of range. Available patches: {len(dataset)}.\n")

    image, mask = dataset[args.patch_index]
    images = image.unsqueeze(0).to(device)
    masks = mask.unsqueeze(0).to(device)
    model = UNet(in_channels=1, num_classes=NUM_CLASSES, base_channels=args.base_channels).to(device)

    output_root = REPO_ROOT / "outputs" / "overfit"
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = f"{Path(args.image_name).stem}_patch_{args.patch_index}_{timestamp}_"
    run_dir = Path(mkdtemp(prefix=prefix, dir=output_root))
    print(f"Run directory: {run_dir}", flush=True)

    config = vars(args) | {
        "config": str(args.config.resolve()),
        "batch_size": 1,
        "num_classes": NUM_CLASSES,
        "ignore_index": IGNORE_INDEX,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
    (run_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    start = perf_counter()
    try:
        losses = train_patch(model, images, masks, args.steps, args.lr, run_dir)
    except ValueError as error:
        parser.exit(1, f"Training stopped: {error}\n")
    elapsed = perf_counter() - start

    torch.save(model.state_dict(), run_dir / "model.pt")
    model.eval()
    with torch.inference_mode():
        prediction = model(images).argmax(dim=1)[0].cpu().numpy()
    ground_truth = mask.numpy()
    metrics = segmentation_metrics(prediction, ground_truth)
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    save_prediction(image[0].numpy(), ground_truth, prediction, run_dir / "prediction.png")

    print(f"Completed steps: {len(losses)}")
    print(f"Initial loss: {losses[0]:.6f}; final loss: {losses[-1]:.6f}; minimum loss: {min(losses):.6f}")
    print(f"Model parameters: {sum(parameter.numel() for parameter in model.parameters()):,}")
    print(f"Training time: {elapsed:.2f} s")
    truth_counts = np.bincount(ground_truth.ravel(), minlength=len(CLASS_NAMES))
    prediction_counts = np.bincount(prediction.ravel(), minlength=len(CLASS_NAMES))
    for class_id, name in enumerate(CLASS_NAMES):
        print(f"{class_id} — {name}: ground truth {truth_counts[class_id]}, prediction {prediction_counts[class_id]}")
    for class_id, scores in metrics["per_class"].items():
        name = CLASS_NAMES[int(class_id)]
        if scores["dice"] is None:
            print(f"{class_id} — {name}: Dice n/a, IoU n/a")
        else:
            print(f"{class_id} — {name}: Dice {scores['dice']:.4f}, IoU {scores['iou']:.4f}")
    print(f"Macro Dice: {metrics['macro_dice']:.4f}; macro IoU: {metrics['macro_iou']:.4f}")
    print(f"Ignored pixels (other): {metrics['ignored_pixels']}")
    for filename in ("loss.csv", "loss.png", "model.pt", "prediction.png", "run_config.json", "metrics.json"):
        print(run_dir / filename)


if __name__ == "__main__":
    main()
