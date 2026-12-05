import csv
import json
from pathlib import Path
from tempfile import mkdtemp

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from sonar_segmentation.datasets.geometry import GeometryDataset, SOIL_IDS, original_prediction
from sonar_segmentation.datasets.sonar_dataset import SonarSegmentationDataset
from sonar_segmentation.datasets.split_io import load_split
from sonar_segmentation.models.unet import UNet

if __package__:
    from .compare_checkpoints import save_comparison
    from .inspect_annotations import CLASS_NAMES, load_paths
else:
    from compare_checkpoints import save_comparison
    from inspect_annotations import CLASS_NAMES, load_paths


SUMMARY_FILES = (
    "results.csv", "results.json", "all_loss.png", "all_dice.png", "all_iou.png",
    "all_lr.png", "class_dice_comparison.png", "all_predictions.png",
)
PLOTS = {
    "loss": ("Loss", ("train_loss", "val_loss"), None),
    "dice": ("Validation macro Dice", ("macro_dice",), (0, 1)),
    "iou": ("Validation macro IoU", ("macro_iou",), (0, 1)),
    "lr": ("Learning rate", ("lr",), None),
}


def result_row(entry, config, history, metrics):
    best_loss = history[metrics["best_loss_epoch"] - 1]
    row = {
        "experiment": entry["name"],
        **{field: config[field] for field in ("geometry_mode", "scheduler", "augment", "seed", "epochs")},
        "best_dice_epoch": metrics["best_dice_epoch"],
        "best_dice": metrics["macro_dice"],
        "best_iou": metrics["macro_iou"],
        "best_loss_epoch": metrics["best_loss_epoch"],
        "best_val_loss": best_loss["val_loss"],
    }
    for metric in ("dice", "iou"):
        for class_id in SOIL_IDS:
            name = CLASS_NAMES[class_id].replace(" ", "_")
            row[f"{metric}_{name}"] = metrics["per_class"][str(class_id)][metric]
    return row


def save_results(output, rows):
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "results.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_histories(output, results):
    for name, (ylabel, fields, limits) in PLOTS.items():
        fig, axes = plt.subplots(2, 3, figsize=(18, 9), sharex=True, sharey=True, layout="constrained")
        try:
            for axis, (entry, _, _, history, metrics) in zip(axes.flat, results):
                for field in fields:
                    axis.plot([row["epoch"] for row in history], [row[field] for row in history], label=field)
                if name in ("dice", "iou"):
                    best = history[metrics["best_dice_epoch"] - 1] if name == "dice" else max(
                        history, key=lambda row: row["macro_iou"]
                    )
                    axis.axvline(best["epoch"], color="gray", linestyle="--", label=f"Best epoch {int(best['epoch'])}")
                axis.set(title=entry["title"], xlabel="Epoch", ylabel=ylabel, ylim=limits)
                axis.grid(alpha=0.25)
                axis.legend(loc="best")
            fig.savefig(output / f"all_{name}.png", dpi=150)
        finally:
            plt.close(fig)


def save_class_dice(output, results):
    fig, axis = plt.subplots(figsize=(12, 6), layout="constrained")
    try:
        centers = np.arange(len(SOIL_IDS))
        width = 0.8 / len(results)
        for index, (entry, _, _, _, metrics) in enumerate(results):
            offset = (index - (len(results) - 1) / 2) * width
            dice = [metrics["per_class"][str(class_id)]["dice"] for class_id in SOIL_IDS]
            axis.bar(centers + offset, np.array(dice, dtype=float), width=width, label=entry["title"])
        axis.set(xticks=centers, xticklabels=[CLASS_NAMES[i] for i in SOIL_IDS], ylabel="Dice", ylim=(0, 1))
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2)
        fig.savefig(output / "class_dice_comparison.png", dpi=150)
    finally:
        plt.close(fig)


@torch.inference_mode()
def save_predictions(output, results, settings):
    split = load_split(Path(settings["split"]))
    record = split["validation"][0]
    image_root, mask_root, _ = load_paths(Path(settings["config"]))
    dataset = SonarSegmentationDataset(
        image_root, mask_root, patch_height=split["patch_height"], patch_records=[record]
    )
    intensity, _ = dataset[0]
    labels = dataset.patch_labels(0)
    device = torch.device(settings["device"])
    predictions = []
    for entry, run, config, _, metrics in results:
        inputs, _ = GeometryDataset(dataset, config["geometry_mode"])[0]
        model = UNet(in_channels=config["in_channels"], num_classes=len(SOIL_IDS),
                     base_channels=config["base_channels"]).to(device)
        model.load_state_dict(torch.load(run / "best_dice.pt", map_location=device, weights_only=True))
        model.eval()
        prediction = model(inputs.unsqueeze(0).to(device)).argmax(dim=1)[0].cpu().numpy()
        predictions.append((f"{entry['title']} | validation Dice {metrics['macro_dice']:.4f}",
                            original_prediction(prediction, labels)))
        del model
    save_comparison(output / "all_predictions.png", 0, intensity.numpy(), labels, record, predictions)


def print_results(rows, output):
    print(f"{'Experiment':32} {'Dice':>8} {'IoU':>8} {'Δ baseline':>12} {'Δ sched':>10} {'Δ sched+aug':>12}")
    references = [row["best_dice"] for row in rows[:3]]
    for row in rows:
        dice = row["best_dice"]
        differences = "".join(f"{dice - reference:+12.4f}" for reference in references)
        print(f"{row['experiment']:32} {dice:8.4f} {row['best_iou']:8.4f}{differences}")
    print(f"Summary: {output}")


def summarize(root, manifest, results, settings):
    rows = [result_row(entry, config, history, metrics) for entry, _, config, history, metrics in results]
    sources = [str(run.relative_to(root)) for _, run, *_ in results]
    previous = manifest.get("summary")
    if previous and previous["sources"] == sources:
        output = root / previous["path"]
        if all((output / name).is_file() and (output / name).stat().st_size for name in SUMMARY_FILES):
            print_results(rows, output)
            return previous

    staged = Path(mkdtemp(prefix=".summary_", dir=root))
    save_results(staged, rows)
    save_histories(staged, results)
    save_class_dice(staged, results)
    save_predictions(staged, results, settings)
    output = root / "summary"
    if output.exists():
        output = root / f"summary_{staged.name.removeprefix('.summary_')}"
    staged.rename(output)
    print_results(rows, output)
    return {"path": output.name, "sources": sources}
