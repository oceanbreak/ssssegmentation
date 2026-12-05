import csv
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from matplotlib.figure import Figure

from scripts import experiment_series_summary as report
from scripts import run_experiment_series as series
from sonar_segmentation.datasets.augmentations import Augmentation, apply_augmentation, sample_augmentation
from sonar_segmentation.models.unet import UNet


def test_multichannel_augmentation_aligns_planes_and_leaves_distances_unscaled():
    intensity = torch.zeros(20, 4)
    slant = torch.arange(4).float().expand_as(intensity) / 4
    ground = torch.arange(20).float()[:, None].expand_as(intensity) / 20
    image = torch.stack((intensity, slant, ground))
    target = torch.arange(4).expand(20, 4)

    bright, labels = apply_augmentation(image, target, Augmentation(brightness_delta=20 / 255))
    torch.testing.assert_close(bright[0], torch.full_like(intensity, 20 / 255))
    assert torch.equal(bright[1:], image[1:]) and torch.equal(labels, target)
    flipped, labels = apply_augmentation(image, target, Augmentation(horizontal_flip=True))
    assert torch.equal(flipped, image.flip(-1)) and torch.equal(labels, target.flip(-1))
    scaled, labels = apply_augmentation(image, target, Augmentation(0.9, True, 20 / 255))
    assert scaled.shape == image.shape and labels.shape == target.shape
    assert (scaled[:, [0, -1]] == 0).all() and (labels[[0, -1]] == -100).all()
    assert torch.equal(labels[1:-1], target[1:-1].flip(-1))
    torch.testing.assert_close(scaled[1, 1:-1], slant[1:-1].flip(-1))
    expected_rows = ((torch.arange(18) + 0.5) * 20 / 18 - 0.5) / 20
    torch.testing.assert_close(scaled[2, 1:-1, 0], expected_rows)
    generator = torch.Generator().manual_seed(1)
    deltas = [sample_augmentation(generator, 20).brightness_delta for _ in range(50)]
    magnitudes = [abs(delta) for delta in deltas if delta is not None]
    assert 10 / 255 < max(magnitudes) <= 20 / 255


def test_series_order_and_flags():
    assert [(name, mode, scheduler, augment) for name, _, mode, scheduler, augment in series.EXPERIMENTS] == [
        ("baseline", "intensity", False, False),
        ("baseline_scheduler", "intensity", True, False),
        ("baseline_scheduler_augment", "intensity", True, True),
        ("slant_scheduler_augment", "slant", True, True),
        ("ground_scheduler_augment", "ground", True, True),
        ("both_scheduler_augment", "both", True, True),
    ]


def fake_metrics():
    return {
        "best_loss_epoch": 2, "best_dice_epoch": 1, "macro_dice": 0.5, "macro_iou": 0.4,
        "per_class": {str(index): {"dice": 0.5, "iou": 0.4} for index in range(1, 5)},
    }


HISTORY = [
    dict(epoch=1, train_loss=0.8, val_loss=0.9, macro_dice=0.5, macro_iou=0.4, lr=0.0002),
    dict(epoch=2, train_loss=0.7, val_loss=0.6, macro_dice=0.4, macro_iou=0.3, lr=0.00011),
]


def write_run(output, config):
    output.mkdir()
    for filename in series.REQUIRED_FILES:
        (output / filename).write_text("placeholder")
    (output / "run_config.json").write_text(json.dumps(config))
    (output / "best_metrics.json").write_text(json.dumps(fake_metrics()))
    with (output / "history.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=series.HISTORY_COLUMNS)
        writer.writeheader()
        writer.writerows(HISTORY)


def test_resume_verifies_completed_runs_and_preserves_partial_attempt(tmp_path, monkeypatch):
    settings = {"config": "paths", "split": "split", "epochs": 2, "seed": 42, "device": "cpu",
                "check_only": False, "brightness_max_delta": 20, "lr": 0.0002,
                "batch_size": 1, "base_channels": 16}
    seen = []
    failed_once = False

    def fake_subprocess(command, **kwargs):
        nonlocal failed_once
        output = Path(command[command.index("--output") + 1])
        name = output.parent.parent.name
        seen.append(name)
        entry = next(entry for entry in series.read_json(tmp_path / "manifest.json")["experiments"]
                     if entry["name"] == name)
        write_run(output, entry["parameters"])
        kwargs["stdout"].write(f"{name} log\n")
        if name == "baseline_scheduler" and not failed_once:
            (output / "last.pt").unlink()
            failed_once = True
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(series.subprocess, "run", fake_subprocess)
    with pytest.raises(RuntimeError, match="baseline_scheduler: failed"):
        series.run_series(tmp_path, settings, False, 0)
    saved = series.read_json(tmp_path / "manifest.json")
    partial = tmp_path / saved["experiments"][1]["attempts"][0]["path"]
    baseline = tmp_path / saved["experiments"][0]["attempts"][0]["path"]
    assert seen == ["baseline", "baseline_scheduler"]

    seen.clear()
    manifest, results = series.run_series(tmp_path, settings, True, 0)
    assert seen == [name for name, *_ in series.EXPERIMENTS][1:]
    assert len(results) == 6 and all(entry["status"] == "completed" for entry in manifest["experiments"])
    assert len(manifest["experiments"][1]["attempts"]) == 2
    assert partial.is_dir() and not (partial / "last.pt").exists()
    assert (partial.parent / "train.log").read_text() == "baseline_scheduler log\n"

    (baseline / "prediction.png").unlink()
    seen.clear()
    repaired, _ = series.run_series(tmp_path, settings, True, 0)
    assert seen == ["baseline"]
    assert [attempt["status"] for attempt in repaired["experiments"][0]["attempts"]] == ["invalid", "completed"]
    assert baseline.exists() and not (baseline / "prediction.png").exists()
    with pytest.raises(ValueError, match="settings differ"):
        series.run_series(tmp_path, settings | {"seed": 99}, True, 0)


def test_summary_tables_and_six_subplot_figures(tmp_path, monkeypatch):
    results = []
    for name, title, mode, scheduler, augment in series.EXPERIMENTS:
        config = dict(geometry_mode=mode, scheduler=scheduler, augment=augment, seed=42, epochs=2)
        results.append((dict(name=name, title=title), tmp_path, config, HISTORY, fake_metrics()))
    rows = [report.result_row(entry, config, history, metrics) for entry, _, config, history, metrics in results]
    report.save_results(tmp_path, rows)
    with (tmp_path / "results.csv").open(newline="") as file:
        csv_rows = list(csv.DictReader(file))
    assert [row["experiment"] for row in csv_rows] == [entry[0] for entry in series.EXPERIMENTS]
    assert float(csv_rows[0]["best_val_loss"]) == 0.6
    assert csv_rows[0]["best_dice_epoch"] == "1"
    assert json.loads((tmp_path / "results.json").read_text()) == rows

    original_savefig = Figure.savefig

    def check_subplots(fig, output, **kwargs):
        assert len(fig.axes) == 6
        assert [axis.get_title() for axis in fig.axes] == [entry[1] for entry in series.EXPERIMENTS]
        assert len({axis.get_ylim() for axis in fig.axes}) == 1
        original_savefig(fig, output, dpi=35)

    monkeypatch.setattr(Figure, "savefig", check_subplots)
    report.save_histories(tmp_path, results)
    for name in report.PLOTS:
        with Image.open(tmp_path / f"all_{name}.png") as figure:
            figure.verify()


def test_prediction_comparison_uses_best_dice_for_every_mode(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    mask_root = tmp_path / "mask"
    blind = np.zeros((16, 16), dtype=np.uint8)
    blind[:, 6:10] = 1
    Image.fromarray(blind).save(images / "01.png")
    for class_id in range(5):
        path = mask_root / str(class_id)
        path.mkdir(parents=True)
        Image.fromarray(blind if class_id == 0 else np.zeros_like(blind)).save(path / "01.png")
    record = dict(image_name="01.png", patch_index=0, y_start=0, y_end=16)
    monkeypatch.setattr(report, "load_split", lambda _: {"patch_height": 16, "validation": [record]})
    monkeypatch.setattr(report, "load_paths", lambda _: (images, mask_root, tmp_path))
    results = []
    for i, (name, title, mode, _, _) in enumerate(series.EXPERIMENTS):
        channels = {"intensity": 1, "slant": 2, "ground": 2, "both": 3}[mode]
        run = tmp_path / name
        run.mkdir()
        model = UNet(in_channels=channels, num_classes=4, base_channels=2)
        with torch.no_grad():
            model.classifier.weight.zero_()
            model.classifier.bias.zero_()
            model.classifier.bias[i % 4] = 8
        torch.save(model.state_dict(), run / "best_dice.pt")
        results.append((dict(title=title), run, dict(geometry_mode=mode, in_channels=channels, base_channels=2),
                        HISTORY, fake_metrics()))

    def check_predictions(output, index, image, labels, metadata, predictions):
        assert output.name == "all_predictions.png" and index == 0 and metadata == record
        assert len(predictions) == 6 and np.array_equal(labels == 0, blind.astype(bool))
        for i, (title, prediction) in enumerate(predictions):
            assert title.endswith("validation Dice 0.5000")
            assert (prediction[blind == 1] == 0).all()
            assert (prediction[blind == 0] == i % 4 + 1).all()

    monkeypatch.setattr(report, "save_comparison", check_predictions)
    report.save_predictions(tmp_path, results, {"config": "x", "split": "x", "device": "cpu"})
