import csv
import json
import math
import sys
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from scripts import train_geometry as training
from scripts.inspect_augmentations import save_examples
from scripts.train import run_epoch
from sonar_segmentation.datasets.augmentations import (
    Augmentation,
    AugmentedDataset,
    apply_augmentation,
    sample_augmentation,
)


@pytest.fixture
def patch():
    image = torch.linspace(0, 1, 16 * 16).reshape(1, 16, 16)
    target = torch.arange(16).repeat(16, 1) % 4
    return image, target


def test_brightness_clamps_without_changing_target(patch):
    image, target = patch
    original = image.clone()
    result, labels = apply_augmentation(image, target, Augmentation(brightness_delta=10 / 255))
    assert 0 <= result.min() < result.max() == 1
    assert torch.equal(labels, target)
    assert torch.equal(image, original)


def test_horizontal_flip_is_aligned_and_reversible(patch):
    params = Augmentation(horizontal_flip=True)
    flipped = apply_augmentation(*patch, params)
    for result, original in zip(flipped, patch):
        assert torch.equal(result, original.flip(-1))
    for result, original in zip(apply_augmentation(*flipped, params), patch):
        assert torch.equal(result, original)


@pytest.mark.parametrize("scale", [0.9, 1.1])
def test_vertical_scale_preserves_width_shapes_and_class_ids(scale):
    image = torch.linspace(0, 1, 16).expand(1, 20, 16)
    target = (torch.arange(16) % 4).expand(20, 16)
    changed, labels = apply_augmentation(image, target, Augmentation(vertical_scale=scale))
    assert changed.shape == image.shape and labels.shape == target.shape
    assert torch.isfinite(changed).all()
    assert set(labels.unique().tolist()) <= {-100, 0, 1, 2, 3}
    if scale < 1:
        assert (labels[[0, -1]] == -100).all()
        assert (changed[:, [0, -1]] == 0).all()
        torch.testing.assert_close(changed[:, 1:-1], image[:, 1:-1])
        assert torch.equal(labels[1:-1], target[1:-1])
    else:
        torch.testing.assert_close(changed, image)
        assert torch.equal(labels, target)


def test_padding_does_not_contribute_to_loss_or_metrics():
    image = torch.zeros(1, 20, 16)
    target = torch.zeros(20, 16, dtype=torch.int64)
    changed, labels = apply_augmentation(image, target, Augmentation(0.9, False, 0.02))
    assert (changed[:, [0, -1]] == 0).all()
    model = torch.nn.Conv2d(1, 4, 1)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.copy_(torch.tensor([2., 0., 0., 0.]))
    batch = [(changed.unsqueeze(0), labels.unsqueeze(0))]
    loss, metrics = run_epoch(model, batch, "cpu", "test", **training.EPOCH_OPTIONS)
    assert loss == pytest.approx(math.log(math.exp(2) + 3) - 2)
    assert metrics["ignored_pixels"] == 2 * 16
    assert metrics["per_class"]["0"]["tp"] == 18 * 16
    assert metrics["macro_dice"] == metrics["macro_iou"] == 1


def test_augmentation_is_seeded_and_validation_is_unchanged(patch):
    class Source(list):
        geometry_mode = "intensity"

    base = Source([patch])
    train, validation = training.configure_datasets(base, base, True, 42)
    second = AugmentedDataset(base, 42)
    assert validation is base and len(train) == len(base)
    before = tuple(tensor.clone() for tensor in patch)
    for _ in range(5):
        for first, other in zip(train[0], second[0]):
            assert torch.equal(first, other)
    for result, original in zip(validation[0], before):
        assert torch.equal(result, original)


def test_diagnostics_writes_png_with_transformed_pairs(tmp_path, patch):
    params = sample_augmentation(torch.Generator().manual_seed(42))
    output = tmp_path / "inspection.png"
    save_examples(output, *patch, [(*apply_augmentation(*patch, params), str(params))],
                  {"image_name": "01.png", "patch_index": 0, "y_start": 0, "y_end": 16})
    with Image.open(output) as figure:
        figure.verify()


@pytest.mark.parametrize("enabled", [False, True])
def test_epoch_scheduler_and_csv_record_actual_lr(tmp_path, monkeypatch, patch, enabled):
    image, mask = patch

    class Validation(list):
        base = SimpleNamespace(patch_labels=lambda _: (mask + 1).numpy())

    loader = DataLoader(Validation([patch]))
    actual = []
    build_scheduler = training.build_scheduler

    def track_scheduler(*args, **kwargs):
        scheduler = build_scheduler(*args, **kwargs)
        actual.append(scheduler)
        return scheduler

    monkeypatch.setattr(training, "build_scheduler", track_scheduler)
    monkeypatch.setattr(training, "save_epoch_plot", lambda *args: None)
    monkeypatch.setattr(training, "save_prediction", lambda *args: None)
    model = torch.nn.Conv2d(1, 4, 1)
    training.train_geometry(model, loader, loader, "cpu", 3, 0.0002, tmp_path, use_scheduler=enabled)

    with (tmp_path / "history.csv").open(newline="", encoding="utf-8") as file:
        rates = [float(row["lr"]) for row in csv.DictReader(file)]
    if enabled:
        expected = [training.ETA_MIN + (0.0002 - training.ETA_MIN) * (1 + math.cos(math.pi * index / 3)) / 2
                    for index in range(3)]
        assert rates == pytest.approx(expected)
        scheduler, = actual
        assert scheduler.last_epoch == 3
        assert scheduler.get_last_lr() == pytest.approx([training.ETA_MIN])
    else:
        assert rates == [0.0002] * 3 and actual == [None]


@pytest.mark.parametrize("flags,variant", [
    ([], "control"),
    (["--scheduler"], "scheduler"),
    (["--augment"], "augmentation"),
    (["--scheduler", "--augment"], "scheduler_aug"),
])
def test_cli_accepts_all_four_variants(tmp_path, monkeypatch, capsys, patch, flags, variant):
    class Source(list):
        base = SimpleNamespace(patch_labels=lambda _: (patch[1] + 1).numpy())
        geometry_mode = "intensity"

    split = tmp_path / "split.json"
    split.write_text(json.dumps({"patch_height": 16, "train": [{}], "validation": [{}], "gap": [{}]}))
    monkeypatch.setattr(training, "load_split", lambda _: json.loads(split.read_text()))
    monkeypatch.setattr(training, "load_paths", lambda _: (tmp_path,) * 3)
    monkeypatch.setattr(training, "SonarSegmentationDataset", lambda *args, **kwargs: Source([patch]))
    monkeypatch.setattr(training, "GeometryDataset", lambda base, _: base)
    monkeypatch.setattr(sys, "argv", [
        "train_geometry.py", "--config", "paths.toml", "--split", str(split), "--geometry-mode", "intensity",
        "--device", "cpu", "--base-channels", "2", "--check-only", *flags,
    ])
    training.main()
    stdout = capsys.readouterr().out
    assert f"{variant}: learning rate after check" in stdout
    assert "macro Dice" in stdout and "macro IoU" in stdout
