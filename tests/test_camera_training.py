import csv
import json
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from scripts import inspect_augmentations, train_geometry
from scripts.train import run_epoch
from sonar_segmentation.datasets.augmentations import Augmentation, AugmentedDataset, apply_augmentation
from sonar_segmentation.datasets.camera_hints import CameraHintDataset
from sonar_segmentation.datasets.sonar_dataset import SonarSegmentationDataset


def test_camera_augmentation_keeps_binary_channels_aligned_without_mutation():
    target = torch.zeros((20, 12), dtype=torch.int64)
    target[:10, :6], target[:10, 6:] = 1, 2
    target[10:, :6], target[10:, 6:] = 2, 3
    hints = torch.nn.functional.one_hot(target, 4).permute(2, 0, 1).float()
    image = torch.cat((target[None].float() / 4, hints))
    original = image.clone()

    bright, _ = apply_augmentation(image, target, Augmentation(brightness_delta=20 / 255), categorical_hints=True)
    assert torch.equal(bright[1:], hints) and not torch.equal(bright[0], image[0])
    flipped, labels = apply_augmentation(image, target, Augmentation(horizontal_flip=True), categorical_hints=True)
    assert torch.equal(flipped, image.flip(-1)) and torch.equal(labels, target.flip(-1))
    assert flipped[3, 0, 0] == 1 and flipped[2, 0, 0] == 0

    scaled, labels = apply_augmentation(image, target, Augmentation(0.9, True, 0.02), categorical_hints=True)
    assert scaled.shape == image.shape and labels.shape == target.shape
    assert set(scaled[1:].unique().tolist()) == {0, 1}
    assert (scaled[:, [0, -1]] == 0).all() and (labels[[0, -1]] == -100).all()
    assert torch.equal(scaled[1:, 1:-1].argmax(0), labels[1:-1])
    assert torch.equal(image, original)


@pytest.fixture
def camera_files(tmp_path):
    image_root, mask_root = tmp_path / "images", tmp_path / "mask"
    image_root.mkdir()
    labels = np.full((48, 32), 5, dtype=np.uint8)
    labels[:, 14:18] = 0
    labels[:, 7:14] = 1                 # PORT hint: 1.
    labels[:, 18:25] = 2                # STBD hint: 2.
    labels[:, 13] = 3                   # Changed soil inside PORT window.
    labels[:, 18] = 3                   # Changed soil inside STBD window.
    labels[:, 3:6] = 3                  # Changed soil beyond PORT window.
    labels[:, 26:29] = 4                # Changed soil beyond STBD window.
    labels[:, 6] = 1                    # Same soil beyond PORT window.
    labels[32, 18:25] = 5               # Unknown STBD hint in validation row 0.
    Image.fromarray(np.arange(labels.size, dtype=np.uint8).reshape(labels.shape)).save(image_root / "01.png")
    for class_id in range(5):
        path = mask_root / str(class_id)
        path.mkdir(parents=True)
        Image.fromarray(np.uint8(labels == class_id)).save(path / "01.png")
    records = [dict(image_name="01.png", patch_index=i, y_start=i * 16, y_end=(i + 1) * 16) for i in range(3)]
    result = tmp_path / "split.json"
    result.write_text(json.dumps({
        "image_names": ["01.png"], "patch_height": 16, "gap_patches": 1, "train_ratio": 0.75,
        **{section: [record] for section, record in zip(("train", "gap", "validation"), records)},
    }))
    config = tmp_path / "paths.toml"
    config.write_text(f'[dataset]\nimage_root = "{image_root}"\nmask_root = "{mask_root}"\n'
                      '[outputs]\ninspection_root = "outputs"\n')
    return image_root, mask_root, records, result, config


def test_changed_soil_subset_uses_source_rows_and_excludes_window_matches_and_unknown(camera_files):
    images, masks, records, _, _ = camera_files
    base = SonarSegmentationDataset(images, masks, patch_height=16, patch_records=[records[2]])
    camera = CameraHintDataset(base, "camera_hint")
    _, target = camera[0]
    subset = camera.changed_soil_targets(0, target.unsqueeze(0).numpy())[0]

    assert np.count_nonzero(subset == 2) == 16 * 3
    assert np.count_nonzero(subset == 3) == 15 * 3
    assert (subset[:, [6, 13, 18]] == -100).all()
    assert (subset[0, 16:] == -100).all()
    assert (subset[1:, 26:29] == 3).all()
    assert (target[:, 14:18] == -100).all() and (target[:, 31] == -100).all()

    class PredictSand(torch.nn.Module):
        def forward(self, image):
            logits = image.new_zeros((image.shape[0], 4, *image.shape[-2:]))
            logits[:, 2] = 1
            return logits

    inputs, _ = camera[0]
    batch = (inputs.unsqueeze(0), target.unsqueeze(0))
    batches = [(batch[0], torch.full_like(batch[1], -100)), batch, batch]
    seen = []

    def filtered(start, targets):
        seen.append(start)
        return camera.changed_soil_targets(0, targets)

    loss, metrics = run_epoch(PredictSand(), batches, "cpu", "camera validation",
                              changed_targets=filtered, **train_geometry.EPOCH_OPTIONS)
    assert seen == [1, 2]
    assert np.isfinite(loss) and set(metrics["per_class"]) == {"0", "1", "2", "3"}
    assert metrics["changed_soil"]["per_class"]["2"]["tp"] == 2 * 16 * 3
    assert metrics["changed_soil_macro_dice"] == pytest.approx((2 * 48 / (2 * 48 + 45)) / 2)
    _, empty = run_epoch(PredictSand(), [batch], "cpu", "empty subset",
                         changed_targets=lambda _, masks: np.full_like(masks, -100),
                         **train_geometry.EPOCH_OPTIONS)
    assert empty["changed_soil_macro_dice"] is None


def test_camera_training_and_diagnostic_cli_on_small_pngs(camera_files, tmp_path, monkeypatch):
    _, _, _, split, config = camera_files
    output = tmp_path / "run"
    common = ["--config", str(config), "--split", str(split), "--geometry-mode", "camera_hint"]
    args = ["train_geometry.py", *common, "--device", "cpu", "--base-channels", "2",
            "--epochs", "1", "--scheduler", "--augment", "--output", str(output)]
    monkeypatch.setattr(sys, "argv", [*args, "--check-only"])
    train_geometry.main()
    monkeypatch.setattr(sys, "argv", args)
    train_geometry.main()
    assert json.loads((output / "run_config.json").read_text())["in_channels"] == 5
    with (output / "history.csv").open(newline="") as file:
        row, = csv.DictReader(file)
    metrics = json.loads((output / "best_metrics.json").read_text())
    assert float(row["changed_soil_macro_dice"]) == metrics["changed_soil_macro_dice"]
    assert set(metrics["changed_soil"]["per_class"]) == {"1", "2", "3", "4"}
    assert (output / "best_dice.pt").is_file()
    with Image.open(output / "prediction.png") as figure:
        figure.verify()

    preview = tmp_path / "augmented.png"
    monkeypatch.setattr(sys, "argv", ["inspect_augmentations.py", *common,
                                   "--examples", "1", "--output", str(preview)])
    inspect_augmentations.main()
    with Image.open(preview) as figure:
        figure.verify()

    train, val = train_geometry.configure_datasets([1], [2], True, 42)
    assert isinstance(train, AugmentedDataset) and type(val) is list
