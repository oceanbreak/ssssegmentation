import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from scripts.compare_geometry_runs import compare_predictions, read_run, save_tables
from scripts.train_geometry import EPOCH_OPTIONS, METRIC_RULE, split_digest, train_geometry
from scripts.train import run_epoch
from sonar_segmentation.datasets.geometry import (
    MODES,
    GeometryDataset,
    first_return_columns,
    first_returns,
    interpolate_boundaries,
    ranges_from_columns,
    ground_range,
    original_prediction,
    slant_profile,
)
from sonar_segmentation.datasets.sonar_dataset import SonarSegmentationDataset
from sonar_segmentation.datasets.split_io import load_split
from sonar_segmentation.models.unet import UNet


def test_slant_profile_uses_pixel_centers():
    profile = slant_profile(2400)
    assert profile.shape == (2400,)
    np.testing.assert_array_equal(profile, profile[::-1])
    np.testing.assert_allclose(profile[[0, 1199, 1200, 2399]], [59.975, 0.025, 0.025, 59.975])
    assert slant_profile(2400) is profile


def test_row_and_side_specific_first_returns_and_ground_range():
    blind = np.zeros((2, 12), dtype=bool)
    blind[0, 4:7] = True
    blind[1, 5:9] = True
    blind[0, 0] = True  # An isolated artifact outside the central blind zone.
    profile = slant_profile(12)
    heights, invalid = first_returns(blind, profile)
    assert invalid.size == 0
    np.testing.assert_array_equal(heights, [[25, 15], [15, 35]])

    ground = ground_range(blind, profile, heights)
    assert ground.shape == blind.shape
    assert ground[0, 1] == pytest.approx(np.sqrt(profile[1] ** 2 - 25**2))
    assert ground[1, -1] == pytest.approx(np.sqrt(profile[-1] ** 2 - 35**2))
    assert (ground[blind] == 0).all()
    assert np.isfinite(ground).all()
    assert ((ground >= 0) & (ground <= profile)).all()


@pytest.fixture
def base_dataset(tmp_path):
    image_root = tmp_path / "image"
    image_root.mkdir()
    values = np.tile(np.arange(16, dtype=np.uint8), (32, 1))
    Image.fromarray(values).save(image_root / "01.png")
    labels = values % 5 + 1
    labels[:, 6:10] = 0
    mask_root = tmp_path / "mask"
    for class_id in range(5):
        folder = mask_root / str(class_id)
        folder.mkdir(parents=True)
        Image.fromarray(np.uint8(labels == class_id)).save(folder / "01.png")
    return SonarSegmentationDataset(
        image_root, mask_root, patch_height=16,
        patch_records=[{"image_name": "01.png", "patch_index": 1, "y_start": 16, "y_end": 32}],
    )


def test_dataset_interpolates_across_patch_boundary(base_dataset, monkeypatch):
    labels = base_dataset.image_labels("01.png").copy()
    labels[15:17, 7] = 1  # PORT gap spans rows outside and inside the selected patch.
    labels[17, 5] = 0     # Change the PORT boundary after the gap.
    original = labels.copy()
    monkeypatch.setattr(base_dataset, "image_labels", lambda _: labels)
    dataset = GeometryDataset(base_dataset, "both")

    image, _ = dataset[0]
    expected_port_column = 5 - 2 / 3
    expected_h = (7.5 - expected_port_column) * 7.5
    assert dataset.heights[0][0, 0] == pytest.approx(expected_h)
    assert dataset.heights[0][0, 1] == dataset.heights[0][1, 1]
    assert image.shape == (3, 16, 16)
    assert image[2, 0, 0].item() == pytest.approx(np.sqrt(slant_profile(16)[0] ** 2 - expected_h ** 2) / 60)
    np.testing.assert_array_equal(labels, original)


def test_restores_fractional_columns_independently_without_changing_mask():
    blind = np.zeros((4, 16), dtype=bool)
    blind[:, 6:10] = True
    blind[1:3, 7] = False
    blind[3, 5] = True
    blind[2, 8] = False
    original = blind.copy()
    detected = first_return_columns(blind)
    restored = interpolate_boundaries(detected, "01.png", max_gap_rows=2)

    assert detected.dtype == restored.dtype == np.float32
    np.testing.assert_allclose(restored[:, 0], [5, 5 - 1 / 3, 5 - 2 / 3, 4])
    np.testing.assert_array_equal(restored[:, 1], [10, 10, 10, 10])
    valid = np.isfinite(detected)
    np.testing.assert_array_equal(restored[valid], detected[valid])
    heights = ranges_from_columns(restored, 16)
    ground = ground_range(blind, slant_profile(16), heights)
    assert ground[1, 0] == pytest.approx(np.sqrt(slant_profile(16)[0] ** 2 - heights[1, 0] ** 2))
    assert (ground[blind] == 0).all()
    np.testing.assert_array_equal(blind, original)


@pytest.mark.parametrize(("start", "end", "reason"), [
    (1, 4, "max_gap_rows=2"),
    (0, 1, "valid neighbor"),
    (4, 5, "valid neighbor"),
])
def test_rejects_long_and_unbracketed_gaps(start, end, reason):
    columns = np.tile(np.float32([5, 10]), (5, 1))
    columns[start:end, 1] = np.nan
    with pytest.raises(ValueError, match=f"01.png: STBD rows {start}–{end - 1}.*{reason}"):
        interpolate_boundaries(columns, "01.png", max_gap_rows=2)
    unresolved = interpolate_boundaries(columns, "01.png", max_gap_rows=2, strict=False)
    np.testing.assert_array_equal(unresolved, columns)


@pytest.mark.parametrize("mode", MODES)
def test_geometry_datasets_and_unet_channels(base_dataset, mode):
    reference, raw = base_dataset[0]
    image, target = GeometryDataset(base_dataset, mode)[0]
    assert image.shape == (1 + len(MODES[mode]), 16, 16)
    assert image.dtype == torch.float32 and target.dtype == torch.int64
    assert torch.equal(image[0], reference[0])
    assert torch.equal(target, torch.where((raw >= 1) & (raw <= 4), raw - 1, -100))
    assert torch.isfinite(image).all() and ((image >= 0) & (image <= 1)).all()
    if mode in ("slant", "both"):
        torch.testing.assert_close(image[1], torch.tensor(slant_profile(16) / 60).expand(16, 16))
    if mode in ("ground", "both"):
        assert (image[-1][raw == 0] == 0).all()
    model = UNet(in_channels=image.shape[0], num_classes=4, base_channels=2)
    assert model(image.unsqueeze(0)).shape == (1, 4, 16, 16)
    batches = [(image.unsqueeze(0), target.unsqueeze(0))]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0002)
    loss, _ = run_epoch(model, batches, "cpu", "train", optimizer, **EPOCH_OPTIONS)
    val_loss, metrics = run_epoch(model, batches, "cpu", "validation", **EPOCH_OPTIONS)
    assert np.isfinite([loss, val_loss, metrics["macro_dice"], metrics["macro_iou"]]).all()


def test_original_prediction_uses_known_blind_zone():
    prediction = np.array([[3, 0, 1, 2, 3, 0]])
    labels = np.array([[0, 1, 2, 3, 4, 5]])
    np.testing.assert_array_equal(original_prediction(prediction, labels), [[0, 1, 2, 3, 4, 1]])


def test_fixed_split_is_compatible():
    root = Path(__file__).resolve().parents[1]
    split = load_split(root / "configs/split_v1.json")
    assert [len(split[key]) for key in ("train", "gap", "validation")] == [38, 2, 11]
    assert split["patch_height"] == 512
    assert set(split["image_names"]) == {"01.png", "03.png"}


def test_soil_training_saves_checkpoints_and_four_class_metrics(tmp_path, base_dataset):
    loader = DataLoader(GeometryDataset(base_dataset, "both"))
    model = UNet(in_channels=3, num_classes=4, base_channels=2)
    train_geometry(model, loader, loader, "cpu", 1, 0.0002, tmp_path)

    for name in ("best_loss.pt", "best_dice.pt", "last.pt"):
        weights = torch.load(tmp_path / name, weights_only=True)
        assert weights["classifier.bias"].shape == (4,)
    metrics = json.loads((tmp_path / "best_metrics.json").read_text())
    assert metrics["best_loss_epoch"] == metrics["best_dice_epoch"] == 1
    assert set(metrics["per_class"]) == {"1", "2", "3", "4"}
    dice = [row["dice"] for row in metrics["per_class"].values() if row["dice"] is not None]
    assert metrics["macro_dice"] == pytest.approx(sum(dice) / len(dice))
    assert metrics["ignored_pixels"] == int((loader.dataset[0][1] == -100).sum())
    for name in ("loss.png", "metrics.png", "prediction.png"):
        with Image.open(tmp_path / name) as figure:
            figure.verify()

    split = Path(__file__).resolve().parents[1] / "configs/split_v1.json"
    digest = split_digest(split)
    config = {
        "geometry_mode": "both", "in_channels": 3, "num_classes": 4, "class_ids": [1, 2, 3, 4],
        "ignore_index": -100, "split_sha256": digest, "metric_rule": METRIC_RULE, "range_m": 60,
        "base_channels": 2,
    }
    path = tmp_path / "run_config.json"
    path.write_text(json.dumps(config))
    saved_config, saved_metrics = read_run(tmp_path, digest)
    save_tables(tmp_path, [("example", saved_config, saved_metrics)])
    assert (tmp_path / "summary.csv").is_file()
    assert (tmp_path / "per_class.csv").is_file()
    assert (tmp_path / "dice_comparison.png").is_file()
    second = tmp_path / "second"
    second.mkdir()
    shutil.copyfile(tmp_path / "best_dice.pt", second / "best_dice.pt")
    paths = tmp_path / "paths.toml"
    paths.write_text(
        f'[dataset]\nimage_root = "{tmp_path / "image"}"\nmask_root = "{tmp_path / "mask"}"\n'
        '[outputs]\ninspection_root = "outputs"\n'
    )
    compare_predictions(
        SimpleNamespace(config=paths, patch_indices=[0], device="cpu", output=tmp_path),
        {"patch_height": 16, "validation": [base_dataset.patch_metadata(0)]},
        [tmp_path, second],
        [("example", saved_config, saved_metrics), ("second", saved_config, saved_metrics)],
    )
    with Image.open(tmp_path / "comparison_patch_000.png") as figure:
        figure.verify()

    path.write_text(json.dumps(config | {"num_classes": 5}))
    with pytest.raises(ValueError, match="incompatible num_classes"):
        read_run(tmp_path, digest)
