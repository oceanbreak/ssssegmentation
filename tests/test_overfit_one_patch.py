import csv
import json
import math
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from scripts import overfit_one_patch
from sonar_segmentation.models.unet import UNet


def test_overfit_saves_training_artifacts(tmp_path, monkeypatch):
    image = torch.linspace(0, 1, 256).reshape(1, 16, 16)
    mask = (image[0] > 0.5).to(torch.int64)
    mask[0, 0] = 5
    monkeypatch.setattr(overfit_one_patch, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(overfit_one_patch, "load_paths", lambda _: (tmp_path,) * 3)
    monkeypatch.setattr(overfit_one_patch, "SonarSegmentationDataset", lambda *args: [(image, mask)])
    monkeypatch.setattr(sys, "argv", [
        "overfit_one_patch.py", "--config", "paths.toml", "--image-name", "01.png",
        "--device", "cpu", "--base-channels", "2", "--steps", "11",
    ])

    plot_steps = []
    save_plot = overfit_one_patch.save_loss_plot

    def track_loss_plot(losses, output):
        plot_steps.append(len(losses))
        save_plot(losses, output)

    save_prediction = overfit_one_patch.save_prediction

    def check_prediction(image_array, ground_truth, prediction, output):
        assert image_array.shape == ground_truth.shape == prediction.shape == (16, 16)
        np.testing.assert_array_equal(ground_truth, mask.numpy())
        assert ((prediction >= 0) & (prediction < 5)).all()
        save_prediction(image_array, ground_truth, prediction, output)

    monkeypatch.setattr(overfit_one_patch, "save_loss_plot", track_loss_plot)
    monkeypatch.setattr(overfit_one_patch, "save_prediction", check_prediction)

    overfit_one_patch.main()

    run_dir, = (tmp_path / "outputs" / "overfit").iterdir()
    assert run_dir.name.startswith("01_patch_0_")
    with (run_dir / "loss.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [int(row["step"]) for row in rows] == list(range(1, 12))
    assert all(math.isfinite(float(row["loss"])) for row in rows)
    assert plot_steps == [10, 11]

    torch.manual_seed(42)
    initial_model = UNet(base_channels=2)
    saved_model = UNet(base_channels=2)
    saved_model.load_state_dict(torch.load(run_dir / "model.pt", weights_only=True))
    assert any(
        not torch.equal(before, after)
        for before, after in zip(initial_model.parameters(), saved_model.parameters())
    )
    for filename in ("loss.png", "prediction.png"):
        with Image.open(run_dir / filename) as figure:
            assert figure.format == "PNG"
            figure.verify()
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    assert config["steps"] == 11
    assert config["torch_version"] == torch.__version__
    assert config["num_classes"] == config["ignore_index"] == 5
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["ignored_pixels"] == 1
    assert set(metrics["per_class"]) == {"0", "1", "2", "3", "4"}


def test_overfit_rejects_all_ignored_patch(tmp_path):
    model = UNet(base_channels=2)
    images = torch.zeros(1, 1, 16, 16)
    masks = torch.full((1, 16, 16), 5)

    with pytest.raises(ValueError, match="no trainable pixels"):
        overfit_one_patch.train_patch(model, images, masks, 1, 0.001, tmp_path)
