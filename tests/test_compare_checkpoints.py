import csv
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from scripts import compare_checkpoints
from sonar_segmentation.models.unet import UNet


def write_checkpoint(path, predicted_class):
    model = UNet(base_channels=2)
    with torch.no_grad():
        model.classifier.weight.zero_()
        model.classifier.bias.zero_()
        model.classifier.bias[predicted_class] = 2
    torch.save(model.state_dict(), path)
    return model.state_dict()


def test_loads_checkpoint_in_eval_mode_and_reports_missing_file(tmp_path):
    path = tmp_path / "best.pt"
    expected = write_checkpoint(path, 1)

    model = compare_checkpoints.load_checkpoint(path, "cpu", 2)

    assert not model.training
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, expected[name])
    with pytest.raises(FileNotFoundError, match="Checkpoint not found.*missing.pt"):
        compare_checkpoints.load_checkpoint(tmp_path / "missing.pt", "cpu", 2)


def test_global_confusion_and_metrics_include_unselected_patches():
    image = torch.zeros(1, 2, 2)
    dataset = [
        (image, torch.tensor([[0, 1], [1, 5]])),
        (image, torch.tensor([[1, 1], [5, 5]])),
    ]

    class PredictZero(torch.nn.Module):
        def forward(self, image):
            assert torch.is_inference_mode_enabled()
            logits = torch.zeros(1, 5, *image.shape[-2:])
            logits[:, 0] = 1
            return logits

    matrix, metrics, predictions = compare_checkpoints.evaluate_checkpoint(
        PredictZero(), dataset, {0: dataset[0]}, "cpu"
    )

    expected = np.zeros((5, 5), dtype=int)
    expected[0, 0] = 1
    expected[1, 0] = 4
    np.testing.assert_array_equal(matrix, expected)
    assert metrics["ignored_pixels"] == 3
    assert metrics["per_class"]["0"] == {"tp": 1, "fp": 4, "fn": 0, "dice": 1 / 3, "iou": 1 / 5}
    assert metrics["macro_dice"] == pytest.approx(1 / 6)
    assert metrics["macro_iou"] == pytest.approx(1 / 10)
    assert set(predictions) == {0}


def test_cli_compares_checkpoints_on_same_validation_item(tmp_path, monkeypatch):
    best, last = tmp_path / "best.pt", tmp_path / "last.pt"
    write_checkpoint(best, 0)
    write_checkpoint(last, 1)

    class Dataset:
        def __len__(self):
            return 2

        def __getitem__(self, index):
            return torch.full((1, 16, 16), float(index)), torch.full((16, 16), index)

        def patch_metadata(self, index):
            return {"image_name": "03.png", "patch_index": index + 10, "y_start": 176, "y_end": 192}

    save_comparison = compare_checkpoints.save_comparison

    def check_panel_inputs(output, index, image, target, metadata, predictions):
        assert index == 1 and metadata["patch_index"] == 11
        assert (image == 1).all() and (target == 1).all()
        assert [label for label, _ in predictions] == ["best", "last"]
        for predicted_class, (_, prediction) in enumerate(predictions):
            assert (prediction == predicted_class).all()
        save_comparison(output, index, image, target, metadata, predictions)

    output = tmp_path / "comparison"
    monkeypatch.setattr(compare_checkpoints, "load_split", lambda _: {"patch_height": 16, "validation": []})
    monkeypatch.setattr(compare_checkpoints, "load_paths", lambda _: (tmp_path,) * 3)
    monkeypatch.setattr(compare_checkpoints, "SonarSegmentationDataset", lambda *args, **kwargs: Dataset())
    monkeypatch.setattr(compare_checkpoints, "save_comparison", check_panel_inputs)
    monkeypatch.setattr(sys, "argv", [
        "compare_checkpoints.py", "--config", "paths.toml", "--split", "split.json",
        "--checkpoints", str(best), str(last), "--output", str(output),
        "--device", "cpu", "--base-channels", "2", "--patch-indices", "1",
    ])
    compare_checkpoints.main()

    with (output / "metrics_comparison.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 12
    assert [row["checkpoint"] for row in rows if row["class_name"] == "macro"] == ["best", "last"]
    for filename in ("comparison_patch_001.png", "confusion_best.png", "confusion_last.png", "metrics_comparison.png"):
        with Image.open(output / filename) as figure:
            assert figure.format == "PNG"
            figure.verify()
