import csv
import json
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from scripts import evaluate_camera_ablation as ablation
from scripts.train_geometry import experiment_variant, run_prefix
from sonar_segmentation.datasets.camera_hints import CameraHintDataset
from sonar_segmentation.evaluation.metrics import segmentation_metrics
from sonar_segmentation.models.unet import UNet


class Source:
    def __init__(self):
        self.labels = np.full((32, 32), 5, dtype=np.uint8)
        self.labels[:, 14:18] = 0
        self.labels[:, 7:14] = 1            # PORT hint: mud.
        self.labels[:, 18:25] = 3           # STBD hint: sand.
        self.labels[:, 13] = 2              # Disagrees, but inside PORT window.
        self.labels[:, 18] = 2              # Disagrees, but inside STBD window.
        self.labels[:, 6] = 1               # Same as hint, outside window.
        self.labels[:16, 5] = 3             # 16 changed sand pixels on PORT.
        self.labels[16:, 3:6] = 4           # 48 changed stone pixels on PORT.
        self.labels[16:, 26:29] = 1         # 48 changed mud pixels on STBD.
        self.labels[16, 18:25] = 5          # Unknown STBD excludes three of them.

    def __len__(self):
        return 2

    def patch_metadata(self, index):
        return {"image_name": "01.png", "patch_index": index, "y_start": index * 16, "y_end": (index + 1) * 16}

    def patch_labels(self, index):
        return self.labels[index * 16:(index + 1) * 16]

    def image_labels(self, _):
        return self.labels

    def __getitem__(self, index):
        image = torch.full((1, 16, 32), 0.1 + 0.5 * index)
        return image, torch.tensor(self.patch_labels(index), dtype=torch.int64)


def test_hint_transforms_only_modify_the_requested_channels():
    dataset = CameraHintDataset(Source(), "camera_hint")
    inputs = dataset[0][0].unsqueeze(0)
    original = inputs.clone()

    torch.testing.assert_close(ablation.ablate_inputs(inputs, "correct_hints"), original)
    zero = ablation.ablate_inputs(inputs, "zero_hints")
    assert torch.equal(zero[:, 0], original[:, 0]) and not zero[:, 1:].any()
    swapped = ablation.ablate_inputs(inputs, "swapped_mud_sand")
    assert torch.equal(swapped[:, [0, 2, 4]], original[:, [0, 2, 4]])
    assert torch.equal(swapped[:, 1], original[:, 3]) and torch.equal(swapped[:, 3], original[:, 1])
    assert set(swapped[:, 1:].unique().tolist()) == {0, 1}
    assert torch.equal(inputs, original)
    assert torch.equal(ablation.ablate_inputs(inputs, ablation.BASELINE), original[:, :1])


def test_modes_share_targets_and_fixed_changed_soil_mask_and_aggregate_globally(monkeypatch):
    camera = CameraHintDataset(Source(), "camera_hint")
    masks = ablation.fixed_changed_masks(camera)
    assert masks[0].sum() == 16 and masks[1].sum() == 93
    assert not masks[0][:, [6, 13, 18]].any()
    assert not masks[1][0, 16:].any()
    assert all(not mask.flags.writeable for mask in masks)

    def unexpected(*args):
        pytest.fail("Ablation must reuse the fixed mask rather than recompute it.")

    monkeypatch.setattr(camera, "changed_soil_targets", unexpected)

    class PredictMud(torch.nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.tensor([2., 0., 0., 0.]))
            self.channels = channels

        def forward(self, inputs):
            assert not self.training and torch.is_inference_mode_enabled()
            assert inputs.shape[1] == self.channels
            return self.bias[None, :, None, None].expand(1, 4, *inputs.shape[-2:])

    camera_model, baseline = PredictMud(5), PredictMud(1)
    weights = camera_model.bias.detach().clone()
    camera_model.train()
    targets = np.stack([camera[index][1].numpy() for index in range(len(camera))])
    truth = targets.copy()
    predicted = np.zeros_like(truth)
    expected = segmentation_metrics(predicted, truth, 4, -100)
    for mode in (*ablation.MODES, ablation.BASELINE):
        result = ablation.evaluate_mode(baseline if mode == ablation.BASELINE else camera_model, camera, masks, mode, "cpu")
        assert result["macro_dice"] == expected["macro_dice"]
        assert result["macro_iou"] == expected["macro_iou"]
        assert result["evaluated_pixels"] == int(np.count_nonzero(truth != -100))
        changed = result["changed_soil"]
        assert changed["evaluated_pixels"] == 109
        assert changed["evaluated_pixels_by_class"] == {"1": 45, "2": 0, "3": 16, "4": 48}
        assert result["changed_soil_macro_dice"] == pytest.approx((2 * 45 / (45 + 109)) / 3)
        assert result["changed_soil_macro_iou"] == pytest.approx((45 / 109) / 3)
        assert np.isfinite(result["validation_loss"])
        np.testing.assert_array_equal(np.stack([camera[index][1].numpy() for index in range(len(camera))]), truth)
    assert torch.equal(camera_model.bias, weights)


def test_writes_ablation_reports_without_changing_checkpoint(tmp_path, monkeypatch):
    source = Source()
    checkpoint, baseline = tmp_path / "best_dice.pt", tmp_path / "baseline.pt"
    for path, channels in ((checkpoint, 5), (baseline, 1)):
        torch.save(UNet(in_channels=channels, num_classes=4, base_channels=2).state_dict(), path)
    original = checkpoint.read_bytes()
    split = tmp_path / "split.json"
    split.write_text("{}")
    monkeypatch.setattr(ablation, "load_split", lambda _: {
        "patch_height": 16, "validation": [source.patch_metadata(i) for i in range(len(source))],
    })
    monkeypatch.setattr(ablation, "load_paths", lambda _: (tmp_path,) * 3)
    monkeypatch.setattr(ablation, "SonarSegmentationDataset", lambda *args, **kwargs: source)
    output = tmp_path / "reports"
    monkeypatch.setattr(sys, "argv", ["evaluate_camera_ablation.py", "--config", "paths.toml",
                                    "--split", str(split), "--checkpoint", str(checkpoint),
                                    "--baseline-checkpoint", str(baseline), "--device", "cpu",
                                    "--base-channels", "2", "--patch-index", "1", "--output", str(output)])
    ablation.main()

    with (output / "ablation_comparison.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["mode"] for row in rows] == [*ablation.MODES, ablation.BASELINE]
    assert [int(row["changed_soil_evaluated_pixels"]) for row in rows] == [109] * 4
    metrics = json.loads((output / "ablation_metrics.json").read_text())
    assert metrics["config"]["patch_index"] == 1 and metrics["config"]["baseline_evaluated"]
    assert metrics["config"]["validation_patches"] == 2 and len(metrics["config"]["split_sha256"]) == 64
    for name in ("ablation_metrics.png", "ablation_predictions.png"):
        with Image.open(output / name) as figure:
            figure.verify()
    assert checkpoint.read_bytes() == original
    with pytest.raises(SystemExit) as error:
        ablation.main()
    assert error.value.code == 1


def test_new_run_names_distinguish_scheduler_aug_and_geometry_both():
    variant = experiment_variant(True, True)
    assert variant == "scheduler_aug"
    assert run_prefix("camera_hint", variant, "time") == "camera_hint_scheduler_aug_time_"
    assert run_prefix("both", variant, "time") == "both_scheduler_aug_time_"
    assert run_prefix("both", experiment_variant(False, False), "time") == "both_control_time_"
