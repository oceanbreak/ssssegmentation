import csv
import json

import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts import train


def make_loader():
    images = torch.zeros(3, 1, 2, 2)
    masks = torch.tensor([[[0, 5], [5, 5]], [[0, 1], [1, 1]], [[5, 5], [5, 5]]])
    return DataLoader(TensorDataset(images, masks), batch_size=1)


def test_train_updates_weights_and_skips_ignored_batch():
    model = nn.Conv2d(1, 5, kernel_size=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    before = model.bias.detach().clone()

    loss, metrics = train.run_epoch(model, make_loader(), "cpu", "train", optimizer)

    assert metrics is None and loss > 0
    assert not torch.equal(model.bias, before)
    assert optimizer.state[model.bias]["step"].item() == 2


def test_epoch_losses_and_global_metrics_exclude_ignored_pixels():
    model = nn.Conv2d(1, 5, kernel_size=1)
    with torch.no_grad():
        model.bias.copy_(torch.tensor([2.0, 0.0, 0.0, 0.0, 0.0]))
    before = {name: value.clone() for name, value in model.state_dict().items()}
    loader = make_loader()
    optimizer = torch.optim.Adam(model.parameters(), lr=0)

    train_loss, _ = train.run_epoch(model, loader, "cpu", "train", optimizer)
    val_loss, metrics = train.run_epoch(model, loader, "cpu", "validation")

    expected = torch.logsumexp(before["bias"], dim=0).item() - 4 / 5
    assert train_loss == pytest.approx(expected)
    assert val_loss == pytest.approx(expected)
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])
    assert not model.training
    assert metrics["ignored_pixels"] == 7
    assert metrics["per_class"]["0"] == {"tp": 2, "fp": 3, "fn": 0, "dice": 4 / 7, "iou": 2 / 5}
    assert metrics["per_class"]["1"] == {"tp": 0, "fp": 0, "fn": 3, "dice": 0, "iou": 0}
    assert metrics["per_class"]["2"]["dice"] is None
    assert metrics["macro_dice"] == pytest.approx(2 / 7)
    assert metrics["macro_iou"] == pytest.approx(1 / 5)


def test_epoch_with_no_evaluated_pixels_raises():
    batch = (torch.zeros(1, 1, 2, 2), torch.full((1, 2, 2), 5))
    with pytest.raises(ValueError, match="no pixels outside ignore_index=5"):
        train.run_epoch(nn.Conv2d(1, 5, 1), [batch], "cpu", "validation")


def test_saves_history_plots_and_best_checkpoint_without_replacing_ties(tmp_path, monkeypatch):
    model = nn.Conv2d(1, 5, kernel_size=1)
    loader = make_loader()
    val_losses = iter((0.8, 0.5, 0.5))
    dice_scores = iter((0.5, 0.6, 0.7))
    trained_epochs = iter((1, 2, 3))

    def fixed_epoch(model, loader, device, description, optimizer=None):
        if optimizer is not None:
            epoch = next(trained_epochs)
            with torch.no_grad():
                model.bias.zero_()
                model.bias[epoch] = 1
            return 1.0, None
        return next(val_losses), {"macro_dice": next(dice_scores), "macro_iou": 0.4, "per_class": {}}

    save_prediction = train.save_prediction

    def check_prediction(image, mask, prediction, output):
        assert image.shape == mask.shape == prediction.shape == (2, 2)
        assert (prediction == 2).all()
        save_prediction(image, mask, prediction, output)

    monkeypatch.setattr(train, "run_epoch", fixed_epoch)
    monkeypatch.setattr(train, "save_prediction", check_prediction)
    train.train(model, loader, loader, "cpu", 3, 0.001, tmp_path)

    with (tmp_path / "history.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [int(row["epoch"]) for row in rows] == [1, 2, 3]
    assert [float(row["val_loss"]) for row in rows] == [0.8, 0.5, 0.5]
    best = torch.load(tmp_path / "best.pt", weights_only=True)
    last = torch.load(tmp_path / "last.pt", weights_only=True)
    assert best["bias"].argmax().item() == 2
    assert last["bias"].argmax().item() == 3
    best_dice = torch.load(tmp_path / "best_dice.pt", weights_only=True)
    assert best_dice["bias"].argmax().item() == 3
    assert json.loads((tmp_path / "best_epochs.json").read_text()) == {
        "best_loss_epoch": 2, "best_dice_epoch": 3,
    }
    assert json.loads((tmp_path / "best_metrics.json").read_text())["epoch"] == 2
    for filename in ("loss.png", "metrics.png", "prediction.png"):
        with Image.open(tmp_path / filename) as figure:
            assert figure.format == "PNG"
            figure.verify()
