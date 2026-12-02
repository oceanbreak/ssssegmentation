import json

import numpy as np
import pytest

from sonar_segmentation.evaluation.metrics import segmentation_metrics


def test_perfect_prediction_and_json_for_absent_classes():
    target = np.array([[0, 1], [1, 0]])
    result = segmentation_metrics(target, target)

    assert result["macro_dice"] == result["macro_iou"] == 1
    assert result["per_class"]["0"] == {"tp": 2, "fp": 0, "fn": 0, "dice": 1, "iou": 1}
    assert result["per_class"]["4"] == {"tp": 0, "fp": 0, "fn": 0, "dice": None, "iou": None}
    assert set(result["per_class"]) == {"0", "1", "2", "3", "4"}
    encoded = json.dumps(result, allow_nan=False)
    assert '"dice": null' in encoded
    assert json.loads(encoded) == result


def test_complete_mismatch_counts_predicted_only_and_target_only_classes():
    result = segmentation_metrics(np.array([1, 1]), np.array([0, 0]))

    assert result["per_class"]["0"] == {"tp": 0, "fp": 0, "fn": 2, "dice": 0, "iou": 0}
    assert result["per_class"]["1"] == {"tp": 0, "fp": 2, "fn": 0, "dice": 0, "iou": 0}
    assert result["macro_dice"] == result["macro_iou"] == 0


def test_counts_ignore_target_pixels_and_macro_averages_defined_classes():
    prediction = np.array([0, 1, 0, 1, 1, 99])
    target = np.array([0, 0, 1, 1, 1, 5])
    result = segmentation_metrics(prediction, target)

    assert result["per_class"]["0"] == {"tp": 1, "fp": 1, "fn": 1, "dice": 0.5, "iou": 1 / 3}
    assert result["per_class"]["1"] == {"tp": 2, "fp": 1, "fn": 1, "dice": 2 / 3, "iou": 0.5}
    assert result["macro_dice"] == pytest.approx((0.5 + 2 / 3) / 2)
    assert result["macro_iou"] == pytest.approx((1 / 3 + 0.5) / 2)
    assert result["ignored_pixels"] == 1


@pytest.mark.parametrize(
    ("prediction", "target", "message"),
    [
        ([0], [[0]], "same shape"),
        ([0], [5], "No evaluated pixels"),
        ([5], [0], "Prediction contains"),
        ([0], [6], "Target contains"),
        ([0.0], [0], "integer class IDs"),
    ],
)
def test_rejects_invalid_input(prediction, target, message):
    with pytest.raises(ValueError, match=message):
        segmentation_metrics(np.array(prediction), np.array(target))
