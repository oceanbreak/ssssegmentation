import numpy as np


NUM_CLASSES = 5
IGNORE_INDEX = 5


def segmentation_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    num_classes: int = NUM_CLASSES,
    ignore_index: int = IGNORE_INDEX,
) -> dict:
    """Calculate JSON-ready Dice and IoU on pixels with an evaluated target."""
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target must have the same shape.")
    if not (
        np.issubdtype(prediction.dtype, np.integer)
        and np.issubdtype(target.dtype, np.integer)
    ):
        raise ValueError("Prediction and target must contain integer class IDs.")

    valid = target != ignore_index
    if not valid.any():
        raise ValueError(f"No evaluated pixels: all target pixels have ignore_index={ignore_index}.")
    predicted = prediction[valid]
    expected = target[valid]
    if ((predicted < 0) | (predicted >= num_classes)).any():
        raise ValueError("Prediction contains an out-of-range class ID on evaluated pixels.")
    if ((expected < 0) | (expected >= num_classes)).any():
        raise ValueError("Target contains an out-of-range class ID.")

    per_class = {}
    dice_scores = []
    iou_scores = []
    for class_id in range(num_classes):
        predicted_class = predicted == class_id
        expected_class = expected == class_id
        tp = int(np.count_nonzero(predicted_class & expected_class))
        fp = int(np.count_nonzero(predicted_class)) - tp
        fn = int(np.count_nonzero(expected_class)) - tp

        union = tp + fp + fn
        dice = iou = None
        if union:
            dice = 2 * tp / (union + tp)
            iou = tp / union
            dice_scores.append(dice)
            iou_scores.append(iou)

        per_class[str(class_id)] = {"tp": tp, "fp": fp, "fn": fn, "dice": dice, "iou": iou}

    return {
        "per_class": per_class,
        "macro_dice": sum(dice_scores) / len(dice_scores),
        "macro_iou": sum(iou_scores) / len(iou_scores),
        "ignored_pixels": int(target.size - np.count_nonzero(valid)),
    }
