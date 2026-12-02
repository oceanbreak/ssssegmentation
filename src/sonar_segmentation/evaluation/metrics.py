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
    counts, ignored_pixels = segmentation_counts(prediction, target, num_classes, ignore_index)
    return summarize_segmentation_counts(counts, ignored_pixels)


def segmentation_counts(
    prediction: np.ndarray,
    target: np.ndarray,
    num_classes: int = NUM_CLASSES,
    ignore_index: int = IGNORE_INDEX,
) -> tuple[np.ndarray, int]:
    """Return one row of TP, FP and FN per class, plus the ignored pixel count."""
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

    counts = np.zeros((num_classes, 3), dtype=np.int64)
    for class_id in range(num_classes):
        predicted_class = predicted == class_id
        expected_class = expected == class_id
        tp = int(np.count_nonzero(predicted_class & expected_class))
        fp = int(np.count_nonzero(predicted_class)) - tp
        fn = int(np.count_nonzero(expected_class)) - tp

        counts[class_id] = (tp, fp, fn)
    return counts, int(target.size - np.count_nonzero(valid))


def summarize_segmentation_counts(counts: np.ndarray, ignored_pixels: int) -> dict:
    """Calculate JSON-ready metrics from counts summed over one or more batches."""
    per_class = {}
    dice_scores = []
    iou_scores = []
    for class_id, row in enumerate(counts):
        tp, fp, fn = map(int, row)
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
        "macro_dice": sum(dice_scores) / len(dice_scores) if dice_scores else None,
        "macro_iou": sum(iou_scores) / len(iou_scores) if iou_scores else None,
        "ignored_pixels": ignored_pixels,
    }
