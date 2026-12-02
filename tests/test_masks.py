import numpy as np
import pytest

from sonar_segmentation.datasets.masks import merge_class_masks


def test_merges_non_overlapping_masks():
    masks = {
        1: np.array([[255, 0, 0]]),
        4: np.array([[0, 1, 1]]),
    }

    merged = merge_class_masks(masks)

    np.testing.assert_array_equal(merged, [[1, 4, 4]])
    assert merged.dtype == np.uint8


def test_lower_class_id_wins_on_overlap():
    masks = {
        0: np.array([[1, 0]]),
        3: np.array([[1, 1]]),
    }

    np.testing.assert_array_equal(merge_class_masks(masks), [[0, 3]])


def test_pixels_without_positive_values_are_other():
    masks = {2: np.array([[0, -1, 1]])}

    np.testing.assert_array_equal(merge_class_masks(masks), [[5, 5, 2]])


def test_empty_masks_raise_value_error():
    with pytest.raises(ValueError):
        merge_class_masks({})


def test_mismatched_shapes_raise_value_error():
    with pytest.raises(ValueError):
        merge_class_masks({1: np.zeros((2, 3)), 2: np.zeros((3, 2))})


def test_non_2d_mask_raises_value_error():
    with pytest.raises(ValueError):
        merge_class_masks({1: np.zeros((2, 3, 1))})


@pytest.mark.parametrize("class_id", [-1, 5, 2.5])
def test_invalid_class_id_raises_value_error(class_id):
    with pytest.raises(ValueError):
        merge_class_masks({class_id: np.ones((2, 3))})


def test_does_not_modify_input_masks():
    masks = {0: np.array([[1, 0]]), 4: np.array([[255, 1]])}
    original_masks = {class_id: mask.copy() for class_id, mask in masks.items()}

    merge_class_masks(masks)

    for class_id, mask in masks.items():
        np.testing.assert_array_equal(mask, original_masks[class_id])
