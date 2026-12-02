import numpy as np
import pytest

from scripts.inspect_slicing import select_patch_pair


def test_selects_aligned_image_and_mask_patches():
    image = np.arange(15).reshape(5, 3)
    mask = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]])

    y_start, image_patch, mask_patch, patch_count = select_patch_pair(image, mask, 2, 1)

    assert y_start == 2
    assert patch_count == 2
    assert image_patch.shape == mask_patch.shape == (2, 3)
    np.testing.assert_array_equal(image_patch, image[2:4])
    np.testing.assert_array_equal(mask_patch, mask[2:4])


def test_rejects_mismatched_image_and_mask_shapes():
    with pytest.raises(ValueError, match="does not match mask shape"):
        select_patch_pair(np.zeros((4, 3)), np.zeros((4, 2)), 2, 0)


@pytest.mark.parametrize("patch_index", [-1, 2])
def test_rejects_out_of_range_index(patch_index):
    image = np.zeros((4, 3))

    with pytest.raises(ValueError, match="Available patches: 2"):
        select_patch_pair(image, image, 2, patch_index)


def test_reports_when_no_complete_patches_are_available():
    image = np.zeros((1, 3))

    with pytest.raises(ValueError, match="No complete patches available"):
        select_patch_pair(image, image, 2, 0)
