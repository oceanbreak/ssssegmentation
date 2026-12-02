import numpy as np
import pytest

from sonar_segmentation.datasets.slicing import slice_horizontal


def test_slices_complete_patches_without_copying():
    array = np.arange(30, dtype=np.uint16).reshape(6, 5)
    original = array.copy()

    patches = slice_horizontal(array, patch_height=np.int64(2))

    assert [y_start for y_start, _ in patches] == [0, 2, 4]
    for y_start, patch in patches:
        assert patch.shape == (2, 5)
        assert patch.dtype == array.dtype
        assert np.shares_memory(patch, array)
        np.testing.assert_array_equal(patch, original[y_start : y_start + 2])
    np.testing.assert_array_equal(array, original)


def test_discards_incomplete_final_patch():
    array = np.arange(15).reshape(5, 3)

    patches = slice_horizontal(array, patch_height=2)

    assert [y_start for y_start, _ in patches] == [0, 2]
    np.testing.assert_array_equal(patches[-1][1], array[2:4])


def test_returns_no_patches_if_array_is_too_short():
    assert slice_horizontal(np.zeros((1, 3)), patch_height=2) == []


def test_rejects_three_dimensional_array():
    with pytest.raises(ValueError, match="two-dimensional"):
        slice_horizontal(np.zeros((4, 3, 1)))


@pytest.mark.parametrize("patch_height", [0, -2, 2.0, True])
def test_rejects_invalid_patch_height(patch_height):
    with pytest.raises(ValueError, match="positive integer"):
        slice_horizontal(np.zeros((4, 3)), patch_height=patch_height)
