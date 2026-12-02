import numpy as np
import pytest
from PIL import Image

from sonar_segmentation.datasets.mask_io import load_class_masks


@pytest.fixture
def mask_root(tmp_path):
    root = tmp_path / "mask"
    for class_id in range(5):
        directory = root / str(class_id)
        directory.mkdir(parents=True)
        pixels = np.array([[0, 1000 + class_id], [255, 0]], dtype=np.uint16)
        Image.fromarray(pixels).save(directory / "01.png")
    return root


def test_loads_five_masks(mask_root):
    masks = load_class_masks(mask_root, "01.png")

    assert masks.keys() == set(range(5))
    for class_id, mask in masks.items():
        np.testing.assert_array_equal(mask, [[0, 1000 + class_id], [255, 0]])


def test_identical_rgb_channels_become_one_channel(mask_root):
    pixels = np.array([[0, 17], [255, 32]], dtype=np.uint8)
    rgb = np.stack((pixels, pixels, pixels), axis=-1)
    Image.fromarray(rgb).save(mask_root / "2" / "01.png")

    masks = load_class_masks(mask_root, "01.png")

    np.testing.assert_array_equal(masks[2], pixels)


def test_missing_mask_raises_file_not_found_error(mask_root):
    (mask_root / "3" / "01.png").unlink()

    with pytest.raises(FileNotFoundError, match=r"class 3.*01\.png"):
        load_class_masks(mask_root, "01.png")


def test_different_rgb_channels_raise_value_error(mask_root):
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    rgb[0, 0, 2] = 1
    Image.fromarray(rgb).save(mask_root / "4" / "01.png")

    with pytest.raises(ValueError, match=r"RGB channels differ.*01\.png"):
        load_class_masks(mask_root, "01.png")
