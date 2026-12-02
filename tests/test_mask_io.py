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
        with Image.open(mask_root / str(class_id) / "01.png") as original:
            assert mask.dtype == np.asarray(original).dtype


@pytest.mark.parametrize("extra_channels", [(None, None), (64, 128), (64, 128, 0)])
def test_multichannel_mask_keeps_first_channel(mask_root, extra_channels):
    first = np.array([[0, 17], [255, 32]], dtype=np.uint8)
    channels = [first]
    for value in extra_channels:
        channels.append(first if value is None else np.full_like(first, value))
    Image.fromarray(np.stack(channels, axis=-1)).save(mask_root / "2" / "01.png")

    mask = load_class_masks(mask_root, "01.png")[2]

    np.testing.assert_array_equal(mask, first)
    assert mask.dtype == first.dtype


def test_missing_mask_raises_file_not_found_error(mask_root):
    (mask_root / "3" / "01.png").unlink()

    with pytest.raises(FileNotFoundError, match=r"class 3.*01\.png"):
        load_class_masks(mask_root, "01.png")
