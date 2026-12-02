import numpy as np
import pytest
import torch
from PIL import Image

from sonar_segmentation.datasets.sonar_dataset import SonarSegmentationDataset


@pytest.fixture
def dataset_paths(tmp_path):
    image_root = tmp_path / "images"
    image_root.mkdir()
    mask_root = tmp_path / "mask"
    for class_id in range(5):
        (mask_root / str(class_id)).mkdir(parents=True)
    return image_root, mask_root


def write_example(dataset_paths, name, image):
    image_root, mask_root = dataset_paths
    Image.fromarray(image).save(image_root / name)
    for class_id in range(5):
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        row = class_id // 2
        column = class_id % 2
        if row < mask.shape[0]:
            mask[row, column] = 255
        if class_id == 4:
            mask[0, 0] = 255
        Image.fromarray(mask).save(mask_root / str(class_id) / name)


@pytest.mark.parametrize("channel_count", [1, 3, 4], ids=["grayscale", "RGB", "RGBA"])
def test_returns_aligned_normalized_patches(dataset_paths, channel_count):
    pixels = np.array(
        [[0, 128, 255], [3, 4, 5], [6, 7, 8], [9, 10, 11], [12, 13, 14]], dtype=np.uint8
    )
    image = pixels
    if channel_count > 1:
        image = np.full((*pixels.shape, channel_count), 231, dtype=np.uint8)
        image[:, :, 0] = pixels
    write_example(dataset_paths, "01.png", image)

    dataset = SonarSegmentationDataset(*dataset_paths, ["01.png"], patch_height=2)

    assert len(dataset) == 2
    expected_masks = [
        [[0, 1, 5], [2, 3, 5]],
        [[4, 5, 5], [5, 5, 5]],
    ]
    for index, expected_mask in enumerate(expected_masks):
        patch, mask = dataset[index]
        row = index * 2
        assert patch.shape == (1, 2, 3)
        assert mask.shape == (2, 3)
        assert patch.dtype == torch.float32
        assert mask.dtype == torch.int64
        torch.testing.assert_close(patch, torch.tensor(pixels[None, row : row + 2]) / 255)
        torch.testing.assert_close(mask, torch.tensor(expected_mask))


def test_counts_patches_across_requested_images(dataset_paths):
    write_example(dataset_paths, "02.png", np.full((2, 3), 255, dtype=np.uint8))
    write_example(dataset_paths, "01.png", np.zeros((5, 3), dtype=np.uint8))

    dataset = SonarSegmentationDataset(*dataset_paths, ["02.png", "01.png"], patch_height=2)

    assert len(dataset) == 3
    assert dataset[0][0].min().item() == 1
    assert dataset[1][0].max().item() == 0
    with pytest.raises(IndexError):
        dataset[3]


def test_rejects_non_uint8_image(dataset_paths):
    write_example(dataset_paths, "01.png", np.full((2, 3), 1000, dtype=np.uint16))

    with pytest.raises(ValueError, match="Expected a uint8 sonar image"):
        SonarSegmentationDataset(*dataset_paths, ["01.png"], patch_height=2)


def test_rejects_mismatched_mask_shape(dataset_paths):
    write_example(dataset_paths, "01.png", np.zeros((2, 3), dtype=np.uint8))
    _, mask_root = dataset_paths
    for class_id in range(5):
        Image.fromarray(np.zeros((3, 3), dtype=np.uint8)).save(mask_root / str(class_id) / "01.png")

    with pytest.raises(ValueError, match="does not match mask shape"):
        SonarSegmentationDataset(*dataset_paths, ["01.png"], patch_height=2)
