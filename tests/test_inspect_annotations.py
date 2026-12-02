import numpy as np
from PIL import Image

from scripts.inspect_annotations import (
    REPO_ROOT,
    annotation_statistics,
    load_paths,
    load_sonar_image,
)
from sonar_segmentation.datasets.masks import merge_class_masks


def test_annotation_statistics():
    masks = {
        0: np.array([[255, 0], [0, 0]]),
        1: np.array([[1, 1], [0, 0]]),
        4: np.array([[1, 0], [-1, 0]]),
    }

    counts, percentages, overlap_count, overlap_percentage = annotation_statistics(
        merge_class_masks(masks), masks
    )

    np.testing.assert_array_equal(counts, [1, 1, 0, 0, 0, 2])
    np.testing.assert_allclose(percentages, [25, 25, 0, 0, 0, 50])
    assert overlap_count == 1
    assert overlap_percentage == 25


def test_load_paths_resolves_relative_paths_from_repo_root(tmp_path, monkeypatch):
    absolute_mask_root = tmp_path / "masks"
    config_path = tmp_path / "paths.toml"
    config_path.write_text(
        f'''[dataset]
image_root = "data/images"
mask_root = "{absolute_mask_root.as_posix()}"

[outputs]
inspection_root = "outputs/inspection"
''',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    assert load_paths(config_path) == (
        REPO_ROOT / "data/images",
        absolute_mask_root,
        REPO_ROOT / "outputs/inspection",
    )


def test_load_sonar_image_keeps_first_channel(tmp_path):
    pixels = np.array([[[0, 100, 200, 255], [42, 0, 90, 0]]], dtype=np.uint8)
    path = tmp_path / "01.png"
    Image.fromarray(pixels).save(path)

    image = load_sonar_image(path)

    np.testing.assert_array_equal(image, [[0, 42]])
    assert image.dtype == pixels.dtype
