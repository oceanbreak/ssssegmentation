import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from scripts.inspect_camera_hints import hint_statistics, save_patch
from sonar_segmentation.datasets.camera_hints import CameraHintDataset, extract_camera_labels, labels_at_first_return
from sonar_segmentation.datasets.geometry import GeometryDataset
from sonar_segmentation.datasets.sonar_dataset import SonarSegmentationDataset
from sonar_segmentation.datasets.split_io import load_split


def test_seven_pixel_outward_windows_vote_only_for_soils_and_break_ties():
    labels = np.full((2, 24), 5, dtype=np.uint8)
    labels[0, 3:10] = [4, 4, 2, 2, 0, 5, 5]
    labels[0, 14:21] = [1, 1, 1, 3, 3, 0, 5]
    labels[0, [2, 10, 11]] = 4
    labels[0, [12, 13, 21]] = 3
    labels[1, [2, 21]] = 1  # Eighth pixel on each side must not vote.
    before = labels.copy()

    port, starboard = labels_at_first_return(labels, np.tile([9.75, 13.25], (2, 1)))

    np.testing.assert_array_equal(port, [2, -1])
    np.testing.assert_array_equal(starboard, [1, -1])
    assert port.shape == starboard.shape == (2,)
    assert port.dtype == starboard.dtype == np.int8
    np.testing.assert_array_equal(labels, before)


def test_configurable_window_clips_at_outer_edge():
    labels = np.array([[4, 2, 5, 0, 0, 5, 3, 1]], dtype=np.uint8)
    # Positions beyond the edge cannot repeat the outer pixel and win the vote.
    p, s = labels_at_first_return(labels, np.array([[1.0, 6.0]]), window_pixels=20)
    np.testing.assert_array_equal([p, s], [[2], [1]])
    p, s = labels_at_first_return(labels, np.array([[1.0, 6.0]]), window_pixels=1)
    np.testing.assert_array_equal([p, s], [[2], [3]])


@pytest.mark.parametrize("window", [0, -1, 1.5, True])
def test_rejects_invalid_window(window):
    with pytest.raises(ValueError, match="positive integer"):
        labels_at_first_return(np.zeros((1, 8)), np.array([[1, 6]]), window)


def test_extracts_using_restored_fractional_boundary_on_full_image():
    labels = np.full((3, 16), 5, dtype=np.uint8)
    labels[:, 6:10] = 0
    labels[1, 7] = 4  # Detected PORT boundary is invalid for this row.
    labels[2, 5] = 0  # PORT first return shifts from column 5 to 4.
    labels[1, 4:6] = [2, 3]
    labels[:, 10] = 4
    original = labels.copy()
    port, starboard = extract_camera_labels(labels, "01.png", window_pixels=1)
    assert port[1] == 2  # Interpolated column is 4.5, sampled outward at 4.
    np.testing.assert_array_equal(starboard, [4, 4, 4])
    np.testing.assert_array_equal(labels, original)


def write_source(tmp_path, labels):
    image_root, mask_root = tmp_path / "images", tmp_path / "mask"
    image_root.mkdir()
    pixels = np.arange(labels.size, dtype=np.uint8).reshape(labels.shape)
    Image.fromarray(pixels).save(image_root / "01.png")
    for class_id in range(5):
        folder = mask_root / str(class_id)
        folder.mkdir(parents=True)
        Image.fromarray(np.uint8(labels == class_id)).save(folder / "01.png")
    return image_root, mask_root


def test_dataset_caches_vectors_and_builds_ordered_float32_channels(tmp_path, monkeypatch):
    labels = np.full((8, 24), 5, dtype=np.uint8)
    labels[:, 10:14] = 0
    labels[:4, 8:10], labels[:4, 14:16] = 1, 2
    labels[4:7, 8:10], labels[4:7, 14:16] = 3, 4
    image_root, mask_root = write_source(tmp_path, labels)
    records = [
        {"image_name": "01.png", "patch_index": index, "y_start": index * 4, "y_end": (index + 1) * 4}
        for index in (1, 0)
    ]
    dataset = SonarSegmentationDataset(image_root, mask_root, patch_height=4, patch_records=records)
    full_calls = []
    read_labels = dataset.image_labels

    def track_labels(name):
        full_calls.append(name)
        return read_labels(name)

    monkeypatch.setattr(dataset, "image_labels", track_labels)
    camera = CameraHintDataset(dataset, "camera_hint")
    intensity = CameraHintDataset(dataset)
    legacy = GeometryDataset(dataset)
    guided, target = camera[0]
    plain, plain_target = intensity[0]
    legacy_image, legacy_target = legacy[0]
    assert guided.shape == (5, 4, 24) and guided.dtype == torch.float32
    assert target.shape == (4, 24) and target.dtype == torch.int64
    assert torch.equal(guided[:1], plain) and torch.equal(plain, legacy_image)
    assert torch.equal(target, plain_target) and torch.equal(target, legacy_target)
    assert (guided[3, :3, :12] == 1).all() and (guided[4, :3, 12:] == 1).all()
    assert (guided[1:, 3] == 0).all() and (guided[1:, :3].sum(dim=0) == 1).all()
    assert (target[:, 10:14] == -100).all() and (target[3] == -100).all()
    other, _ = camera[1]
    assert (other[1, :, :12] == 1).all() and (other[2, :, 12:] == 1).all()
    assert len(camera) == 2 and full_calls == ["01.png"]
    port, starboard = camera.image_hints("01.png")
    assert len(port) == len(starboard) == 8
    assert not port.flags.writeable and not starboard.flags.writeable
    np.testing.assert_array_equal(read_labels("01.png"), labels)

    output = tmp_path / "patch.png"
    save_patch(output, dataset, camera, 0, "validation", 0, 7)
    with Image.open(output) as image:
        image.verify()
    saved = json.loads(output.with_suffix(".json").read_text())
    assert saved["patch"] == records[0]
    assert saved["rows_with_unknown"] == 1
    assert saved["rows_with_different_known_classes"] == 3


def test_transition_statistics_do_not_smooth_or_bridge_unknown():
    port = np.array([1, 2, 1, -1, 3], dtype=np.int8)
    starboard = np.array([1, 1, 1, 1, -1], dtype=np.int8)
    stats = hint_statistics(port, starboard, row_start=10)
    assert stats["rows_with_unknown"] == 2 and stats["rows_with_different_known_classes"] == 1
    assert stats["PORT"]["adjacent_known_transitions"] == 2
    assert stats["PORT"]["one_row_reversals"] == 1
    assert stats["PORT"]["reversal_examples"] == [{"row": 11, "classes": [1, 2, 1]}]


def test_fixed_split_validation_records_keep_original_offsets(monkeypatch, tmp_path):
    split = load_split(Path(__file__).resolve().parents[1] / "configs/split_v1.json")
    records = [split["validation"][0], split["validation"][-1]]

    def small_source(_image_root, _mask_root, name, height):
        count = max(record["patch_index"] for record in records if record["image_name"] == name) + 1
        labels = np.ones((count * height, 8), dtype=np.uint8)
        labels[:, 3:5] = 0
        labels[records[0]["y_start"] if name == "01.png" else records[-1]["y_start"], :3] = 2
        image = np.zeros_like(labels)
        pairs = [(image[start:start + height], labels[start:start + height])
                 for start in range(0, labels.shape[0], height)]
        return pairs, labels

    monkeypatch.setattr(SonarSegmentationDataset, "_load_patches", staticmethod(small_source))
    base = SonarSegmentationDataset(tmp_path, tmp_path, patch_records=records)
    camera = CameraHintDataset(base, "camera_hint")
    for index, record in enumerate(records):
        assert base.patch_metadata(index) == record
        port, starboard = camera.patch_hints(index)
        assert port[0] == 2 and (port[1:] == 1).all() and (starboard == 1).all()
    assert [record["image_name"] for record in records] == ["01.png", "03.png"]
