import json

import pytest

from sonar_segmentation.datasets.split_io import load_split


@pytest.fixture
def split():
    def record(index):
        return {"image_name": "01.png", "patch_index": index, "y_start": 2 * index, "y_end": 2 * index + 2}

    return {
        "image_names": ["01.png"],
        "patch_height": 2,
        "train_ratio": 0.75,
        "gap_patches": 1,
        "train": [record(0)],
        "gap": [record(1)],
        "validation": [record(2)],
    }


def test_loads_saved_split(tmp_path, split):
    path = tmp_path / "split.json"
    path.write_text(json.dumps(split), encoding="utf-8")

    assert load_split(path) == split


@pytest.mark.parametrize("section", ["train", "gap", "validation"])
def test_requires_all_split_sections(tmp_path, split, section):
    del split[section]
    path = tmp_path / "split.json"
    path.write_text(json.dumps(split), encoding="utf-8")

    with pytest.raises(ValueError, match=section):
        load_split(path)


@pytest.mark.parametrize("height", [0, -1, True, 2.5])
def test_rejects_invalid_patch_height(tmp_path, split, height):
    split["patch_height"] = height
    path = tmp_path / "split.json"
    path.write_text(json.dumps(split), encoding="utf-8")

    with pytest.raises(ValueError, match="patch_height"):
        load_split(path)


@pytest.mark.parametrize("section", ["gap", "validation"])
def test_rejects_overlap_with_train(tmp_path, split, section):
    split[section] = [split["train"][0]]
    path = tmp_path / "split.json"
    path.write_text(json.dumps(split), encoding="utf-8")

    with pytest.raises(ValueError, match=f"Duplicate patch.*train.*{section}"):
        load_split(path)
