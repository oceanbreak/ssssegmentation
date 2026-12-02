import pytest

from sonar_segmentation.datasets.splitting import split_patch_indices


def test_default_split_is_ordered_disjoint_and_complete():
    split = split_patch_indices(8)

    assert split == {"train": list(range(6)), "gap": [6], "validation": [7]}
    ordered = split["train"] + split["gap"] + split["validation"]
    assert ordered == list(range(8))
    assert len(set(ordered)) == len(ordered)
    assert split == split_patch_indices(8)


def test_custom_ratio_and_gap():
    assert split_patch_indices(8, train_ratio=0.5, gap_patches=2) == {
        "train": [0, 1, 2, 3], "gap": [4, 5], "validation": [6, 7]
    }


def test_smallest_feasible_default_split_keeps_validation():
    assert split_patch_indices(3) == {"train": [0], "gap": [1], "validation": [2]}


def test_zero_gap_and_small_ratio_keep_train():
    assert split_patch_indices(2, train_ratio=0.1, gap_patches=0) == {
        "train": [0], "gap": [], "validation": [1]
    }


@pytest.mark.parametrize("num_patches", [0, 1, 2])
def test_rejects_too_few_patches(num_patches):
    with pytest.raises(ValueError, match="non-empty train and validation"):
        split_patch_indices(num_patches)


@pytest.mark.parametrize("train_ratio", [-0.1, 0, 1, 1.1, float("nan"), True])
def test_rejects_invalid_ratio(train_ratio):
    with pytest.raises(ValueError, match="train_ratio"):
        split_patch_indices(8, train_ratio=train_ratio)


@pytest.mark.parametrize("gap_patches", [-1, 1.5, True])
def test_rejects_invalid_gap(gap_patches):
    with pytest.raises(ValueError, match="gap_patches"):
        split_patch_indices(8, gap_patches=gap_patches)
