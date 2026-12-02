from unittest.mock import MagicMock

import pytest
import torch

from scripts.inspect_datasets import inspect_dataset


def test_inspect_dataset_compares_patch_metadata_with_split():
    record = {"image_name": "01.png", "patch_index": 1, "y_start": 2, "y_end": 4}
    dataset = MagicMock()
    dataset.__len__.return_value = 1
    dataset.patch_metadata.return_value = record
    dataset.__getitem__.return_value = (
        torch.zeros((1, 2, 2400), dtype=torch.float32),
        torch.zeros((2, 2400), dtype=torch.int64),
    )

    assert inspect_dataset("Train", dataset, [record | {"note": "extra field"}], 2) == {("01.png", 1)}

    with pytest.raises(ValueError, match="metadata or counts do not match"):
        inspect_dataset("Train", dataset, [record | {"y_end": 6}], 2)
