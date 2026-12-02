from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from sonar_segmentation.datasets.mask_io import load_class_masks, load_png_first_channel
from sonar_segmentation.datasets.masks import merge_class_masks
from sonar_segmentation.datasets.slicing import slice_horizontal


class SonarSegmentationDataset(Dataset):
    """Provide paired full-width sonar patches and multiclass labels."""

    def __init__(
        self,
        image_root: Path,
        mask_root: Path,
        image_names: list[str],
        patch_height: int = 512,
    ) -> None:
        self._patches: list[tuple[np.ndarray, np.ndarray]] = []
        for image_name in image_names:
            image_path = image_root / image_name
            image = load_png_first_channel(image_path)
            if image.dtype != np.uint8:
                raise ValueError(f"Expected a uint8 sonar image, got {image.dtype}: {image_path}")

            mask = merge_class_masks(load_class_masks(mask_root, image_name))
            if image.shape != mask.shape:
                raise ValueError(
                    f"Image shape {image.shape} does not match mask shape {mask.shape}: {image_path}"
                )

            image_patches = slice_horizontal(image, patch_height)
            mask_patches = slice_horizontal(mask, patch_height)
            # Equal input shapes and the same patch height give identical row offsets.
            for (_, image_patch), (_, mask_patch) in zip(image_patches, mask_patches):
                self._patches.append((image_patch, mask_patch))

    def __len__(self) -> int:
        return len(self._patches)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_patch, mask_patch = self._patches[index]
        image = torch.from_numpy(image_patch).to(torch.float32).div_(255).unsqueeze(0)
        mask = torch.from_numpy(mask_patch).to(torch.int64)
        return image, mask
