from numbers import Integral
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from sonar_segmentation.datasets.mask_io import load_class_masks, load_png_first_channel
from sonar_segmentation.datasets.masks import merge_class_masks
from sonar_segmentation.datasets.slicing import slice_horizontal
from sonar_segmentation.datasets.split_io import PatchRecord, validate_patch_record


class SonarSegmentationDataset(Dataset):
    """Provide paired full-width sonar patches and multiclass labels."""

    def __init__(
        self,
        image_root: Path,
        mask_root: Path,
        image_names: list[str] | None = None,
        patch_height: int = 512,
        *,
        patch_records: list[PatchRecord] | None = None,
    ) -> None:
        if (image_names is None) == (patch_records is None):
            raise ValueError("Provide either image_names or patch_records.")
        if isinstance(patch_height, bool) or not isinstance(patch_height, Integral) or patch_height <= 0:
            raise ValueError("patch_height must be a positive integer.")
        patch_height = int(patch_height)

        self._patches: list[tuple[np.ndarray, np.ndarray]] = []
        self._records: list[PatchRecord] = []
        if patch_records is not None:
            seen = set()
            for record in patch_records:
                validate_patch_record(record, patch_height)
                key = (record["image_name"], record["patch_index"])
                if key in seen:
                    raise ValueError(f"Duplicate patch record: {key!r}.")
                seen.add(key)
            image_names = [record["image_name"] for record in patch_records]

        patches_by_image = {}
        self._image_labels = {}
        for image_name in dict.fromkeys(image_names):
            patches_by_image[image_name], self._image_labels[image_name] = self._load_patches(
                image_root, mask_root, image_name, patch_height
            )

        if patch_records is None:
            for image_name in image_names:
                for index, pair in enumerate(patches_by_image[image_name]):
                    start = index * patch_height
                    self._records.append(
                        PatchRecord(image_name=image_name, patch_index=index, y_start=start, y_end=start + patch_height)
                    )
                    self._patches.append(pair)
        else:
            for record in patch_records:
                name, index = record["image_name"], record["patch_index"]
                patches = patches_by_image[name]
                if index >= len(patches):
                    raise ValueError(f"Patch {index} is outside image {name!r} ({len(patches)} complete patches).")
                self._records.append(record.copy())
                self._patches.append(patches[index])

    @staticmethod
    def _load_patches(
        image_root: Path, mask_root: Path, image_name: str, patch_height: int
    ) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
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
        patches = [(image_patch, mask_patch) for (_, image_patch), (_, mask_patch) in zip(image_patches, mask_patches)]
        return patches, mask

    def image_labels(self, image_name: str) -> np.ndarray:
        """Return full source labels for geometry across patch boundaries."""
        labels = self._image_labels[image_name].view()
        labels.setflags(write=False)
        return labels

    def patch_labels(self, index: int) -> np.ndarray:
        """Expose original class IDs for geometry without converting the image."""
        labels = self._patches[index][1].view()
        labels.setflags(write=False)
        return labels

    def patch_metadata(self, index: int) -> PatchRecord:
        """Return the source image and row interval for a dataset item."""
        return self._records[index].copy()

    def __len__(self) -> int:
        return len(self._patches)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_patch, mask_patch = self._patches[index]
        image = torch.from_numpy(image_patch).to(torch.float32).div_(255).unsqueeze(0)
        mask = torch.from_numpy(mask_patch).to(torch.int64)
        return image, mask
