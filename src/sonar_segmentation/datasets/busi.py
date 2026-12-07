import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


CATEGORIES = ("benign", "malignant", "normal")
MIRROR = "MedOtter/BUSI"
FILE_NAME = re.compile(r"(benign|malignant|normal)\s*\((\d+)\)(?:_mask(?:_(\d+))?)?", re.I)


@dataclass(frozen=True)
class BUSISample:
    sample_id: str
    category: str
    image: Path | bytes
    masks: tuple[Path | bytes, ...]
    patient_id: str | None = None


def local_samples(root: Path):
    """Match original filenames to masks, retaining all original masks per image."""
    original = root / "Dataset_BUSI_with_GT"
    if original.is_dir():
        root = original
    samples, issues = [], []
    found = False
    for category in CATEGORIES:
        folder = root / category
        if not folder.is_dir():
            issues.append({"file": category, "reason": "missing category directory"})
            continue
        found = True
        images, masks = {}, {}
        ambiguous = set()
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() != ".png" or not path.is_file():
                continue
            match = FILE_NAME.fullmatch(path.stem)
            if not match or match[1].lower() != category:
                issues.append({"file": f"{category}/{path.name}", "reason": "unrecognized BUSI filename"})
                continue
            key = f"{category}/{int(match[2])}"
            if "_mask" in path.stem.lower():
                masks.setdefault(key, []).append(path)
            elif key in images:
                ambiguous.add(key)
            else:
                images[key] = path

        for key in sorted(ambiguous):
            issues.append({"id": key, "reason": "multiple source image files for one ID"})
        for key in sorted(images.keys() - ambiguous):
            if key not in masks:
                issues.append({"id": key, "reason": "missing mask"})
                continue
            samples.append(BUSISample(key, category, images[key], tuple(masks[key])))
        for key in sorted(masks.keys() - images.keys()):
            issues.append({"id": key, "reason": "mask has no matching image", "mask_count": len(masks[key])})
    if not found:
        raise ValueError(f"No original BUSI category folders found under {root}.")
    return samples, issues


def mirror_samples(revision, cache_dir, *, image_column=None, mask_column=None, category_column=None):
    """Resolve the Hub revision to a commit and read its paired image columns."""
    try:
        from datasets import ClassLabel, Image as HubImage, load_dataset
        from huggingface_hub import HfApi
    except ImportError as error:
        raise ValueError("Install the optional BUSI tools with: python -m pip install -e '.[busi]'") from error

    info = HfApi().dataset_info(MIRROR, revision=revision)
    if not info.sha:
        raise ValueError(f"Could not resolve a commit for {MIRROR} revision {revision!r}.")
    data = load_dataset(MIRROR, revision=info.sha, cache_dir=str(cache_dir))
    samples, issues = [], []

    def pick(columns, explicit, aliases, required=True):
        if explicit is not None:
            if explicit not in columns:
                raise ValueError(f"Column {explicit!r} is absent. Available columns: {columns}.")
            return explicit
        chosen = next((name for name in aliases if name in columns), None)
        if required and chosen is None:
            raise ValueError(f"Could not find any of {aliases} in mirror columns {columns}.")
        return chosen

    def read_image_reference(item):
        if item is None:
            raise ValueError("missing image or mask")
        if item["bytes"] is not None:
            return item["bytes"]
        path = item.get("path")
        if path and Path(path).is_file():
            return Path(path)
        raise ValueError("image or mask has neither embedded bytes nor a readable local file")

    for partition, table in sorted(data.items()):
        image_key = pick(table.column_names, image_column, ("image", "img", "ultrasound"))
        mask_key = pick(table.column_names, mask_column, ("mask", "label_image", "segmentation", "segmentation_mask"))
        category_key = pick(table.column_names, category_column, ("category", "label", "class", "diagnosis"), False)
        category_feature = table.features.get(category_key)
        table = table.cast_column(image_key, HubImage(decode=False)).cast_column(mask_key, HubImage(decode=False))
        for index, row in enumerate(table):
            sample_id = f"{partition}/{index}"
            try:
                image_ref, mask_ref = read_image_reference(row[image_key]), read_image_reference(row[mask_key])
            except ValueError as error:
                issues.append({"id": sample_id, "reason": str(error)})
                continue
            category = row.get(category_key)
            if isinstance(category_feature, ClassLabel) and isinstance(category, int) and category >= 0:
                category = category_feature.int2str(category)
            category = str(category).strip().lower()
            if category not in CATEGORIES:
                filename = Path(row[image_key].get("path") or "").stem
                category = next((name for name in CATEGORIES if re.match(rf"{name}\b", filename, re.I)), "unknown")
            patient = row.get("patient_id")
            patient_id = str(patient).strip() if isinstance(patient, (str, int)) and not isinstance(patient, bool) else ""
            samples.append(BUSISample(sample_id, category, image_ref, (mask_ref,), patient_id or None))

    card = info.card_data.to_dict() if info.card_data is not None else {}
    source = {
        "type": "huggingface", "dataset": MIRROR, "requested_revision": revision,
        "revision": info.sha, "mirror_license": card.get("license"),
        "original_mask_multiplicity_available": False,
    }
    return samples, issues, source


def open_image(source):
    return Image.open(BytesIO(source) if isinstance(source, bytes) else source)


def read_sample(sample: BUSISample):
    """Decode a BUSI pair and OR its masks without touching the source files."""
    with open_image(sample.image) as original:
        original.load()
        channels = len(original.getbands())
        mode = original.mode
        gray = original.convert("L")
        rgb = original.convert("RGB")
    if not sample.masks:
        raise ValueError("missing mask")
    combined = np.zeros((gray.height, gray.width), dtype=bool)
    values = set()
    for source in sample.masks:
        with open_image(source) as mask:
            if mask.size != gray.size:
                raise ValueError(f"mask size {mask.size} differs from image size {gray.size}")
            if mask.mode in ("P", "RGB", "RGBA"):
                pixels = np.asarray(mask.convert("RGB"))
                if not ((pixels[..., 0] == pixels[..., 1]) & (pixels[..., 0] == pixels[..., 2])).all():
                    raise ValueError("mask color channels differ")
                pixels = pixels[..., 0]
            else:
                pixels = np.asarray(mask)
            if pixels.ndim != 2:
                raise ValueError(f"unsupported mask shape: {pixels.shape}")
            mask_values = set(np.unique(pixels).tolist())
            if not mask_values <= {0, 1, 255}:
                raise ValueError(f"non-binary mask values: {sorted(mask_values)[:12]}")
            values.update(mask_values)
            combined |= pixels != 0
    return gray, combined.astype(np.uint8), {"channels": channels, "mode": mode, "mask_values": sorted(map(int, values))}, rgb


def prepare_pair(image: Image.Image, mask: np.ndarray, target_size=256):
    """Fit image and mask to a centered square with the same scale and offsets."""
    if type(target_size) is not int or target_size < 1:
        raise ValueError("target_size must be a positive integer.")
    width, height = image.size
    if mask.shape != (height, width):
        raise ValueError("image and mask dimensions must match.")
    scale = target_size / max(width, height)
    new_width, new_height = (max(1, round(length * scale)) for length in (width, height))
    left, top = (target_size - new_width) // 2, (target_size - new_height) // 2
    region = np.s_[top:top + new_height, left:left + new_width]

    image_canvas = np.zeros((target_size, target_size), dtype=np.float32)
    image_canvas[region] = np.asarray(image.convert("L").resize((new_width, new_height), Image.Resampling.BILINEAR)) / 255
    target = np.zeros((target_size, target_size), dtype=np.int64)
    resized_mask = Image.fromarray(np.uint8(mask != 0)).resize((new_width, new_height), Image.Resampling.NEAREST)
    target[region] = np.asarray(resized_mask)
    padding = 1 - new_width * new_height / target_size**2
    return torch.from_numpy(image_canvas[None]), torch.from_numpy(target), padding


class BUSISegmentationDataset(Dataset):
    """Binary lesion/background pairs from a fixed, audited list of samples."""

    def __init__(self, samples, target_size=256):
        if type(target_size) is not int or target_size < 1:
            raise ValueError("target_size must be a positive integer.")
        self.samples = tuple(samples)
        self.target_size = target_size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image, mask, _, _ = read_sample(self.samples[index])
        image_tensor, target, _ = prepare_pair(image, mask, self.target_size)
        return image_tensor, target
