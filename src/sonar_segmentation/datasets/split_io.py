import json
from pathlib import Path
from typing import TypedDict


class PatchRecord(TypedDict):
    image_name: str
    patch_index: int
    y_start: int
    y_end: int


def validate_patch_record(record: PatchRecord, patch_height: int) -> None:
    if not isinstance(record, dict):
        raise ValueError(f"Expected a patch record object, got {record!r}.")
    name = record.get("image_name")
    if not isinstance(name, str) or not name:
        raise ValueError(f"Invalid image_name in patch record: {record!r}.")
    index, start, end = (record.get(field) for field in ("patch_index", "y_start", "y_end"))
    if any(type(value) is not int or value < 0 for value in (index, start, end)):
        raise ValueError(f"Expected non-negative integer patch coordinates: {record!r}.")
    if start != index * patch_height or end != start + patch_height:
        raise ValueError(f"Inconsistent patch coordinates for patch_height={patch_height}: {record!r}.")


def load_split(path: Path) -> dict:
    """Load a saved split and validate its parameters and patch identities."""
    with path.open(encoding="utf-8") as file:
        split = json.load(file)

    if not isinstance(split, dict):
        raise ValueError("Split JSON must contain an object.")
    height = split.get("patch_height")
    if type(height) is not int or height <= 0:
        raise ValueError("Split patch_height must be a positive integer.")
    ratio = split.get("train_ratio")
    if type(ratio) not in (int, float) or not 0 < ratio < 1:
        raise ValueError("Split train_ratio must be strictly between 0 and 1.")
    gap = split.get("gap_patches")
    if type(gap) is not int or gap < 0:
        raise ValueError("Split gap_patches must be a non-negative integer.")
    names = split.get("image_names")
    if not isinstance(names, list) or not names or any(
        not isinstance(name, str) or not name for name in names
    ):
        raise ValueError("Split image_names must be a non-empty list of names.")
    if len(set(names)) != len(names):
        raise ValueError("Split image_names contains duplicates.")

    seen = {}
    for section in ("train", "gap", "validation"):
        records = split.get(section)
        if not isinstance(records, list) or (section != "gap" and not records):
            raise ValueError(f"Split section {section!r} must be a list and train/validation must be non-empty.")
        for record in records:
            validate_patch_record(record, height)
            name, index = record["image_name"], record["patch_index"]
            if name not in names:
                raise ValueError(f"Unknown image {name!r} in split section {section!r}.")
            key = (name, index)
            if key in seen:
                raise ValueError(f"Duplicate patch {key!r} in split sections {seen[key]!r} and {section!r}.")
            seen[key] = section

    return split
