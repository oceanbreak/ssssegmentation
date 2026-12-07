import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from sonar_segmentation.datasets.busi import (
    CATEGORIES, BUSISegmentationDataset, local_samples, mirror_samples, prepare_pair, read_sample,
)
from sonar_segmentation.datasets.busi_split import RATIOS, SPLITS, split_samples
from sonar_segmentation.models.unet import UNet


ROOT = Path(__file__).resolve().parents[1]
PAPER = "https://doi.org/10.1016/j.dib.2019.104863"


def image_signatures(gray, rgb):
    digest = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode() + rgb.tobytes()).hexdigest()
    tiny = np.asarray(gray.resize((9, 8), Image.Resampling.BILINEAR))
    differences = np.packbits(tiny[:, 1:] > tiny[:, :-1])
    fingerprint = int.from_bytes(differences.tobytes(), "big")
    thumbnail = np.asarray(gray.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.int16)
    return digest, fingerprint, thumbnail


def audit_samples(samples, issues, source):
    valid, entries, signatures = [], {}, {}
    exact = defaultdict(list)
    for sample in samples:
        try:
            gray, mask, metadata, rgb = read_sample(sample)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            # PIL errors may include a local absolute path.
            reason = str(error) if isinstance(error, ValueError) else type(error).__name__
            issues.append({"id": sample.sample_id, "reason": reason})
            continue
        digest, fingerprint, thumbnail = image_signatures(gray, rgb)
        valid.append(sample)
        exact[digest].append(sample.sample_id)
        signatures[sample.sample_id] = (fingerprint, thumbnail)
        entries[sample.sample_id] = {
            "category": sample.category, "size": list(gray.size), "mask_size": list(gray.size), **metadata,
            "mask_count": len(sample.masks), "empty_mask": not bool(mask.any()),
            "image_sha256": digest, "binary_mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
        }

    near = []
    hashes = {sample_id: entry["image_sha256"] for sample_id, entry in entries.items()}
    for left, right in combinations(signatures, 2):
        if hashes[left] == hashes[right]:
            continue
        left_hash, left_thumb = signatures[left]
        right_hash, right_thumb = signatures[right]
        distance = (left_hash ^ right_hash).bit_count()
        if distance <= 4:
            mae = float(np.abs(left_thumb - right_thumb).mean())
            if mae <= 3:
                near.append({"ids": [left, right], "dhash_distance": distance, "thumbnail_mae": mae})
    content = json.dumps(entries, sort_keys=True).encode()
    report = {
        "source": source, "publication": PAPER, "expected_pairs": 780,
        "discovered_pairs": len(samples), "valid_pairs": len(valid),
        "category_counts": dict(Counter(sample.category for sample in valid)),
        "size_counts": dict(Counter(f"{item['size'][0]}x{item['size'][1]}" for item in entries.values())),
        "channel_counts": dict(Counter(str(item["channels"]) for item in entries.values())),
        "mask_values": sorted({value for item in entries.values() for value in item["mask_values"]}),
        "empty_masks": [key for key, item in entries.items() if item["empty_mask"]],
        "multiple_mask_samples": [key for key, item in entries.items() if item["mask_count"] > 1],
        "issues": issues, "samples_with_patient_id": sum(sample.patient_id is not None for sample in valid),
        "exact_duplicates": [ids for ids in exact.values() if len(ids) > 1],
        "near_duplicate_candidates": near, "samples": entries,
        "content_sha256": hashlib.sha256(content).hexdigest(),
    }
    return valid, report


def select_examples(valid, entries):
    chosen = {}
    for category in CATEGORIES:
        for sample in [item for item in valid if item.category == category][:2]:
            chosen[sample.sample_id] = sample
    def aspect_ratio(sample):
        size = entries[sample.sample_id]["size"]
        return max(size) / min(size)

    for sample in sorted(valid, key=aspect_ratio, reverse=True)[:2]:
        chosen[sample.sample_id] = sample
    for sample in [item for item in valid if len(item.masks) > 1][:2]:
        chosen[sample.sample_id] = sample
    return chosen.values()


def save_examples(samples, output):
    samples = list(samples)
    fig, axes = plt.subplots(len(samples), 4, figsize=(13, 2.5 * len(samples)), squeeze=False, layout="constrained")
    try:
        for row, sample in enumerate(samples):
            gray, mask, _, rgb = read_sample(sample)
            image, target, padding = prepare_pair(gray, mask)
            pixels, binary = image[0].numpy(), target.numpy()
            axes[row, 0].imshow(rgb)
            axes[row, 0].set_title(f"{sample.category} · {gray.width}×{gray.height} · {len(sample.masks)} mask(s)")
            axes[row, 1].imshow(pixels, cmap="gray", vmin=0, vmax=1)
            axes[row, 1].set_title(f"256×256 · padding {padding:.1%}")
            axes[row, 2].imshow(binary, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[row, 2].set_title("Lesion mask")
            axes[row, 3].imshow(pixels, cmap="gray", vmin=0, vmax=1)
            axes[row, 3].imshow(np.ma.masked_equal(binary, 0), cmap="autumn", vmin=0, vmax=1, alpha=0.4)
            axes[row, 3].set_title("Overlay")
            for axis in axes[row]:
                axis.set_axis_off()
        fig.savefig(output, dpi=140)
    finally:
        plt.close(fig)


def check_unet(dataset):
    images, targets = next(iter(DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)))
    if images.shape != (2, 1, 256, 256) or targets.shape != (2, 256, 256):
        raise ValueError(f"Unexpected batch shapes: {tuple(images.shape)}, {tuple(targets.shape)}.")
    if images.dtype != torch.float32 or targets.dtype != torch.long:
        raise ValueError("Unexpected BUSI batch dtypes.")
    if not ((images >= 0) & (images <= 1)).all() or not ((targets == 0) | (targets == 1)).all():
        raise ValueError("Prepared BUSI batch has invalid intensity or mask values.")

    model = UNet(in_channels=1, num_classes=2, base_channels=16)
    logits = model(images)
    if logits.shape != (2, 2, 256, 256) or not torch.isfinite(logits).all():
        raise ValueError("U-Net returned unexpected logits shape or non-finite logits.")
    with torch.no_grad():
        single = model(images[:1])
    if single.shape != (1, 2, 256, 256) or not torch.isfinite(single).all():
        raise ValueError("U-Net failed the single-image forward check.")
    loss = torch.nn.CrossEntropyLoss()(logits, targets)
    if not torch.isfinite(loss):
        raise ValueError("U-Net sanity-check loss is non-finite.")
    loss.backward()
    if any(parameter.grad is None or not torch.isfinite(parameter.grad).all() for parameter in model.parameters()):
        raise ValueError("U-Net sanity check encountered a missing or non-finite gradient.")
    return {
        "image_shape": list(images.shape), "mask_shape": list(targets.shape), "logits_shape": list(logits.shape),
        "single_input_shape": list(images[:1].shape), "single_logits_shape": list(single.shape),
        "intensity_range": [images.min().item(), images.max().item()], "loss": loss.item(),
        "backward_finite": True,
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Audit BUSI, save a fixed split, and check U-Net16 without training.")
    source_args = parser.add_mutually_exclusive_group(required=True)
    source_args.add_argument("--local-root", type=Path, help="Extracted original BUSI with class subdirectories.")
    source_args.add_argument("--huggingface", action="store_true", help="Use the MedOtter/BUSI mirror.")
    parser.add_argument("--revision", default="main", help="Hub revision to resolve and record as a commit SHA.")
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache/ssssegmentation/busi")
    parser.add_argument("--image-column")
    parser.add_argument("--mask-column")
    parser.add_argument("--category-column")
    parser.add_argument("--patient-map", type=Path, help="Optional verified JSON object mapping sample IDs to patient IDs.")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/busi")
    args = parser.parse_args()
    try:
        if args.huggingface:
            cache = args.cache_dir.resolve()
            if cache.is_relative_to(ROOT):
                raise ValueError("--cache-dir must be outside this Git checkout.")
            samples, issues, source = mirror_samples(
                args.revision, cache, image_column=args.image_column, mask_column=args.mask_column,
                category_column=args.category_column,
            )
        else:
            samples, issues = local_samples(args.local_root)
            source = {"type": "original_local", "original_mask_multiplicity_available": True, "revision": None}

        if args.patient_map is not None:
            mapping = json.loads(args.patient_map.read_text(encoding="utf-8"))
            if not isinstance(mapping, dict) or any(
                not isinstance(patient, str) or not patient.strip() for patient in mapping.values()
            ) or not mapping.keys() <= {sample.sample_id for sample in samples}:
                raise ValueError("--patient-map must map known sample IDs to non-empty verified patient IDs.")
            samples = [replace(sample, patient_id=mapping.get(sample.sample_id, sample.patient_id)) for sample in samples]

        valid, audit = audit_samples(samples, issues, source)
        args.output.mkdir(parents=True, exist_ok=True)
        audit_file = args.output / "busi_audit.json"
        write_json(audit_file, audit)
        print(f"Discovered {audit['discovered_pairs']} pairs, {audit['valid_pairs']} valid (reference: 780); "
              f"{len(issues)} issues, {len(audit['empty_masks'])} empty masks, "
              f"{len(audit['exact_duplicates'])} exact duplicate groups, "
              f"{len(audit['near_duplicate_candidates'])} near-duplicate candidates.")
        if len(valid) < 2:
            raise ValueError(f"Need at least two valid BUSI pairs for the loader check. See {audit_file}.")
        known = audit["samples_with_patient_id"]
        patient_status = "complete" if known == len(valid) else "partial" if known else "unavailable"
        if known != len(valid):
            print(f"Patient IDs: {patient_status}. Patient independence is not established.")
        else:
            print("Patient IDs available for every valid sample. The split keeps each reported patient together.")

        partitions = split_samples(valid, {key: item["image_sha256"] for key, item in audit["samples"].items()})
        samples_by_id = {sample.sample_id: sample for sample in valid}
        counts = {name: dict(Counter(samples_by_id[key].category for key in ids)) for name, ids in partitions.items()}
        split = {
            "source": source, "content_sha256": audit["content_sha256"], "seed": 42,
            "ratios": dict(zip(SPLITS, RATIOS)), "patient_id_coverage": patient_status,
            "grouping": "exact duplicates and any available verified patient IDs",
            "category_counts": counts, **partitions,
        }
        write_json(args.output / "busi_split.json", split)
        for category in (*CATEGORIES, "unknown"):
            print(f"{category:10} {' '.join(f'{counts[name].get(category, 0):>5}' for name in SPLITS)}"
                  f" | total {audit['category_counts'].get(category, 0)} (train/validation/test)")
        for name, ids in partitions.items():
            print(f"{name}: {len(ids)}")
        save_examples(select_examples(valid, audit["samples"]), args.output / "busi_examples.png")
        train_samples = [samples_by_id[key] for key in partitions["train"]]
        check = check_unet(BUSISegmentationDataset(train_samples))
        audit["unet16_check"] = check
        write_json(audit_file, audit)
        print(f"U-Net16: {check}")
        print(f"Saved BUSI audit, split and examples to {args.output}.")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
