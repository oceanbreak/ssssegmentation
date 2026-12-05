import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

from sonar_segmentation.datasets.geometry import (
    MODES, RANGE_M, GeometryDataset, first_return_columns, ground_range,
    interpolate_boundaries, row_groups, slant_profile,
)
from sonar_segmentation.datasets.mask_io import load_class_masks, load_png_first_channel
from sonar_segmentation.datasets.sonar_dataset import SonarSegmentationDataset
from sonar_segmentation.datasets.split_io import load_split

if __package__:
    from .inspect_annotations import CLASS_COLORS, load_paths
else:
    from inspect_annotations import CLASS_COLORS, load_paths


def suspected_reason(side):
    """Explain a rejected side, ordered from the center toward the outer edge."""
    if not side[0]:
        return "missing_center_pixel"
    nonblind = np.flatnonzero(~side)
    if not nonblind.size:
        return "no_bottom_return"
    first = nonblind[0]
    detached = np.flatnonzero(side[first + 1:-1] & side[first + 2:])
    if detached.size:
        return "possible_central_gap" if detached[0] == 0 else "possible_extra_blind_island"
    return "other"


def save_diagnostic(output, name, image, blind, detected, restored, start, end, invalid):
    width = image.shape[1]
    half = width // 2
    extent = (-0.5, width - 0.5, end - 0.5, start - 0.5)
    fig, axes = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(15, 7), layout="constrained")
    try:
        axes[0].imshow(image[start:end], cmap="gray", extent=extent, aspect="auto", interpolation="nearest")
        axes[1].imshow(blind[start:end], cmap="gray", vmin=0, vmax=1,
                       extent=extent, aspect="auto", interpolation="nearest")
        axes[0].set_title("Sonar intensity")
        axes[1].set_title("Binary class 0 mask")
        axes[1].set_xlabel("Source column (zero-based)")
        rows = np.arange(start, end)
        visible_invalid = invalid[(invalid >= start) & (invalid < end)]
        for axis in axes:
            for top, bottom in row_groups(visible_invalid):
                axis.axhspan(top - 0.5, bottom - 0.5, color="tomato", alpha=0.25)
            axis.axvline(half - 0.5, color="white", linestyle=":", linewidth=1, label="Center")
            for side, color, side_name in ((0, "cyan", "PORT"), (1, "lime", "STBD")):
                values = detected[start:end, side]
                valid = np.isfinite(values)
                axis.scatter(values[valid], rows[valid], color=color, s=9, label=f"{side_name} detected")
                interpolated = restored[start:end, side]
                repaired = ~valid & np.isfinite(interpolated)
                axis.scatter(interpolated[repaired], rows[repaired], color=color, marker="x", s=30,
                             label=f"{side_name} interpolated")
            axis.set_ylabel("Source row (zero-based)")
        axes[0].set_ylim(end - 0.5, start - 0.5)
        handles, _ = axes[0].get_legend_handles_labels()
        handles.append(Patch(color="tomato", alpha=0.25, label="Ambiguous row"))
        axes[0].legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.25), ncol=3)
        fig.suptitle(name)
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def audit_rows(image_root, mask_root, image_names, patch_height, output):
    summary = {"ambiguous_rows": 0, "restored_rows": 0, "remaining_errors": 0, "max_interpolated_gap": 0, "images": {}}
    output.mkdir(parents=True, exist_ok=True)
    for number, name in enumerate(image_names, start=1):
        image = load_png_first_channel(image_root / name)
        masks = load_class_masks(mask_root, name)
        if any(mask.shape != image.shape for mask in masks.values()):
            raise ValueError(f"{name}: image shape {image.shape} differs from one or more masks.")
        blind = masks[0] > 0
        del masks
        height, width = image.shape
        half = width // 2
        detected = np.empty((height, 2), dtype=np.float32)
        for start in range(0, height, patch_height):
            section = slice(start, start + patch_height)
            detected[section] = first_return_columns(blind[section])
        restored = interpolate_boundaries(detected, name, strict=False)
        invalid_rows = np.flatnonzero(~np.isfinite(detected).all(axis=1))
        valid_rows = np.flatnonzero(np.isfinite(detected).all(axis=1))
        remaining = int(np.count_nonzero(~np.isfinite(restored).all(axis=1)))
        repaired = ~np.isfinite(detected) & np.isfinite(restored)
        max_gap = max((end - start for side in repaired.T
                       for start, end in row_groups(np.flatnonzero(side))), default=0)
        restored_rows = len(invalid_rows) - remaining
        causes = Counter()
        groups = []
        summary["ambiguous_rows"] += len(invalid_rows)
        summary["restored_rows"] += restored_rows
        summary["remaining_errors"] += remaining
        summary["max_interpolated_gap"] = max(summary["max_interpolated_gap"], max_gap)
        print(f"{name}: {height} checked, {len(invalid_rows)} ambiguous, {restored_rows} restored, "
              f"max interpolated gap {max_gap}, {remaining} remaining.")
        for top, bottom in row_groups(invalid_rows):
            before = np.searchsorted(valid_rows, top)
            after = np.searchsorted(valid_rows, bottom)
            start = int(valid_rows[max(0, before - 10)]) if before else 0
            end = int(valid_rows[min(len(valid_rows) - 1, after + 9)]) + 1 if after < len(valid_rows) else height
            details = []
            for row in range(top, bottom):
                sides = {}
                for side, pixels in enumerate((blind[row, :half][::-1], blind[row, half:])):
                    if not np.isfinite(detected[row, side]):
                        cause = suspected_reason(pixels)
                        side_name = ("PORT", "STBD")[side]
                        sides[side_name] = cause
                        causes[cause] += 1
                repairs = {
                    side: float(restored[row, column])
                    for column, side in enumerate(("PORT", "STBD")) if repaired[row, column]
                }
                details.append({"row": row, "suspected_reasons": sides, "interpolated_columns": repairs})

            filename = f"{number:02d}_{Path(name).stem}_rows_{top:06d}-{bottom - 1:06d}.png"
            save_diagnostic(output / filename, f"{name} | ambiguous rows {top}–{bottom - 1}",
                            image, blind, detected, restored, start, end, invalid_rows)
            groups.append({"row_start": top, "row_end_exclusive": bottom, "context_start": start,
                           "context_end_exclusive": end, "image": filename, "rows": details})
            print(f"  {output / filename}")
        unresolved_groups = []
        for side, side_name in enumerate(("PORT", "STBD")):
            for start, end in row_groups(np.flatnonzero(~np.isfinite(restored[:, side]))):
                unresolved_groups.append({"side": side_name, "row_start": start, "row_end_exclusive": end})
                print(f"  {name}: unresolved {side_name} rows {start}–{end - 1} (zero-based).")
        summary["images"][name] = {
            "rows_checked": height, "ambiguous_rows": len(invalid_rows),
            "restored_rows": restored_rows, "remaining_errors": remaining, "max_interpolated_gap": max_gap,
            "suspected_reasons_by_side": dict(causes), "groups": groups, "unresolved_groups": unresolved_groups,
        }
        if causes:
            print(f"  Suspected causes (row-side counts): {dict(causes)}")
    path = output / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved audit summary: {path}")
    return summary["remaining_errors"]


def check_datasets(image_root, mask_root, split):
    for section in ("train", "validation"):
        base = SonarSegmentationDataset(
            image_root, mask_root, patch_height=split["patch_height"], patch_records=split[section]
        )
        datasets = {mode: GeometryDataset(base, mode) for mode in MODES}
        for index in dict.fromkeys((0, len(base) - 1)):
            reference, target = datasets["intensity"][index]
            for mode, dataset in datasets.items():
                image, labels = dataset[index]
                if (
                    image.dtype != torch.float32 or labels.dtype != torch.int64
                    or labels.shape != (split["patch_height"], 2400)
                    or image.shape != (1 + len(MODES[mode]), *target.shape)
                    or not ((image >= 0) & (image <= 1)).all()
                    or not torch.equal(reference[0], image[0]) or not torch.equal(target, labels)
                ):
                    raise ValueError(f"{section} {mode} patch {index}: inconsistent shape or values.")
                print(f"{section} {mode} patch {index}: image {tuple(image.shape)}, target {tuple(labels.shape)}")
        print(f"{section}: {len(base)} patches")
    print(f"Validated disjoint split sections, including {len(split['gap'])} excluded gap patches.")


def save_geometry(output, intensity, labels, profile, ground, heights, start):
    palette = ListedColormap(CLASS_COLORS)
    norm = BoundaryNorm(np.arange(len(CLASS_COLORS) + 1) - 0.5, palette.N)
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), layout="constrained")
    try:
        slant = np.broadcast_to(profile, labels.shape)
        axes[0, 0].imshow(intensity, cmap="gray")
        axes[0, 0].set_title("Intensity")
        axes[0, 1].imshow(labels, cmap=palette, norm=norm, interpolation="nearest")
        axes[0, 1].set_title("Ground truth")
        for axis, values, title in zip(axes[1], (slant, ground), ("Slant range (m)", "Ground range (m)")):
            rendered = axis.imshow(values, vmin=0, vmax=RANGE_M)
            axis.set_title(title)
            fig.colorbar(rendered, ax=axis)
        rows = np.arange(start, start + len(heights))
        for axis, values, side in zip(axes[2], heights.T, ("PORT", "STBD")):
            axis.plot(values, rows)
            axis.invert_yaxis()
            axis.set(title=f"{side} first return", xlabel="H (m)", ylabel="Original row")
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=140)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Inspect range channels on a selected validation patch.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=Path("configs/split_v1.json"))
    parser.add_argument("--patch-index", type=int, default=0, help="Index in the validation Dataset.")
    parser.add_argument("--output", type=Path, default=Path("outputs/geometry_inspection.png"))
    parser.add_argument("--check-all", action="store_true", help="Audit every original row and check all four Dataset modes.")
    parser.add_argument("--diagnostics-output", type=Path, default=Path("outputs/geometry_diagnostics"))
    args = parser.parse_args()
    try:
        split = load_split(args.split)
        image_root, mask_root, _ = load_paths(args.config)
        height = split["patch_height"]
        if args.check_all and audit_rows(
            image_root, mask_root, split["image_names"], height, args.diagnostics_output
        ):
            raise ValueError("Unresolved rows remain. Review the saved diagnostics before using ground range.")
        if args.check_all:
            check_datasets(image_root, mask_root, split)
        if not 0 <= args.patch_index < len(split["validation"]):
            raise ValueError("Validation Dataset patch index is out of range.")
        record = split["validation"][args.patch_index]
        base = SonarSegmentationDataset(image_root, mask_root, patch_height=height, patch_records=[record])
        dataset = GeometryDataset(base, "both")
        channels, target = dataset[0]
        labels = base.patch_labels(0)
        profile = slant_profile(labels.shape[1])
        heights = dataset.heights[0]
        ground = ground_range(labels == 0, profile, heights)
        print(f"Patch: {record}; image {tuple(channels.shape)}, target {tuple(target.shape)}")
        for name, channel in zip(("intensity", "slant normalized", "ground normalized"), channels):
            print(f"{name}: min={channel.min().item():.6f}, max={channel.max().item():.6f}")
        print(f"Slant range (m): min={profile.min():.6f}, max={profile.max():.6f}")
        print(f"Ground range (m): min={ground.min():.6f}, max={ground.max():.6f}")
        print(f"Slant edges (m): {profile[0]:.6f}, {profile[-1]:.6f}")
        mid = len(profile) // 2
        print(f"Slant center samples (m): {profile[mid - 1]:.6f}, {profile[mid]:.6f}")
        for row in dict.fromkeys((0, height // 2, height - 1)):
            print(f"Row {record['y_start'] + row}: PORT H={heights[row, 0]:.6f} m, STBD H={heights[row, 1]:.6f} m")
        zero_inside = bool(np.all(ground[labels == 0] == 0))
        within_slant = bool(np.all(ground <= profile[None, :]))
        print(f"D=0 in blind zone: {zero_inside}; D<=L everywhere: {within_slant}")
        if not (zero_inside and within_slant):
            raise ValueError("Ground range failed physical bounds checks.")
        save_geometry(args.output, channels[0].numpy(), labels, profile, ground, heights, record["y_start"])
        print(f"Saved: {args.output}")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
