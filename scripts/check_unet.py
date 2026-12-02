import argparse
from pathlib import Path

import torch
from torch import nn

from sonar_segmentation.datasets.sonar_dataset import SonarSegmentationDataset
from sonar_segmentation.evaluation.metrics import IGNORE_INDEX, NUM_CLASSES
from sonar_segmentation.models.unet import UNet

if __package__:
    from .inspect_annotations import load_paths
else:
    from inspect_annotations import load_paths


def print_cuda_memory(
    device: torch.device, baseline_allocated: int, baseline_reserved: int
) -> None:
    mib = 1024**2
    properties = torch.cuda.get_device_properties(device)
    print(f"GPU: {properties.name}")
    print(f"Total VRAM: {properties.total_memory / mib:.1f} MiB")
    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    print(f"Before step allocated: {baseline_allocated / mib:.1f} MiB")
    print(f"Before step reserved: {baseline_reserved / mib:.1f} MiB")
    print(f"Peak memory allocated: {peak_allocated / mib:.1f} MiB")
    print(f"Peak memory reserved: {peak_reserved / mib:.1f} MiB")
    print(f"Peak allocated above baseline: {(peak_allocated - baseline_allocated) / mib:.1f} MiB")
    print(f"Peak reserved above baseline: {(peak_reserved - baseline_reserved) / mib:.1f} MiB")
    print(f"Current memory allocated: {torch.cuda.memory_allocated(device) / mib:.1f} MiB")
    print("PyTorch memory counters exclude CUDA context overhead and other processes.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one U-Net training step on a real sonar patch.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--image-name", required=True)
    parser.add_argument("--patch-index", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--base-channels", type=int, default=16)
    args = parser.parse_args()

    try:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError(f"CUDA is unavailable in this PyTorch environment (requested {device}).")
        if args.base_channels <= 0:
            raise ValueError("--base-channels must be a positive integer.")

        image_root, mask_root, _ = load_paths(args.config)
        dataset = SonarSegmentationDataset(image_root, mask_root, [args.image_name])
        if not 0 <= args.patch_index < len(dataset):
            raise ValueError(f"Patch index {args.patch_index} is out of range. Available patches: {len(dataset)}.")
        image, mask = dataset[args.patch_index]
        if not (mask != IGNORE_INDEX).any():
            parser.exit(1, f"Selected patch has no trainable pixels (ignore_index={IGNORE_INDEX}).\n")

        images = image.unsqueeze(0).to(device)
        masks = mask.unsqueeze(0).to(device)
        model = UNet(num_classes=NUM_CLASSES, base_channels=args.base_channels).to(device)
        optimizer = torch.optim.Adam(model.parameters())

        if device.type == "cuda":
            # The transfers above initialize CUDA on the device used by this step.
            device = images.device
            baseline_allocated = torch.cuda.memory_allocated(device)
            baseline_reserved = torch.cuda.memory_reserved(device)
            torch.cuda.reset_peak_memory_stats(device)

        logits = model(images)
        expected_shape = (1, NUM_CLASSES, 512, 2400)
        if logits.shape != expected_shape:
            raise ValueError(f"Expected logits shape {expected_shape}, got {tuple(logits.shape)}.")
        loss = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)(logits, masks)
        loss.backward()
        optimizer.step()

        print(f"Device: {device}")
        print(f"Input shape: {tuple(images.shape)}")
        print(f"Mask shape: {tuple(masks.shape)}")
        print(f"Logits shape: {tuple(logits.shape)}")
        print(f"Loss: {loss.item():.6f}")
        print(f"Model parameters: {sum(parameter.numel() for parameter in model.parameters()):,}")
        if device.type == "cuda":
            print_cuda_memory(device, baseline_allocated, baseline_reserved)
    except torch.cuda.OutOfMemoryError as error:
        parser.exit(
            1,
            f"CUDA out of memory on {args.device} (batch size 1, patch 512×2400, "
            f"base channels {args.base_channels}): {error}\n",
        )


if __name__ == "__main__":
    main()
