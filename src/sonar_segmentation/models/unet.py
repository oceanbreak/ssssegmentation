import torch
from torch import nn
from torch.nn import functional as F


def double_conv(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
    )


def upsample_and_concat(features: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
    upsampled = F.interpolate(
        features, size=skip.shape[-2:], mode="bilinear", align_corners=False
    )
    return torch.cat((upsampled, skip), dim=1)


class UNet(nn.Module):
    """Four-level U-Net that returns one logit per class and pixel."""

    def __init__(
        self, in_channels: int = 1, num_classes: int = 6, base_channels: int = 16
    ) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = [base_channels * 2**level for level in range(5)]
        self.pool = nn.MaxPool2d(2)

        self.encoder1 = double_conv(in_channels, c1)
        self.encoder2 = double_conv(c1, c2)
        self.encoder3 = double_conv(c2, c3)
        self.encoder4 = double_conv(c3, c4)
        self.bottleneck = double_conv(c4, c5)

        self.decoder4 = double_conv(c5 + c4, c4)
        self.decoder3 = double_conv(c4 + c3, c3)
        self.decoder2 = double_conv(c3 + c2, c2)
        self.decoder1 = double_conv(c2 + c1, c1)
        self.classifier = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        skip1 = self.encoder1(image)
        skip2 = self.encoder2(self.pool(skip1))
        skip3 = self.encoder3(self.pool(skip2))
        skip4 = self.encoder4(self.pool(skip3))
        features = self.bottleneck(self.pool(skip4))

        features = self.decoder4(upsample_and_concat(features, skip4))
        features = self.decoder3(upsample_and_concat(features, skip3))
        features = self.decoder2(upsample_and_concat(features, skip2))
        features = self.decoder1(upsample_and_concat(features, skip1))
        return self.classifier(features)
