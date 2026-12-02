import torch
from torch import nn

from sonar_segmentation.models.unet import UNet


def test_default_unet_preserves_input_resolution():
    model = UNet()

    with torch.no_grad():
        logits = model(torch.rand(1, 1, 64, 64))

    assert logits.shape == (1, 6, 64, 64)


def test_unet_returns_raw_logits_with_configurable_channels():
    model = UNet(in_channels=3, num_classes=4, base_channels=4)
    bias = torch.tensor([-2.0, 0.0, 1.0, 3.0])

    with torch.no_grad():
        model.classifier.weight.zero_()
        model.classifier.bias.copy_(bias)
        logits = model(torch.rand(2, 3, 32, 48))

    assert logits.shape == (2, 4, 32, 48)
    torch.testing.assert_close(logits, bias.reshape(1, 4, 1, 1).expand_as(logits))


def test_unet_backward_produces_finite_gradients():
    model = UNet(base_channels=4)
    images = torch.rand(1, 1, 32, 32)
    masks = torch.randint(0, 6, (1, 32, 32))

    loss = nn.CrossEntropyLoss()(model(images), masks)
    loss.backward()

    assert torch.isfinite(loss)
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
