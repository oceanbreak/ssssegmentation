import torch
from torch import nn

from sonar_segmentation.models.unet import UNet


def test_default_unet_preserves_input_resolution():
    model = UNet()

    with torch.no_grad():
        logits = model(torch.rand(1, 1, 64, 64))

    assert logits.shape == (1, 5, 64, 64)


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
    masks = torch.randint(0, 5, (1, 32, 32))
    masks[0, 0, 0] = 5

    loss = nn.CrossEntropyLoss(ignore_index=5)(model(images), masks)
    loss.backward()

    assert torch.isfinite(loss)
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_unet_supports_explicit_six_class_model():
    model = UNet(num_classes=6, base_channels=4)

    with torch.inference_mode():
        logits = model(torch.zeros(1, 1, 32, 32))

    assert logits.shape == (1, 6, 32, 32)
