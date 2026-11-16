"""Tests for the image-adaptive module used by IA-YOLO (no pretrained weights needed)."""

import pytest

torch = pytest.importorskip("torch")

from src.models.image_adaptive import ImageAdaptiveCNN  # noqa: E402


@pytest.fixture
def images():
    generator = torch.Generator().manual_seed(0)
    return torch.rand(2, 3, 64, 96, generator=generator)


def test_frontend_preserves_shape_and_range(images):
    frontend = ImageAdaptiveCNN()
    output = frontend(images)
    assert output.shape == images.shape
    assert output.min() >= 0 and output.max() <= 1


def test_frontend_starts_close_to_identity(images):
    frontend = ImageAdaptiveCNN()
    assert (frontend(images) - images).abs().mean() < 0.05


def test_settings_have_expected_shapes_and_ranges(images):
    frontend = ImageAdaptiveCNN()
    contrast, gamma, gains, tone, sharpness, defog = frontend.settings(images)
    batch = images.shape[0]
    assert contrast.shape == gamma.shape == sharpness.shape == defog.shape == (batch, 1, 1, 1)
    assert gains.shape == (batch, 3, 1, 1)
    assert tone.shape == (batch, 8, 1, 1)
    assert (defog <= 0.95).all() and (defog >= 0).all()
    luminance = (gains * torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(dim=1)
    assert torch.allclose(luminance, torch.ones_like(luminance), atol=1e-5)


def test_defog_only_changes_images_marked_as_fog(images):
    frontend = ImageAdaptiveCNN().eval()
    with torch.no_grad():
        plain = frontend(images)
        masked = frontend(images, fog_mask=torch.tensor([True, False]))
    assert not torch.allclose(plain[0], masked[0])
    assert torch.allclose(plain[1], masked[1])


def test_legacy_two_setting_frontend(images):
    frontend = ImageAdaptiveCNN()
    frontend.cnn[-1] = torch.nn.Linear(8, 2)
    assert not frontend.has_defog
    output = frontend(images)
    assert output.shape == images.shape


def test_frontend_is_trainable(images):
    frontend = ImageAdaptiveCNN()
    frontend(images).mean().backward()
    assert all(parameter.grad is not None for parameter in frontend.parameters())


def test_fog_mask_is_read_from_exported_filenames():
    pytest.importorskip("ultralytics")
    from src.models.ia_yolo import fog_mask_from_paths

    mask = fog_mask_from_paths(["x/fog_train_1.png", "x/night_train_2.png"], "cpu")
    assert mask.tolist() == [True, False]
