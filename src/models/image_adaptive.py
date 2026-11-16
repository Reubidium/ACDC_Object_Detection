"""Image-adaptive front end: predicts filter settings from a 64×64 preview and applies them at full size."""

import torch
from torch import nn
import torch.nn.functional as F


class ImageAdaptiveCNN(nn.Module):
    """Predicts settings for six image filters."""

    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(8, 15),
        )
        # Start close to leaving the pretrained detector's input unchanged.
        nn.init.normal_(self.cnn[-1].weight, std=0.001)
        nn.init.zeros_(self.cnn[-1].bias)

    @property
    def has_defog(self):
        return self.cnn[-1].out_features == 15

    def settings(self, images):
        preview = F.interpolate(images, (64, 64), mode="bilinear", align_corners=False)
        raw = torch.tanh(self.cnn(preview))[:, :, None, None]

        # Older checkpoints store just contrast and brightness.
        if raw.shape[1] == 2:
            return 1 + 0.5 * raw[:, 0:1], 0.2 * raw[:, 1:2]
        if raw.shape[1] != 15:
            raise ValueError(f"Expected 2 or 15 filter settings, got {raw.shape[1]}.")

        # Map the bounded CNN outputs to each filter's parameter range.
        contrast = raw[:, 0:1]
        gamma = 3.0 ** raw[:, 1:2]
        luminance_weights = raw.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        gains = raw[:, 2:5].exp()
        # Keep a neutral gray at the same luminance before clipping.
        gains = gains / (gains * luminance_weights).sum(dim=1, keepdim=True)
        tone_weights = raw[:, 5:13].exp()
        sharpness = torch.sigmoid(4.0 * raw[:, 13:14] - 4.0)
        defog_strength = 0.95 * torch.sigmoid(4.0 * raw[:, 14:15] - 4.0)
        return contrast, gamma, gains, tone_weights, sharpness, defog_strength

    def forward(self, images, fog_mask=None):
        settings = self.settings(images)
        if not self.has_defog:
            contrast, brightness = settings
            return (contrast * (images - 0.5) + 0.5 + brightness).clamp(0, 1)

        contrast, gamma, gains, tone_weights, sharpness, defog_strength = settings

        # Run the expensive haze estimate only on the fog images in this batch.
        if fog_mask is not None:
            fog_indices = fog_mask.nonzero(as_tuple=True)[0]
            if fog_indices.numel():
                defogged = self._apply_defog(
                    images.index_select(0, fog_indices),
                    defog_strength.index_select(0, fog_indices),
                )
                images = images.index_copy(0, fog_indices, defogged.to(images.dtype))

        balanced = (images * gains).clamp(0, 1)
        corrected = balanced.clamp_min(1e-6).pow(gamma)
        corrected = torch.where(balanced > 0, corrected, 0.0)
        corrected = self._apply_tone(corrected, tone_weights)

        luminance_weights = corrected.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        luminance = (corrected * luminance_weights).sum(dim=1, keepdim=True)
        enhanced = 0.5 * (1.0 - torch.cos(torch.pi * luminance))
        enhanced_rgb = corrected * (enhanced / luminance.clamp_min(1e-6))
        adjusted = corrected + contrast * (enhanced_rgb - corrected)
        return self._apply_sharpen(adjusted, sharpness).clamp(0, 1)

    @staticmethod
    def _apply_tone(images, tone_weights):
        """Map intensities through a monotonic, piecewise linear curve."""
        num_segments = tone_weights.shape[1]
        scaled = images * num_segments
        mapped = torch.zeros_like(images)
        for segment in range(num_segments):
            contribution = (scaled - segment).clamp(0, 1)
            mapped = mapped + tone_weights[:, segment:segment + 1] * contribution
        return mapped / tone_weights.sum(dim=1, keepdim=True)

    @staticmethod
    def _apply_sharpen(images, sharpness):
        kernel = images.new_tensor([
            [1.0, 2.0, 1.0],
            [2.0, 4.0, 2.0],
            [1.0, 2.0, 1.0],
        ]) / 16.0
        kernel = kernel.view(1, 1, 3, 3).repeat(3, 1, 1, 1)
        padded = F.pad(images, (1, 1, 1, 1), mode="replicate")
        blurred = F.conv2d(padded, kernel, groups=3)
        return images + sharpness * (images - blurred)

    @staticmethod
    def _dark_channel(images):
        channel_min = images.amin(dim=1, keepdim=True)
        return -F.max_pool2d(-channel_min, kernel_size=15, stride=1, padding=7)

    def _apply_defog(self, images, strength):
        """Estimate atmospheric light from pixels with the highest dark-channel values."""
        dark = self._dark_channel(images).flatten(1)
        count = max(1, dark.shape[1] // 1000)
        indices = dark.topk(count, dim=1).indices
        candidates = images.flatten(2).gather(2, indices[:, None, :].expand(-1, 3, -1))
        airlight = candidates.mean(dim=2).reshape(-1, 3, 1, 1).clamp_min(1e-3)
        normalized_dark = self._dark_channel(images / airlight)
        transmission = (1.0 - strength * normalized_dark).clamp_min(0.1)
        return ((images - airlight) / transmission + airlight).clamp(0, 1)
