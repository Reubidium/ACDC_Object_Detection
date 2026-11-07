"""
Learns brightness and contrast adjustments for each image through a
small CNN to predict settings from a 64x64 preview. Applies settings
to the full input image.
"""

import torch
from torch import nn
import torch.nn.functional as F


class ImageAdaptiveCNN(nn.Module):
    # Predict image-specific contrast and brightness adjustments from a preview.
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

    def settings(self, images):
        # Use a small preview to predict bounded contrast and brightness values.
        preview = F.interpolate(images, (64, 64), mode="bilinear", align_corners=False)
        raw = torch.tanh(self.cnn(preview))[:, :, None, None]
        contrast = raw[:, 0:1]
        gamma = torch.exp(torch.log(raw.new_tensor(3.0)) * raw[:, 1:2])
        rgb_weights = raw.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        gains = raw[:, 2:5].exp()
        gains = gains / (gains * rgb_weights).sum(dim=1, keepdim=True)
        tone_weights = raw[:, 5:13].exp()
        sharpness = torch.sigmoid(4.0 * raw[:, 13:14] - 4.0)
        defog_strength = 0.95 * torch.sigmoid(4.0 * raw[:, 14:15] - 4.0)
        return contrast, gamma, gains, tone_weights, sharpness, defog_strength

    def forward(self, images, fog_mask=None):
        contrast, gamma, gains, tone_weights, sharpness, strength = self.settings(images)
        if fog_mask is not None:
            defogged = self.apply_defog(images, strength)
            images = torch.where(fog_mask.reshape(-1, 1, 1, 1), defogged, images)

        balanced = (images * gains).clamp(0, 1)
        corrected = balanced.clamp_min(1e-6).pow(gamma)
        corrected = torch.where(balanced > 0, corrected, 0.0)
        corrected = self.apply_tone(corrected, tone_weights)

        rgb_weights = corrected.new_tensor([0.299, 0.587, 0.114])
        luminance = (corrected * rgb_weights.view(1, 3, 1, 1)).sum(
            dim=1, keepdim=True
        )
        enhanced = 0.5 * (1.0 - torch.cos(torch.pi * luminance))
        enhanced_rgb = corrected * (enhanced / luminance.clamp_min(1e-6))
        adjusted = corrected + contrast * (enhanced_rgb - corrected)
        sharpened = self.apply_sharpen(adjusted, sharpness)
        return sharpened.clamp(0, 1)

    @staticmethod
    def apply_tone(images, tone_weights):
        """Apply a monotonic piecewise-linear tone curve."""
        num_segments = tone_weights.shape[1]
        scaled = images * num_segments
        mapped = torch.zeros_like(images)

        for segment in range(num_segments):
            contribution = (scaled - segment).clamp(0, 1)
            mapped = mapped + tone_weights[:, segment:segment + 1] * contribution

        return mapped / tone_weights.sum(dim=1, keepdim=True)

    @staticmethod
    def apply_sharpen(images, sharpness):
        """Add back image detail using a Gaussian unsharp mask."""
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
    def dark_channel(images):
        """Return the local minimum across RGB channels and nearby pixels."""
        channel_min = images.amin(dim=1, keepdim=True)
        return -F.max_pool2d(-channel_min, kernel_size=15, stride=1, padding=7)

    @staticmethod
    def apply_defog(images, strength):
        """Estimate atmospheric light and recover the image."""
        dark = ImageAdaptiveCNN.dark_channel(images).flatten(1)
        count = max(1, dark.shape[1] // 1000)
        indices = dark.topk(count, dim=1).indices
        candidates = images.flatten(2).gather(
            2, indices[:, None, :].expand(-1, 3, -1)
        )
        airlight = candidates.mean(dim=2).reshape(-1, 3, 1, 1).clamp_min(1e-3)
        normalized_dark = ImageAdaptiveCNN.dark_channel(images / airlight)
        transmission = (1.0 - strength * normalized_dark).clamp_min(0.1)
        return ((images - airlight) / transmission + airlight).clamp(0, 1)
