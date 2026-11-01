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
            nn.Linear(8, 2),
        )
        # Start close to leaving the pretrained detector's input unchanged.
        nn.init.normal_(self.cnn[-1].weight, std=0.001)
        nn.init.zeros_(self.cnn[-1].bias)

    def settings(self, images):
        # Use a small preview to predict bounded contrast and brightness values.
        preview = F.interpolate(images, (64, 64), mode="bilinear", align_corners=False)
        raw = torch.tanh(self.cnn(preview))[:, :, None, None]
        contrast = 1 + 0.5 * raw[:, 0:1]
        brightness = 0.2 * raw[:, 1:2]
        return contrast, brightness

    def forward(self, images):
        contrast, brightness = self.settings(images)
        # Adjust around mid-gray, then keep pixel values in the [0, 1] range.
        adjusted = contrast * (images - 0.5) + 0.5 + brightness
        return adjusted.clamp(0, 1)
