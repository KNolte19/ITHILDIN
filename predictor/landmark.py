# SPDX-FileCopyrightText: 2026 Kristopher Nolte
# SPDX-License-Identifier: AGPL-3.0-only

"""
Landmark detection model for wing anatomical feature localization.

This module defines the stacked Hourglass network (Newell et al. 2016) trained by
train_landmark_model_local_v2.py. The model uses both the image and the vein
probability map of the segmentation model as inputs.

Architecture features:
- CoordConv stem for spatial awareness
- Stacked hourglasses with intermediate supervision
- Linear heatmap heads, upsampled to the input resolution

The classes below must stay identical to the architecture in
train_landmark_model_local_v2.py, or the trained weights will not load.
"""

import torch
import torch.nn.functional as F
from torch import nn

from config_loader import get_config

HM_STRIDE = 2  # Stride of the stem; not stored in the weights (HM_STRIDE in the training script)


# ---------------------- Custom Layers ---------------------- #
class CoordConv(nn.Module):
    """
    CoordConv layer that appends normalized x and y coordinate channels
    to the input tensor before applying a standard 2D convolution.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(CoordConv, self).__init__()
        self.conv = nn.Conv2d(in_channels + 2, out_channels, kernel_size, stride, padding)

    def forward(self, x):
        batch_size, _, height, width = x.size()
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, height, device=x.device),
            torch.linspace(-1, 1, width, device=x.device),
            indexing="ij"
        )
        coords = torch.stack([xx, yy]).unsqueeze(0).expand(batch_size, 2, height, width)
        return self.conv(torch.cat([x, coords], dim=1))


def norm_relu(channels):
    """GroupNorm + ReLU; GroupNorm instead of BatchNorm because of the small batch size."""
    return nn.Sequential(nn.GroupNorm(8, channels), nn.ReLU(inplace=True))


class Residual(nn.Module):
    """Pre-activation bottleneck residual block (Newell et al. 2016, Fig. 4)."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        mid = out_channels // 2
        self.body = nn.Sequential(
            norm_relu(in_channels), nn.Conv2d(in_channels, mid, 1),
            norm_relu(mid), nn.Conv2d(mid, mid, 3, padding=1),
            norm_relu(mid), nn.Conv2d(mid, out_channels, 1),
        )
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        return self.body(x) + self.skip(x)


class Hourglass(nn.Module):
    """
    One recursive hourglass module: a residual skip branch at the current
    resolution plus a max-pooled branch that recurses `depth` times.
    """
    def __init__(self, depth, channels):
        super().__init__()
        self.skip = Residual(channels, channels)
        self.down = Residual(channels, channels)
        self.inner = Hourglass(depth - 1, channels) if depth > 1 else Residual(channels, channels)
        self.up = Residual(channels, channels)

    def forward(self, x):
        low = self.up(self.inner(self.down(F.max_pool2d(x, 2, ceil_mode=True))))
        return self.skip(x) + F.interpolate(low, size=x.shape[2:], mode='nearest')


class StackedHourglass(nn.Module):
    """
    Stacked Hourglass network (Newell et al. 2016) for landmark localization,
    conditioned on CoordConv channels and the vein probability map.

    Returns one list entry of linear heatmaps (B, output_channels, H, W) per stack,
    at the input resolution; the last one is the final prediction.
    """
    def __init__(self, in_channels=1, num_stacks=2, depth=4, channels=64, output_channels=17, stride=HM_STRIDE):
        super().__init__()
        self.num_stacks = num_stacks

        # +1 input channel for the vein probability map
        self.stem = nn.Sequential(
            CoordConv(in_channels + 1, channels // 2, kernel_size=7, stride=stride, padding=3),
            Residual(channels // 2, channels),
            Residual(channels, channels),
        )
        self.hourglasses = nn.ModuleList([Hourglass(depth, channels) for _ in range(num_stacks)])
        self.features = nn.ModuleList([
            nn.Sequential(Residual(channels, channels), nn.Conv2d(channels, channels, 1), norm_relu(channels))
            for _ in range(num_stacks)
        ])
        self.heads = nn.ModuleList([nn.Conv2d(channels, output_channels, 1) for _ in range(num_stacks)])
        self.merge_features = nn.ModuleList([nn.Conv2d(channels, channels, 1) for _ in range(num_stacks - 1)])
        self.merge_heatmaps = nn.ModuleList([nn.Conv2d(output_channels, channels, 1) for _ in range(num_stacks - 1)])

    def forward(self, image, segmentation):
        """
        Args:
            image: Input image tensor of shape (B, C, H, W)
            segmentation: Vein probability map of shape (B, 1, H, W)

        Returns:
            List of num_stacks heatmap tensors (B, output_channels, H, W).
        """
        x = self.stem(torch.cat([image, segmentation], dim=1))
        outputs = []
        for i in range(self.num_stacks):
            feat = self.features[i](self.hourglasses[i](x))
            heatmaps = self.heads[i](feat)
            outputs.append(F.interpolate(heatmaps, size=image.shape[2:], mode="bilinear", align_corners=False))
            if i < self.num_stacks - 1:  # merge at the internal resolution
                x = x + self.merge_features[i](feat) + self.merge_heatmaps[i](heatmaps)
        return outputs


def stacked_hourglass_from_state_dict(state_dict):
    """
    Build a StackedHourglass whose stacks, depth, channels and landmark count
    match the given weights, so they need not be repeated in the config.
    """
    num_stacks = len({k.split(".")[1] for k in state_dict if k.startswith("heads.")})
    output_channels, channels = state_dict["heads.0.weight"].shape[:2]
    depth = max(k.split(".").count("inner") for k in state_dict if k.startswith("hourglasses.0."))
    return StackedHourglass(in_channels=1, num_stacks=num_stacks, depth=depth,
                            channels=channels, output_channels=output_channels)


def get_model(family="culicidae"):
    """
    Instantiates the stacked Hourglass model, loads pretrained weights, and returns it.

    Args:
        family (str): Insect family name

    Returns:
        StackedHourglass: The landmark detection model with loaded weights.
    """
    config = get_config(family)
    device = torch.device(config["device"])
    N_landmarks = config["N_landmarks"]
    model_path = config["model_paths"]["landmark"]

    state_dict = torch.load(model_path, map_location=device)
    landmark_model = stacked_hourglass_from_state_dict(state_dict)

    if landmark_model.heads[0].out_channels != N_landmarks:
        raise ValueError(
            f"Landmark weights {model_path} predict {landmark_model.heads[0].out_channels} "
            f"landmarks, but the '{family}' config expects N_landmarks={N_landmarks}"
        )

    # Load pretrained weights
    landmark_model.load_state_dict(state_dict)

    return landmark_model
