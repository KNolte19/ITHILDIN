# SPDX-FileCopyrightText: 2026 Kristopher Nolte
# SPDX-License-Identifier: AGPL-3.0-only

"""
Segmentation model for wing vein detection.

This module provides the U-Net++ architecture (EfficientNet-b0 encoder) for
wing vein segmentation, as trained by train_segment_model_local_v2.py. The
model takes the grayscale image as its only input channel and returns logits.
"""

import segmentation_models_pytorch as smp
import torch

from config_loader import get_config


def get_model(family="culicidae", pretrained=True):
    """
    Instantiates the Unet++ segmentation model, loads pretrained weights, and returns it.

    Must stay identical to build_segmentation_model() in train_segment_model_local_v2.py.

    Args:
        family (str): Insect family name
        pretrained (bool): Whether to load pretrained weights

    Returns:
        nn.Module: Fully constructed segmentation model.
    """
    config = get_config(family)
    device = torch.device(config["device"])
    model_path = config["model_paths"]["segmentation"]

    # All weights come from the weights file, so the ImageNet encoder is not downloaded
    model = smp.UnetPlusPlus(
        encoder_name="efficientnet-b0",
        encoder_weights=None,
        in_channels=1,  # Grayscale image
        classes=1       # Binary vein segmentation output (logits)
    ).to(device)

    if pretrained:
        # Load pretrained weights
        model.load_state_dict(torch.load(model_path, map_location=device))

    return model
