"""SAM video inputs from native-resolution RGB frames."""

from __future__ import annotations

import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
RGB_PREPROCESSING = "torch-rgb-uint8-float32-bilinear-antialias-square"


def preprocess_rgb(
    rgb: torch.Tensor, image_size: int, mean: torch.Tensor, std: torch.Tensor,
    *, out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Squash HWC uint8 RGB to a normalized CHW square on the constants' device.

    The stager can supply an already transferred frame. Keep the transfer
    separate from the cast so only the native bytes cross the device boundary.
    """
    if rgb.dtype != torch.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("SAM input must be an HWC uint8 RGB frame")
    rgb = rgb.to(mean.device, non_blocking=True)
    image = rgb.permute(2, 0, 1).to(dtype=torch.float32, memory_format=torch.contiguous_format)
    resized = F.interpolate(
        image.unsqueeze(0), size=(image_size, image_size),
        mode="bilinear", antialias=True, align_corners=False,
    )[0]
    resized.div_(255.0).sub_(mean)
    return torch.div(resized, std, out=resized if out is None else out)
