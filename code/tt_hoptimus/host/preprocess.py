"""Tile -> model input, as the upstream card: transforms.ToTensor() then Normalize(mean, std) on a 224 x 224 RGB tile."""

from __future__ import annotations

import numpy as np
import torch

from tt_hoptimus.reference.arch import HOPTIMUS0, Arch


def to_pixels(tiles, arch: Arch = HOPTIMUS0) -> torch.Tensor:
    """List of (H, W, 3) uint8 RGB arrays (or PIL images) -> (N, 3, H, W) fp32, normalised."""
    arr = np.stack([np.asarray(t, dtype=np.uint8)[..., :3] for t in tiles])
    if arr.shape[1:] != (arch.img, arch.img, 3):
        raise ValueError(f"tiles are {arr.shape[1:]}, expected ({arch.img}, {arch.img}, 3)")
    x = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(arch.mean).view(1, 3, 1, 1)
    std = torch.tensor(arch.std).view(1, 3, 1, 1)
    return (x - mean) / std
