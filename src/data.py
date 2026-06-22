"""Tiny synthetic image dataset for smoke testing the GAN.

The generated images are simple structured patterns (centred bright blobs with
random radius and intensity) so the data has clear low frequency structure that
a tiny DCGAN can begin to fit. Pixels live in [-1, 1] to match the tanh output
of the generator.
"""

from __future__ import annotations

import torch


def make_synthetic_batch(
    batch_size: int,
    img_channels: int = 1,
    img_size: int = 32,
    seed: int | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Return a batch of synthetic blob images in [-1, 1]."""
    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(seed)

    coords = torch.linspace(-1.0, 1.0, img_size)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    grid = torch.stack([yy, xx])  # (2, H, W)

    images = torch.empty(batch_size, img_channels, img_size, img_size)
    for b in range(batch_size):
        cy = (torch.rand(1, generator=generator).item() - 0.5) * 0.6
        cx = (torch.rand(1, generator=generator).item() - 0.5) * 0.6
        radius = 0.2 + 0.4 * torch.rand(1, generator=generator).item()
        dist2 = (grid[0] - cy) ** 2 + (grid[1] - cx) ** 2
        blob = torch.exp(-dist2 / (2 * radius ** 2))
        for c in range(img_channels):
            images[b, c] = blob

    # Scale from [0, 1] to [-1, 1].
    images = images * 2.0 - 1.0
    return images.to(device)
