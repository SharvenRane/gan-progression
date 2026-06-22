"""Model definitions for a DCGAN plus StyleGAN style building blocks.

The generator follows the standard DCGAN transposed convolution stack and is
sized for tiny images (default 32x32). On top of the plain DCGAN we add two
ingredients borrowed from StyleGAN: a mapping network that turns the latent
vector z into an intermediate style vector w, and per layer noise injection
that adds learned scaled noise to feature maps. Both can be toggled so the
plain DCGAN remains available for comparison.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MappingNetwork(nn.Module):
    """Maps a latent vector z to an intermediate latent w.

    This mirrors the StyleGAN idea of disentangling the input distribution
    through a small multilayer perceptron before the synthesis network. The
    output dimension equals the input dimension here so w can be reused as the
    channel wise style for the first generator block.
    """

    def __init__(self, latent_dim: int, hidden_dim: int = 128, num_layers: int = 4):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        layers: list[nn.Module] = []
        in_dim = latent_dim
        for i in range(num_layers - 1):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, latent_dim))
        self.net = nn.Sequential(*layers)
        self.latent_dim = latent_dim

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # Normalize z onto the unit hypersphere as StyleGAN does, then map.
        z = z * torch.rsqrt(z.pow(2).mean(dim=1, keepdim=True) + 1e-8)
        return self.net(z)


class NoiseInjection(nn.Module):
    """Adds learnable per channel scaled Gaussian noise to a feature map.

    Each channel gets a single learned weight. At training time fresh noise is
    sampled; an explicit noise tensor can also be passed for deterministic
    behaviour in tests.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        if noise is None:
            batch, _, height, width = x.shape
            noise = torch.randn(batch, 1, height, width, device=x.device, dtype=x.dtype)
        return x + self.weight * noise


class Generator(nn.Module):
    """DCGAN generator for tiny square images.

    With ``use_mapping`` the latent z is first passed through a
    :class:`MappingNetwork`. With ``use_noise`` each upsampling block injects
    noise via :class:`NoiseInjection`. The default image size is 32 which gives
    a clean three block transposed convolution stack: 4 -> 8 -> 16 -> 32.
    """

    def __init__(
        self,
        latent_dim: int = 64,
        img_channels: int = 1,
        img_size: int = 32,
        feature_maps: int = 32,
        use_mapping: bool = True,
        use_noise: bool = True,
    ):
        super().__init__()
        if img_size not in (16, 32, 64):
            raise ValueError("img_size must be one of 16, 32, 64")
        self.latent_dim = latent_dim
        self.img_channels = img_channels
        self.img_size = img_size
        self.use_mapping = use_mapping
        self.use_noise = use_noise

        self.mapping = MappingNetwork(latent_dim) if use_mapping else None

        # Number of upsampling blocks after the initial 4x4 projection.
        num_up = {16: 2, 32: 3, 64: 4}[img_size]

        # Initial projection from the latent vector to a 4x4 feature map.
        init_ch = feature_maps * (2 ** (num_up - 1))
        self.project = nn.ConvTranspose2d(latent_dim, init_ch, kernel_size=4, stride=1, padding=0, bias=False)
        self.project_bn = nn.BatchNorm2d(init_ch)
        self.project_noise = NoiseInjection(init_ch) if use_noise else None

        up_blocks: list[nn.Module] = []
        noise_blocks: list[nn.Module] = []
        in_ch = init_ch
        for _ in range(num_up - 1):
            out_ch = in_ch // 2
            up_blocks.append(
                nn.Sequential(
                    nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                )
            )
            noise_blocks.append(NoiseInjection(out_ch) if use_noise else nn.Identity())
            in_ch = out_ch

        self.up_blocks = nn.ModuleList(up_blocks)
        self.noise_blocks = nn.ModuleList(noise_blocks)
        self.relu = nn.ReLU(inplace=True)

        # Final block to the target image with tanh output in [-1, 1].
        self.to_image = nn.Sequential(
            nn.ConvTranspose2d(in_ch, img_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.dim() != 2 or z.shape[1] != self.latent_dim:
            raise ValueError(f"expected z of shape (batch, {self.latent_dim}), got {tuple(z.shape)}")
        if self.mapping is not None:
            z = self.mapping(z)
        x = z.view(z.shape[0], self.latent_dim, 1, 1)
        x = self.project(x)
        x = self.project_bn(x)
        if self.project_noise is not None:
            x = self.project_noise(x)
        x = self.relu(x)
        for block, noise in zip(self.up_blocks, self.noise_blocks):
            x = block(x)
            x = noise(x)
        return self.to_image(x)


class Discriminator(nn.Module):
    """DCGAN discriminator for tiny square images.

    Mirrors the generator with strided convolutions down to a single logit.
    Output is a raw logit per sample suitable for ``BCEWithLogitsLoss``.
    """

    def __init__(
        self,
        img_channels: int = 1,
        img_size: int = 32,
        feature_maps: int = 32,
    ):
        super().__init__()
        if img_size not in (16, 32, 64):
            raise ValueError("img_size must be one of 16, 32, 64")
        self.img_size = img_size

        num_down = {16: 2, 32: 3, 64: 4}[img_size]

        layers: list[nn.Module] = []
        in_ch = img_channels
        out_ch = feature_maps
        for i in range(num_down):
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False))
            if i > 0:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            in_ch = out_ch
            out_ch = out_ch * 2

        # After num_down stride 2 steps the spatial size is 4x4.
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Conv2d(in_ch, 1, kernel_size=4, stride=1, padding=0, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x.view(x.shape[0], 1)
