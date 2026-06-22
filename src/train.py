"""Training utilities for the DCGAN.

The core is :func:`gan_step` which runs one discriminator update followed by
one generator update on a single batch of real images. It uses the standard
non saturating GAN loss with binary cross entropy on logits. The function
returns the losses so a caller (or a test) can check that repeated steps on a
fixed batch reduce them.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .models import Generator, Discriminator


def weights_init(module: nn.Module) -> None:
    """DCGAN weight initialisation: normal(0, 0.02) for conv and batchnorm."""
    classname = module.__class__.__name__
    if "Conv" in classname:
        if module.weight is not None:
            nn.init.normal_(module.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        if module.weight is not None:
            nn.init.normal_(module.weight.data, 1.0, 0.02)
        if module.bias is not None:
            nn.init.constant_(module.bias.data, 0.0)


@dataclass
class StepLosses:
    d_loss: float
    g_loss: float


def gan_step(
    generator: Generator,
    discriminator: Discriminator,
    real_images: torch.Tensor,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    latent_dim: int,
    device: torch.device | str = "cpu",
    z: torch.Tensor | None = None,
) -> StepLosses:
    """Run one discriminator update and one generator update.

    Parameters
    ----------
    generator, discriminator
        The two networks.
    real_images
        A batch of real images in [-1, 1] with shape (batch, channels, h, w).
    opt_g, opt_d
        Optimizers for the generator and discriminator.
    latent_dim
        Size of the latent vector z.
    z
        Optional fixed latent batch. If omitted a fresh one is sampled. Passing
        a fixed z makes the step deterministic for tests.
    """
    criterion = nn.BCEWithLogitsLoss()
    batch_size = real_images.shape[0]
    real_images = real_images.to(device)

    real_label = torch.ones(batch_size, 1, device=device)
    fake_label = torch.zeros(batch_size, 1, device=device)

    if z is None:
        z = torch.randn(batch_size, latent_dim, device=device)

    # ---- Discriminator update ----
    opt_d.zero_grad(set_to_none=True)
    logits_real = discriminator(real_images)
    loss_real = criterion(logits_real, real_label)

    fake_images = generator(z)
    logits_fake = discriminator(fake_images.detach())
    loss_fake = criterion(logits_fake, fake_label)

    d_loss = loss_real + loss_fake
    # Only run the discriminator backward and step when it has trainable
    # parameters. Tests may freeze the discriminator to isolate the generator.
    if d_loss.requires_grad:
        d_loss.backward()
        opt_d.step()

    # ---- Generator update (non saturating) ----
    opt_g.zero_grad(set_to_none=True)
    logits_fake_for_g = discriminator(fake_images)
    g_loss = criterion(logits_fake_for_g, real_label)
    if g_loss.requires_grad:
        g_loss.backward()
        opt_g.step()

    return StepLosses(d_loss=float(d_loss.detach()), g_loss=float(g_loss.detach()))


def make_models(
    latent_dim: int = 64,
    img_channels: int = 1,
    img_size: int = 32,
    feature_maps: int = 32,
    use_mapping: bool = True,
    use_noise: bool = True,
    device: torch.device | str = "cpu",
) -> tuple[Generator, Discriminator]:
    """Build and initialise a generator and discriminator pair."""
    g = Generator(
        latent_dim=latent_dim,
        img_channels=img_channels,
        img_size=img_size,
        feature_maps=feature_maps,
        use_mapping=use_mapping,
        use_noise=use_noise,
    ).to(device)
    d = Discriminator(
        img_channels=img_channels,
        img_size=img_size,
        feature_maps=feature_maps,
    ).to(device)
    g.apply(weights_init)
    d.apply(weights_init)
    return g, d
