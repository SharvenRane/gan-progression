import torch

from src.data import make_synthetic_batch
from src.train import gan_step, make_models, weights_init


def test_single_step_runs_and_returns_finite_losses():
    torch.manual_seed(0)
    g, d = make_models(latent_dim=64, img_channels=1, img_size=32, use_mapping=True, use_noise=True)
    opt_g = torch.optim.Adam(g.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(d.parameters(), lr=2e-4, betas=(0.5, 0.999))
    real = make_synthetic_batch(8, img_channels=1, img_size=32, seed=1)

    losses = gan_step(g, d, real, opt_g, opt_d, latent_dim=64)
    assert losses.d_loss == losses.d_loss  # not NaN
    assert losses.g_loss == losses.g_loss
    assert losses.d_loss > 0.0
    assert losses.g_loss > 0.0


def test_discriminator_loss_decreases_on_fixed_batch():
    # With the generator frozen, repeated discriminator updates on a fixed
    # real batch and a fixed latent batch should drive the discriminator loss
    # down: it learns to separate the real blobs from the current fakes.
    torch.manual_seed(0)
    g, d = make_models(latent_dim=32, img_channels=1, img_size=16, use_mapping=True, use_noise=True)
    for p in g.parameters():
        p.requires_grad_(False)
    opt_g = torch.optim.Adam(g.parameters(), lr=1e-4)
    opt_d = torch.optim.Adam(d.parameters(), lr=1e-3, betas=(0.5, 0.999))

    real = make_synthetic_batch(16, img_channels=1, img_size=16, seed=2)
    z = torch.randn(16, 32)

    first = gan_step(g, d, real, opt_g, opt_d, latent_dim=32, z=z)
    last = first
    for _ in range(40):
        last = gan_step(g, d, real, opt_g, opt_d, latent_dim=32, z=z)

    assert last.d_loss < first.d_loss


def test_generator_loss_decreases_against_frozen_discriminator():
    # Freeze the discriminator and run only generator updates by giving the
    # discriminator a no op optimizer. The generator should reduce its loss as
    # it learns to push the frozen discriminator toward the real label.
    torch.manual_seed(0)
    g, d = make_models(latent_dim=32, img_channels=1, img_size=16, use_mapping=True, use_noise=False)
    for p in d.parameters():
        p.requires_grad_(False)

    opt_g = torch.optim.Adam(g.parameters(), lr=2e-3, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(d.parameters(), lr=0.0)

    real = make_synthetic_batch(16, img_channels=1, img_size=16, seed=3)
    z = torch.randn(16, 32)

    first = gan_step(g, d, real, opt_g, opt_d, latent_dim=32, z=z)
    last = first
    for _ in range(60):
        last = gan_step(g, d, real, opt_g, opt_d, latent_dim=32, z=z)

    assert last.g_loss < first.g_loss


def test_weights_init_sets_conv_std():
    g, _ = make_models(latent_dim=16, img_size=16)
    g.apply(weights_init)
    # Project layer is a conv transpose; its std should be near 0.02.
    std = g.project.weight.data.std().item()
    assert 0.005 < std < 0.05


def test_synthetic_batch_range_and_shape():
    batch = make_synthetic_batch(6, img_channels=3, img_size=32, seed=7)
    assert batch.shape == (6, 3, 32, 32)
    assert batch.min() >= -1.0 - 1e-5
    assert batch.max() <= 1.0 + 1e-5
