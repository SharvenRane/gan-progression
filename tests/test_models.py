import torch

from src.models import Generator, Discriminator, MappingNetwork, NoiseInjection


def test_generator_output_shape_default():
    g = Generator(latent_dim=64, img_channels=1, img_size=32)
    z = torch.randn(5, 64)
    out = g(z)
    assert out.shape == (5, 1, 32, 32)


def test_generator_output_in_tanh_range():
    g = Generator(latent_dim=32, img_channels=3, img_size=16)
    z = torch.randn(4, 32)
    out = g(z)
    assert out.shape == (4, 3, 16, 16)
    assert out.min() >= -1.0 - 1e-5
    assert out.max() <= 1.0 + 1e-5


def test_generator_shapes_across_sizes_and_channels():
    for size in (16, 32, 64):
        for ch in (1, 3):
            g = Generator(latent_dim=48, img_channels=ch, img_size=size)
            z = torch.randn(2, 48)
            out = g(z)
            assert out.shape == (2, ch, size, size)


def test_generator_rejects_wrong_latent_shape():
    g = Generator(latent_dim=16, img_size=16)
    bad = torch.randn(3, 8)
    try:
        g(bad)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_discriminator_output_shape():
    d = Discriminator(img_channels=1, img_size=32)
    x = torch.randn(7, 1, 32, 32)
    out = d(x)
    assert out.shape == (7, 1)


def test_mapping_network_preserves_dim():
    m = MappingNetwork(latent_dim=64)
    z = torch.randn(8, 64)
    w = m(z)
    assert w.shape == (8, 64)


def test_noise_injection_zero_init_is_identity():
    # Weight initialises to zero so a freshly built layer adds nothing.
    inj = NoiseInjection(channels=4)
    x = torch.randn(3, 4, 8, 8)
    out = inj(x)
    assert torch.allclose(out, x)


def test_noise_injection_adds_noise_after_weight_set():
    inj = NoiseInjection(channels=2)
    with torch.no_grad():
        inj.weight.fill_(1.0)
    x = torch.zeros(1, 2, 4, 4)
    noise = torch.ones(1, 1, 4, 4)
    out = inj(x, noise=noise)
    assert torch.allclose(out, torch.ones_like(out))


def test_mapping_toggle_changes_module():
    g_with = Generator(latent_dim=16, img_size=16, use_mapping=True)
    g_without = Generator(latent_dim=16, img_size=16, use_mapping=False)
    assert g_with.mapping is not None
    assert g_without.mapping is None
