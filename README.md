# gan-progression

A small, working DCGAN that you can train on tiny images, with a couple of
building blocks from StyleGAN bolted on so you can see how the architecture
progresses from the plain convolutional generator toward a style based one.
Everything runs on CPU in a couple of seconds, so the focus is on correct
plumbing and a stable training loop rather than producing pretty pictures.

## What is in here

The generator is a standard DCGAN stack of transposed convolutions that
projects a latent vector up to a square image (16, 32, or 64 pixels) and ends
in a tanh so outputs live in the range minus one to one. On top of that base
there are two optional pieces taken from StyleGAN:

* A **mapping network**, a small MLP that turns the input latent z into an
  intermediate latent w. It normalizes z onto the unit hypersphere first, the
  same trick StyleGAN uses, and keeps the dimension the same so w drops
  straight into the synthesis path.
* **Noise injection**, a per channel learned scale applied to fresh Gaussian
  noise that gets added to each feature map. The scale starts at zero, so a
  freshly built generator behaves exactly like the plain DCGAN and only learns
  to use noise if it helps.

Both pieces are toggled with `use_mapping` and `use_noise`, which makes it easy
to compare the plain DCGAN against the style flavored variant.

The discriminator mirrors the generator with strided convolutions down to a
single logit per image, and the training step uses the non saturating GAN loss
with binary cross entropy on logits.

## Layout

```
src/
  models.py   Generator, Discriminator, MappingNetwork, NoiseInjection
  train.py    gan_step, weights_init, make_models
  data.py     make_synthetic_batch (tiny blob images in [-1, 1])
tests/
  test_models.py   shape and behavior checks for the modules
  test_train.py    one training step plus loss reduction checks
```

## Running the tests

```
python -m pytest tests/ -q
```

The suite is property based. It checks that the generator emits the target
image shape across sizes and channel counts, that outputs stay in the tanh
range, that noise injection is the identity at initialization, and that one
discriminator update and one generator update each reduce their own loss on a
fixed tiny batch. On the development machine all fourteen tests pass in about
two seconds on CPU.

## A quick training loop

```python
import torch
from src.train import make_models, gan_step
from src.data import make_synthetic_batch

g, d = make_models(latent_dim=64, img_channels=1, img_size=32)
opt_g = torch.optim.Adam(g.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_d = torch.optim.Adam(d.parameters(), lr=2e-4, betas=(0.5, 0.999))

for step in range(200):
    real = make_synthetic_batch(32, img_channels=1, img_size=32)
    losses = gan_step(g, d, real, opt_g, opt_d, latent_dim=64)
    if step % 20 == 0:
        print(step, losses.d_loss, losses.g_loss)
```

The synthetic data is a set of centred bright blobs with random position,
radius, and intensity, which gives the network real low frequency structure to
latch onto while staying trivial to generate on the fly with no downloads.

## Notes

This repo is a teaching scaffold, not a leaderboard entry. The numbers you get
out of it depend entirely on the run, so there are no quoted scores here. If
you want to push it further, swap the synthetic blobs for a small built in
dataset, widen the feature maps, and let it train for more steps.
