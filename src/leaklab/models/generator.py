"""A small conditional generator for the DP synthetic-data pillar.

The third thing the PhD is about is synthetic medical data with formal privacy
guarantees: instead of sharing real patient images, train a generator and share its
output. The promise is that synthetic images carry the useful statistics of the
data without exposing any individual. LeakLab puts that promise to the test.

The generator here is a small conditional variational autoencoder (VAE). A VAE
learns to compress each image into a low-dimensional latent code and decode it back;
once trained, sampling random codes and decoding them produces new images. It is
conditional because it also takes the class label, so we can ask it for a "normal"
or an "abnormal" image on demand. I chose a VAE over a GAN or a diffusion model for
one practical reason: it trains stably and quickly on a laptop, which keeps the
whole project runnable. The heavier generative families (diffusion in particular)
are what a production system, and this group's own work, would reach for; that is
noted honestly in the README.

The point of the pillar is not the picture quality. It is the comparison:

  * a non-private generator, trained normally, versus
  * a differentially private generator, trained with the same DP-SGD mechanism as
    the classifier (via the general per-sample-loop trainer, because the VAE's
    forward pass samples latent noise),

evaluated on the same three axes used for real synthetic-data work: does the
synthetic data train a useful classifier (utility), how realistic is it (a
fidelity proxy), and does the generator leak its training patients (privacy). The
recurring lesson, which echoes Ziller et al. (2025) on privacy filters, is that the
non-private generator can pass a naive "are these just copies?" check and still leak
under a real membership attack, while the DP generator does not.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMG_SIZE = 28
IMG_FLAT = IMG_SIZE * IMG_SIZE


class ConditionalVAE(nn.Module):
    """A compact conditional VAE over 28x28 grayscale images.

    The label is turned into a small embedding and concatenated to both the encoder
    input and the latent code before decoding, which is the standard way to make a
    VAE class-conditional. Everything is fully connected and tiny so it trains fast.
    """

    def __init__(self, n_classes: int = 2, latent_dim: int = 16, hidden: int = 256, label_embed: int = 8):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_classes = n_classes
        self.label_emb = nn.Embedding(n_classes, label_embed)

        self.enc = nn.Sequential(
            nn.Linear(IMG_FLAT + label_embed, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
        )
        self.to_mu = nn.Linear(hidden, latent_dim)
        self.to_logvar = nn.Linear(hidden, latent_dim)

        self.dec = nn.Sequential(
            nn.Linear(latent_dim + label_embed, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, IMG_FLAT),  # logits for a Bernoulli-style pixel decoder
        )

    def encode(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(torch.cat([x.view(x.size(0), -1), self.label_emb(y)], dim=1))
        return self.to_mu(h), self.to_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        # The one stochastic step: sample z = mu + sigma * eps. This randomness is
        # why the VAE is trained with the per-sample-loop DP trainer, not vmap.
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        logits = self.dec(torch.cat([z, self.label_emb(y)], dim=1))
        return logits.view(-1, 1, IMG_SIZE, IMG_SIZE)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        mu, logvar = self.encode(x, y)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, y), mu, logvar


def vae_loss(recon_logits: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    """ELBO loss: reconstruction (Bernoulli cross-entropy) plus a KL term to the prior.

    The reconstruction term pushes decoded images to match the input; the KL term
    keeps the latent codes close to a standard normal so we can sample from it. beta
    weights the KL (beta < 1 favours sharper reconstructions on small data).
    """
    recon = F.binary_cross_entropy_with_logits(
        recon_logits.view(x.size(0), -1), x.view(x.size(0), -1), reduction="none"
    ).sum(dim=1)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    return (recon + beta * kl).mean()


def vae_single_loss(model: ConditionalVAE, single_x: torch.Tensor, single_y: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    """Per-example VAE loss, the callable the DP per-sample-loop trainer expects."""
    recon_logits, mu, logvar = model(single_x, single_y)
    return vae_loss(recon_logits, single_x, mu, logvar, beta=beta)


@torch.no_grad()
def sample_synthetic(
    model: ConditionalVAE, n_per_class: int, n_classes: int = 2, seed: int = 0, device: str = "cpu"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate a labelled synthetic cohort: sample latent codes, decode per class.

    Returns (images in [0, 1] shaped (N, 1, 28, 28), labels). This is the synthetic
    dataset the utility and privacy evaluations run on.
    """
    model.eval()
    torch.manual_seed(seed)
    xs, ys = [], []
    for c in range(n_classes):
        z = torch.randn(n_per_class, model.latent_dim, device=device)
        y = torch.full((n_per_class,), c, dtype=torch.long, device=device)
        imgs = torch.sigmoid(model.decode(z, y))  # logits -> pixel probabilities in [0, 1]
        xs.append(imgs)
        ys.append(y)
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


@torch.no_grad()
def reconstruction_loss_per_example(model: ConditionalVAE, x: torch.Tensor, y: torch.Tensor, idx: np.ndarray, n_draws: int = 4) -> np.ndarray:
    """Average reconstruction loss for each example (lower = the generator fits it well).

    This is the signal the generator membership attack uses: a generator that
    memorised a training image reconstructs it with unusually low loss. We average a
    few stochastic draws to reduce variance from the latent sampling.
    """
    model.eval()
    rows = np.asarray(idx)
    out = np.zeros(len(rows), dtype=np.float64)
    for _ in range(n_draws):
        recon_logits, mu, logvar = model(x[rows], y[rows])
        per = F.binary_cross_entropy_with_logits(
            recon_logits.view(len(rows), -1), x[rows].view(len(rows), -1), reduction="none"
        ).sum(dim=1)
        out += per.cpu().numpy()
    return out / n_draws


def train_vae_plain(
    model: ConditionalVAE,
    x: torch.Tensor,
    y: torch.Tensor,
    train_idx: np.ndarray,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    beta: float = 1.0,
    seed: int = 0,
    verbose: bool = False,
) -> ConditionalVAE:
    """Ordinary (non-private) VAE training. The careless generator."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    idx = np.asarray(train_idx)
    model.train()
    for epoch in range(epochs):
        order = rng.permutation(len(idx))
        running = 0.0
        n_b = 0
        for start in range(0, len(idx), batch_size):
            rows = idx[order[start : start + batch_size]]
            opt.zero_grad(set_to_none=True)
            recon_logits, mu, logvar = model(x[rows], y[rows])
            loss = vae_loss(recon_logits, x[rows], mu, logvar, beta=beta)
            loss.backward()
            opt.step()
            running += float(loss.detach())
            n_b += 1
        if verbose:
            print(f"  [vae] epoch {epoch + 1:02d}/{epochs}  loss={running / max(1, n_b):.2f}")
    model.eval()
    return model
