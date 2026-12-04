"""A compact convolutional VAE for single-channel 28 x 28 digit images."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class MNISTVAE(nn.Module):
    def __init__(self, latent_dim: int = 16) -> None:
        super().__init__()
        if latent_dim < 1:
            raise ValueError("latent_dim must be positive.")
        self.latent_dim = latent_dim
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 32, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.SiLU(),
        )
        self.mean = nn.Linear(128, latent_dim)
        self.log_variance = nn.Linear(128, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 32 * 7 * 7),
            nn.SiLU(),
            nn.Unflatten(1, (32, 7, 7)),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1),
        )

    def posterior(self, image: Tensor) -> tuple[Tensor, Tensor]:
        features = self.features(image)
        return self.mean(features), self.log_variance(features)

    def encode(self, image: Tensor) -> Tensor:
        """Return the posterior mean for paired, reproducible comparisons."""
        mean, _ = self.posterior(image)
        return mean

    def decode(self, latent: Tensor) -> Tensor:
        return self.decoder(latent).sigmoid()

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mean, log_variance = self.posterior(image)
        latent = mean + torch.exp(0.5 * log_variance) * torch.randn_like(mean)
        return self.decoder(latent), mean, log_variance


def vae_loss(
    logits: Tensor, image: Tensor, mean: Tensor, log_variance: Tensor, beta: float
) -> Tensor:
    """Mean over the batch of binary cross-entropy plus weighted KL."""
    reconstruction = F.binary_cross_entropy_with_logits(
        logits, image, reduction="sum"
    )
    kl = -0.5 * torch.sum(1 + log_variance - mean.square() - log_variance.exp())
    return (reconstruction + beta * kl) / image.shape[0]
