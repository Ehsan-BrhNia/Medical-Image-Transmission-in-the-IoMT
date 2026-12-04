"""Train and load the MNIST VAE using the official train and test splits."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .vae import MNISTVAE, vae_loss


def mnist(data: Path, *, train: bool, download: bool) -> datasets.MNIST:
    return datasets.MNIST(
        root=str(data), train=train, download=download, transform=transforms.ToTensor()
    )


def train_mnist(
    *,
    data: Path,
    checkpoint: Path,
    epochs: int,
    batch_size: int,
    latent_dim: int,
    beta: float,
    learning_rate: float,
    seed: int,
    device: torch.device,
    download: bool,
) -> None:
    torch.manual_seed(seed)
    training = mnist(data, train=True, download=download)
    loader = DataLoader(
        training,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model = MNISTVAE(latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for epoch in range(1, epochs + 1):
        total = 0.0
        for image, _ in loader:
            image = image.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, mean, log_variance = model(image)
            loss = vae_loss(logits, image, mean, log_variance, beta)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(image)
        print(f"epoch {epoch}/{epochs} training loss = {total / len(training):.3f}", flush=True)

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": 1,
            "latent_dim": latent_dim,
            "epochs": epochs,
            "beta": beta,
            "seed": seed,
            "state_dict": model.state_dict(),
        },
        checkpoint,
    )
    print(f"Saved {checkpoint}")


def load_mnist_vae(checkpoint: Path, device: torch.device) -> MNISTVAE:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload["format"] != 1:
        raise ValueError(f"Unsupported checkpoint format {payload['format']!r}.")
    model = MNISTVAE(payload["latent_dim"])
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval()
