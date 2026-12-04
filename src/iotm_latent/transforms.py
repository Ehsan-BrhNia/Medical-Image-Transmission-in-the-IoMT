"""Known-noise reconstruction and the byte-domain masking operations."""

from dataclasses import dataclass
from math import isfinite
from random import Random

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class FloatTrace:
    terminal: Tensor
    cumulative_alphas: Tensor
    betas: Tensor
    draws: tuple[Tensor, ...]


@dataclass(frozen=True)
class MaskConfig:
    horizon: int = 2048
    active_steps: int = 50
    noise_level: float = 0.1
    logistic_rate: float = 3.9
    extend_factor: int = 10

    def __post_init__(self) -> None:
        if not 0 < self.active_steps < self.horizon:
            raise ValueError("Require 0 < active_steps < horizon.")
        if not isfinite(self.noise_level) or self.noise_level < 0:
            raise ValueError("noise_level must be finite and nonnegative.")
        if not 0 < self.logistic_rate <= 4 or self.extend_factor < 1:
            raise ValueError("Require 0 < logistic_rate <= 4 and extend_factor >= 1.")


@dataclass(frozen=True)
class MaskedLatent:
    masked_bytes: np.ndarray
    quantized_bytes: np.ndarray
    steps: tuple[int, ...]
    noise_sum: Tensor
    clip_events: int


def forward_known_noise(
    latent: Tensor, *, seed: int, steps: int = 50
) -> FloatTrace:
    """Port of the notebook recurrence that multiplies by the cumulative alpha."""
    if steps < 1:
        raise ValueError("steps must be positive.")
    latent = latent.to(torch.float32)
    generator = torch.Generator(device=latent.device).manual_seed(seed)
    betas = torch.linspace(0.0001, 0.02, steps, device=latent.device, dtype=latent.dtype)
    cumulative_alphas = torch.cumprod(1 - betas, dim=0)
    state = latent
    draws = []
    for alpha_bar, beta in zip(cumulative_alphas, betas):
        noise = torch.randn(
            state.shape, dtype=state.dtype, device=state.device, generator=generator
        )
        state = alpha_bar.sqrt() * state + beta.sqrt() * noise
        draws.append(noise)
    return FloatTrace(state, cumulative_alphas, betas, tuple(draws))


def invert_known_noise(trace: FloatTrace) -> Tensor:
    """Invert the recorded float transform using the original Gaussian draws."""
    state = trace.terminal
    for index in range(len(trace.draws) - 1, -1, -1):
        alpha_bar = trace.cumulative_alphas[index]
        beta = trace.betas[index]
        state = (state - beta.sqrt() * trace.draws[index]) / alpha_bar.sqrt()
    return state


def _validate_steps(steps: tuple[int, ...], config: MaskConfig) -> None:
    if (
        len(steps) != config.active_steps
        or len(set(steps)) != len(steps)
        or any(not 0 < step < config.horizon for step in steps)
    ):
        raise ValueError("Steps must be distinct and strictly inside (0, horizon).")


def logistic_mask(
    shape: tuple[int, ...], steps: tuple[int, ...], config: MaskConfig
) -> np.ndarray:
    """Generate the notebook's normalized logistic-map prefix as uint8."""
    _validate_steps(steps, config)
    count = int(np.prod(shape))
    if count < 1:
        raise ValueError("A mask requires at least one element.")
    iterations = count * config.extend_factor
    sequence = np.empty(iterations, dtype=np.float64)
    combined = np.zeros(count, dtype=np.float32)
    for step in steps:
        value = step / config.horizon
        for index in range(iterations):
            value = config.logistic_rate * value * (1 - value)
            sequence[index] = value
        low, high = sequence.min(), sequence.max()
        if high == low:
            raise ValueError(f"Degenerate logistic orbit at step {step}.")
        combined += (sequence[:count] - low) / (high - low)
    mask = np.floor(255 * combined).astype(np.int64) % 256
    return mask.astype(np.uint8).reshape(shape)


def unmask_bytes(
    masked_bytes: np.ndarray, steps: tuple[int, ...], config: MaskConfig
) -> np.ndarray:
    if masked_bytes.dtype != np.uint8:
        raise ValueError("masked_bytes must be uint8.")
    mask = logistic_mask(masked_bytes.shape, steps, config)
    return ((masked_bytes.astype(np.int16) - mask) % 256).astype(np.uint8)


def mask_latent(
    byte_coordinate_latent: Tensor, *, seed: int, config: MaskConfig
) -> MaskedLatent:
    """Add noise, clip, convert to bytes, and apply the logistic mask.

    The argument can hold raw notebook latent values or affine byte coordinates.
    Random seeds are experiment controls and ease reproduction.
    """
    steps = tuple(Random(seed).sample(range(1, config.horizon), config.active_steps))
    state = byte_coordinate_latent.detach().to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(state).all():
        raise ValueError("Latent values must be finite.")
    generator = torch.Generator().manual_seed(seed + 1)
    noise_sum = torch.zeros_like(state)
    clip_events = 0
    for step in sorted(steps):
        scale = config.noise_level * step / config.horizon
        noise = torch.randn(state.shape, dtype=state.dtype, generator=generator) * scale * 255
        state = state + noise
        clip_events += int(((state < 0) | (state > 255)).count_nonzero())
        state = state.clamp(0, 255)
        noise_sum += noise
    quantized = state.to(torch.uint8).numpy()
    mask = logistic_mask(quantized.shape, steps, config)
    masked = ((quantized.astype(np.int16) + mask) % 256).astype(np.uint8)
    return MaskedLatent(masked, quantized, steps, noise_sum, clip_events)


def to_byte_coordinates(latent: Tensor, bound: float) -> Tensor:
    if not isfinite(bound) or bound <= 0:
        raise ValueError("bound must be finite and positive.")
    return (latent / bound + 1) * (255.0 / 2)


def restore_scaled_latent(
    quantized: np.ndarray, noise_sum: Tensor, bound: float
) -> Tensor:
    """Undo additive noise and rescale. Clipping and quantization leave error."""
    if not isfinite(bound) or bound <= 0:
        raise ValueError("bound must be finite and positive.")
    if quantized.dtype != np.uint8 or quantized.shape != noise_sum.shape:
        raise ValueError("Recovered bytes and noise must have matching shapes.")
    values = torch.from_numpy(quantized).to(noise_sum.device, torch.float32)
    return ((values - noise_sum) * (2.0 / 255) - 1) * bound
