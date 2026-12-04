"""Run and record the image and latent experiment controls."""

from collections.abc import Callable
from pathlib import Path
import json
import math

import numpy as np
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity
from torch import Tensor, uint8

from .transforms import (
    MaskConfig,
    forward_known_noise,
    invert_known_noise,
    mask_latent,
    restore_scaled_latent,
    to_byte_coordinates,
    unmask_bytes,
)


def _image_scores(original: Tensor, restored: Tensor) -> dict:
    original = original.detach().cpu().numpy()
    restored = restored.detach().cpu().numpy()
    mse = float(np.mean((original - restored) ** 2, dtype=np.float64))
    ssim = [
        structural_similarity(
            np.moveaxis(reference, 0, -1),
            np.moveaxis(reconstruction, 0, -1),
            data_range=1.0,
            channel_axis=-1,
        )
        for reference, reconstruction in zip(original, restored)
    ]
    return {
        "mse": mse,
        "psnr_db_from_pooled_mse": -10 * math.log10(mse) if mse else None,
        "mean_image_ssim": float(np.mean(ssim)),
    }


def _byte_scores(reference: np.ndarray, masked: np.ndarray) -> dict:
    counts = np.bincount(masked.ravel(), minlength=256)
    probabilities = counts[counts > 0] / masked.size
    difference = np.abs(reference.astype(np.int16) - masked.astype(np.int16))
    a, b = reference.ravel(), masked.ravel()
    correlation = float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else None
    return {
        "pooled_masked_entropy_bits_per_byte": float(
            -np.sum(probabilities * np.log2(probabilities))
        ),
        "reference_to_mask_npcr_percent": float(100 * np.mean(difference != 0)),
        "reference_to_mask_uaci_percent": float(100 * np.mean(difference) / 255),
        "reference_to_mask_pearson": correlation,
    }


def _write_grid(columns: dict[str, Tensor], path: Path) -> None:
    first = next(iter(columns.values()))
    rows = min(len(first), 8)
    side = 115 if first.shape[-1] <= 32 else 148
    gap = 9
    stride = side + 2 * gap
    canvas = Image.new("RGB", (stride * len(columns), 28 + rows * stride), "white")
    draw = ImageDraw.Draw(canvas)
    for col, (label, batch) in enumerate(columns.items()):
        draw.text((col * stride + gap, 9), label, fill="#16202a")
        for row, image in enumerate(batch[:rows].detach().cpu()):
            array = image.clamp(0, 1).mul(255).round().byte().numpy()
            panel = Image.fromarray(array[0] if array.shape[0] == 1 else array.transpose(1, 2, 0))
            resampling = Image.Resampling.NEAREST if panel.width <= 32 else Image.Resampling.LANCZOS
            panel = panel.resize((side, side), resampling)
            canvas.paste(panel, (col * stride + gap, 26 + row * stride))
    canvas.save(path)


def run_experiment(
    images: Tensor,
    latent: Tensor,
    decode: Callable[[Tensor], Tensor],
    *,
    output: Path,
    seed: int,
    config: MaskConfig,
    scaled_bound: float | None,
    metadata: dict,
) -> dict:
    direct = decode(latent)
    trace = forward_known_noise(latent, seed=seed)
    recovered = invert_known_noise(trace)
    after_float = decode(recovered)

    report = {
        **metadata,
        "seed": seed,
        "samples": len(images),
        "latent_shape": list(latent.shape),
        "input_float_bytes": images.numel() * images.element_size(),
        "latent_float_bytes": latent.numel() * latent.element_size(),
        "direct_vs_input": _image_scores(images, direct),
        "known_noise_vs_input": _image_scores(images, after_float),
        "known_noise_vs_direct": _image_scores(direct, after_float),
        "float_latent_max_abs_error": float((latent - recovered).abs().max()),
        "float_noise_draw_bytes": sum(x.numel() * x.element_size() for x in trace.draws),
    }
    columns = {"Input": images, "Direct VAE": direct, "Known noise": after_float}
    if scaled_bound is None:
        # The original byte experiment starts from a selected noised latent.
        byte_input = trace.terminal
        reference = byte_input.detach().cpu().numpy().astype(np.uint8)
        report["byte_profile"] = "notebook_raw_terminal_latent"
    else:
        byte_input = to_byte_coordinates(latent, scaled_bound)
        reference = byte_input.clamp(0, 255).to(dtype=uint8).cpu().numpy()
        report["byte_profile"] = "scaled_signed_latent"
        report["scaled_latent_bound"] = scaled_bound

    result = mask_latent(byte_input, seed=seed, config=config)
    plain_bytes = unmask_bytes(result.masked_bytes, result.steps, config)
    round_trip = bool(np.array_equal(plain_bytes, result.quantized_bytes))
    if not round_trip:
        raise RuntimeError("Byte unmasking failed to reproduce the mask input.")
    report["byte_mask"] = {
        **_byte_scores(reference, result.masked_bytes),
        "byte_round_trip_exact": round_trip,
        "masked_array_bytes": result.masked_bytes.nbytes,
        "clip_events": result.clip_events,
        "step_horizon": config.horizon,
        "selected_steps": list(result.steps),
        "noise_level": config.noise_level,
    }

    if scaled_bound is not None:
        estimate = restore_scaled_latent(plain_bytes, result.noise_sum, scaled_bound)
        after_bytes = decode(estimate.to(latent.device))
        columns["Byte path"] = after_bytes
        report["scaled_bytes_vs_input"] = _image_scores(images, after_bytes)
        report["scaled_bytes_vs_direct"] = _image_scores(direct, after_bytes)
        report["scaled_latent_max_abs_error"] = float(
            (latent - estimate.to(latent.device)).abs().max()
        )
        report["additive_noise_sum_bytes"] = (
            result.noise_sum.numel() * result.noise_sum.element_size()
        )

    output.mkdir(parents=True, exist_ok=True)
    _write_grid(columns, output / "reconstructions.png")
    (output / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report
