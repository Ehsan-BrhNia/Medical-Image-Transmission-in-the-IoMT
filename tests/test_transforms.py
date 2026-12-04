import unittest

import numpy as np
import torch

from iotm_latent.transforms import (
    MaskConfig,
    forward_known_noise,
    invert_known_noise,
    logistic_mask,
    mask_latent,
    restore_scaled_latent,
    to_byte_coordinates,
    unmask_bytes,
)
from iotm_latent.vae import MNISTVAE, vae_loss


class TransformTests(unittest.TestCase):
    def test_recorded_float_recurrence_and_inverse(self):
        latent = torch.linspace(-2, 2, 16).reshape(1, 16)
        trace = forward_known_noise(latent, seed=42)
        state = latent
        for index, noise in enumerate(trace.draws):
            alpha_bar = (1 - trace.betas[: index + 1]).prod()
            state = alpha_bar.sqrt() * state + trace.betas[index].sqrt() * noise
        torch.testing.assert_close(state, trace.terminal)
        torch.testing.assert_close(invert_known_noise(trace), latent, atol=1e-5, rtol=1e-5)

    def test_mask_matches_notebook_arithmetic_with_ordered_schedule(self):
        steps = (31, 5, 22)
        config = MaskConfig(horizon=32, active_steps=3, extend_factor=10)
        accumulation = np.zeros(16, dtype=np.float32)
        for step in steps:
            value = step / 32
            orbit = np.zeros(160)
            for i in range(160):
                value = 3.9 * value * (1 - value)
                orbit[i] = value
            sequence = (orbit - orbit.min()) / (orbit.max() - orbit.min())
            accumulation += sequence[:16]
        expected = (accumulation * 255).astype(np.uint8)
        np.testing.assert_array_equal(logistic_mask((16,), steps, config), expected)

    def test_bytes_round_trip_and_scaled_inverse_respects_quantization(self):
        latent = torch.linspace(-2, 2, 32).reshape(2, 16)
        bound = 6.0
        config = MaskConfig(noise_level=0.02)
        result = mask_latent(to_byte_coordinates(latent, bound), seed=42, config=config)
        self.assertEqual(result.clip_events, 0)
        recovered = unmask_bytes(result.masked_bytes, result.steps, config)
        np.testing.assert_array_equal(recovered, result.quantized_bytes)
        error = (latent - restore_scaled_latent(recovered, result.noise_sum, bound)).abs()
        self.assertLessEqual(float(error.max()), 2 * bound / 255 + 1e-5)

    def test_endpoint_that_gives_a_constant_orbit_is_rejected(self):
        config = MaskConfig(horizon=8, active_steps=2)
        with self.assertRaises(ValueError):
            logistic_mask((8,), (2, 8), config)

    def test_clipping_can_destroy_information_even_with_noise_available(self):
        latent = torch.tensor([[-10.0, 10.0]])
        config = MaskConfig(noise_level=0)
        result = mask_latent(to_byte_coordinates(latent, 6.0), seed=42, config=config)
        self.assertEqual(result.clip_events, 2)
        recovered = unmask_bytes(result.masked_bytes, result.steps, config)
        torch.testing.assert_close(
            restore_scaled_latent(recovered, result.noise_sum, 6.0),
            torch.tensor([[-6.0, 6.0]]),
        )

    def test_vae_forward_loss_and_backward(self):
        model = MNISTVAE(latent_dim=8)
        images = torch.rand(2, 1, 28, 28)
        logits, mean, log_variance = model(images)
        self.assertEqual(logits.shape, images.shape)
        self.assertEqual(mean.shape, (2, 8))
        loss = vae_loss(logits, images, mean, log_variance, beta=1.0)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(model.mean.weight.grad)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
