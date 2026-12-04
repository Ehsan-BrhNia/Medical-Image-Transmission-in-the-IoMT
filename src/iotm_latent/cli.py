"""Command-line entry points for training and reproducing the experiments."""

import argparse
from math import isfinite
from pathlib import Path

from PIL import Image
import torch
from torchvision import transforms

from .experiment import run_experiment
from .mnist import load_mnist_vae, mnist, train_mnist
from .transforms import MaskConfig


def _positive_int(arg: str) -> int:
    value = int(arg)
    if value < 1:
        raise argparse.ArgumentTypeError("Enter a positive integer.")
    return value


def _positive_float(arg: str) -> float:
    value = float(arg)
    if not isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("Enter a finite positive number.")
    return value


def _experiment_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--noise-level", type=float)
    parser.add_argument("--active-steps", type=_positive_int, default=50)


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    common.add_argument("--seed", type=int, default=42)
    common.add_argument("--threads", type=_positive_int, default=4)
    data = argparse.ArgumentParser(add_help=False)
    data.add_argument("--data", type=Path, default=Path("data"))
    data.add_argument("--download", action="store_true")
    data.add_argument("--checkpoint", type=Path, default=Path("checkpoints/mnist_vae.pt"))

    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    train = subparsers.add_parser("train-mnist", parents=[common, data])
    train.add_argument("--epochs", type=_positive_int, default=6)
    train.add_argument("--batch-size", type=_positive_int, default=128)
    train.add_argument("--latent-dim", type=_positive_int, default=16)
    train.add_argument("--beta", type=_positive_float, default=1.0)
    train.add_argument("--learning-rate", type=_positive_float, default=0.001)
    demo = subparsers.add_parser("demo-mnist", parents=[common, data])
    _experiment_args(demo)
    demo.add_argument("--start-index", type=int, default=0)
    demo.add_argument("--examples", type=_positive_int, default=8)
    demo.add_argument("--latent-bound", type=_positive_float, default=6.0)
    image = subparsers.add_parser("demo-image", parents=[common])
    _experiment_args(image)
    image.add_argument("--image", type=Path, required=True)
    image.add_argument("--vae-model", default="CompVis/stable-diffusion-v1-4")
    image.add_argument("--vae-subfolder", default="vae", help="Use an empty string for a standalone VAE directory.")
    return parser


@torch.inference_mode()
def _demo_digits(args: argparse.Namespace, device: torch.device) -> None:
    model = load_mnist_vae(args.checkpoint, device)
    testing = mnist(args.data, train=False, download=args.download)
    end = args.start_index + args.examples
    if not 0 <= args.start_index < end <= len(testing):
        raise ValueError("The example range must be inside the MNIST test set.")
    indexes = list(range(args.start_index, end))
    samples = [testing[index] for index in indexes]
    images = torch.stack([image for image, _ in samples]).to(device)
    level = 0.02 if args.noise_level is None else args.noise_level
    run_experiment(
        images,
        model.encode(images),
        model.decode,
        output=args.output,
        seed=args.seed,
        config=MaskConfig(active_steps=args.active_steps, noise_level=level),
        scaled_bound=args.latent_bound,
        metadata={
            "model": "MNISTVAE",
            "split": "MNIST test",
            "test_indexes": indexes,
            "labels": [label for _, label in samples],
            "latent_representation": "posterior mean",
        },
    )


@torch.inference_mode()
def _demo_image(args: argparse.Namespace, device: torch.device) -> None:
    try:
        from diffusers import AutoencoderKL
    except ImportError as error:
        raise ValueError("Install the medical extra with pip install '.[medical]'.") from error

    model = AutoencoderKL.from_pretrained(
        args.vae_model,
        subfolder=args.vae_subfolder or None,
        torch_dtype=torch.float32,
    ).to(device).eval()
    image_transform = transforms.Compose([transforms.Resize((512, 512)), transforms.ToTensor()])
    with Image.open(args.image) as image:
        original = image_transform(image.convert("L").convert("RGB")).unsqueeze(0).to(device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    latent = model.encode(original).latent_dist.sample(generator=generator)

    def decode(value: torch.Tensor) -> torch.Tensor:
        decoded = model.decode(value).sample
        limits = (1, 2, 3)
        low = decoded.amin(dim=limits, keepdim=True)
        high = decoded.amax(dim=limits, keepdim=True)
        return (decoded - low) / (high - low).clamp_min(1e-12)

    level = 0.1 if args.noise_level is None else args.noise_level
    run_experiment(
        original,
        latent,
        decode,
        output=args.output,
        seed=args.seed,
        config=MaskConfig(active_steps=args.active_steps, noise_level=level),
        scaled_bound=None,
        metadata={
            "model": args.vae_model,
            "latent_representation": "sampled posterior",
            "decoder_normalization": "per-image min-max",
        },
    )


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    if not 0 <= args.seed <= 2**63 - 2:
        parser.error("seed must be between 0 and 2**63 - 2.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable.")
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    try:
        if args.command == "train-mnist":
            train_mnist(
                data=args.data,
                checkpoint=args.checkpoint,
                epochs=args.epochs,
                batch_size=args.batch_size,
                latent_dim=args.latent_dim,
                beta=args.beta,
                learning_rate=args.learning_rate,
                seed=args.seed,
                device=device,
                download=args.download,
            )
        else:
            demo = _demo_digits if args.command == "demo-mnist" else _demo_image
            demo(args, device)
            print(f"Saved {args.output / 'metrics.json'} and {args.output / 'reconstructions.png'}")
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
