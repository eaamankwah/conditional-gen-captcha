"""
generate_captcha.py
--------------------
Standout: Multi-Digit CAPTCHA generator.

Takes a digit string (e.g. "0472") and produces a single composite CAPTCHA
image by generating one handwritten digit per character with a trained
conditional generative model, then stitching them together side by side
with small random jitter/rotation so the result looks like a real CAPTCHA
rather than a clean, evenly-spaced strip of digits.

Usage (run from the `starter/` directory so relative imports resolve):

    python generate_captcha.py --digits 0472 --model diffusion
    python generate_captcha.py --digits 1337 --model cgan --out my_captcha.png

Requires trained checkpoints in ../checkpoints/ (produced by
01_cGAN_training.ipynb and 02_diffusion_training.ipynb).
"""

import argparse
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from model.cgan import Generator
from model.diffusion import ConditionalUNet
from training.train_diffusion import sample_images
from utils.checkpoint import load_checkpoint


def get_device():
    return (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )


@torch.no_grad()
def generate_digit_images_cgan(generator, digits, z_dim, device):
    labels = torch.tensor(digits, dtype=torch.long, device=device)
    z = torch.randn(len(digits), z_dim, device=device)
    imgs = generator(z, labels)
    return imgs.cpu()


@torch.no_grad()
def generate_digit_images_diffusion(model, digits, device, timesteps=200):
    labels = torch.tensor(digits, dtype=torch.long, device=device)
    imgs, _ = sample_images(
        model, device, num_samples=len(digits), num_classes=10,
        timesteps=timesteps, class_labels=labels,
    )
    return imgs.cpu()


def to_uint8_image(tensor_img):
    """Converts a single [-1, 1] normalized (1, H, W) tensor to a uint8 PIL image."""
    img = ((tensor_img.squeeze(0).numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(img, mode="L")


def jitter_digit(pil_img, max_rotation=12, max_shift=2):
    """Applies a small random rotation/translation so digits look hand-placed."""
    angle = random.uniform(-max_rotation, max_rotation)
    rotated = pil_img.rotate(angle, resample=Image.BICUBIC, fillcolor=0)
    dx, dy = random.randint(-max_shift, max_shift), random.randint(-max_shift, max_shift)
    shifted = Image.new("L", pil_img.size, color=0)
    shifted.paste(rotated, (dx, dy))
    return shifted


def compose_captcha(digit_images, spacing=4, padding=10, jitter=True):
    """Stitches a list of PIL digit images into one horizontal CAPTCHA strip."""
    if jitter:
        digit_images = [jitter_digit(im) for im in digit_images]

    w, h = digit_images[0].size
    total_w = len(digit_images) * w + (len(digit_images) - 1) * spacing + 2 * padding
    total_h = h + 2 * padding

    canvas = Image.new("L", (total_w, total_h), color=0)
    x = padding
    for im in digit_images:
        canvas.paste(im, (x, padding))
        x += w + spacing
    return canvas


def generate_captcha(digit_string, model_type="diffusion", device=None,
                      checkpoint_dir="../checkpoints", timesteps=200):
    if device is None:
        device = get_device()

    digits = [int(c) for c in digit_string if c.isdigit()]
    if not digits:
        raise ValueError("digit_string must contain at least one digit, e.g. '0472'")

    if model_type == "cgan":
        z_dim = 100
        generator = Generator(z_dim=z_dim, num_classes=10, img_shape=(1, 28, 28)).to(device)
        load_checkpoint(generator, path=f"{checkpoint_dir}/cgan_generator_epochfinal.pt",
                         map_location=device)
        generator.eval()
        imgs = generate_digit_images_cgan(generator, digits, z_dim, device)
    elif model_type == "diffusion":
        model = ConditionalUNet(num_classes=10).to(device)
        load_checkpoint(model, path=f"{checkpoint_dir}/diffusion_unet_epochfinal.pt",
                         map_location=device)
        model.eval()
        imgs = generate_digit_images_diffusion(model, digits, device, timesteps=timesteps)
    else:
        raise ValueError("model_type must be 'cgan' or 'diffusion'")

    pil_digits = [to_uint8_image(imgs[i]) for i in range(imgs.size(0))]
    return compose_captcha(pil_digits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a composite multi-digit CAPTCHA image.")
    parser.add_argument("--digits", type=str, required=True, help="Digit string, e.g. 0472")
    parser.add_argument("--model", type=str, default="diffusion", choices=["cgan", "diffusion"],
                         help="Which trained model to use for each digit (default: diffusion)")
    parser.add_argument("--checkpoint-dir", type=str, default="../checkpoints")
    parser.add_argument("--timesteps", type=int, default=200)
    parser.add_argument("--out", type=str, default="captcha_output.png")
    args = parser.parse_args()

    captcha_img = generate_captcha(
        args.digits, model_type=args.model,
        checkpoint_dir=args.checkpoint_dir, timesteps=args.timesteps,
    )
    captcha_img.save(args.out)
    print(f"Saved composite CAPTCHA for '{args.digits}' (model={args.model}) to {args.out}")
