"""
train_diffusion.py
------------------
Defines training loop and sampling utilities for the Conditional Diffusion Model.
"""

import math

import torch
import torch.nn.functional as F
from utils.checkpoint import save_checkpoint
from tqdm import tqdm


def linear_beta_schedule(timesteps):
    """Standard DDPM linear noise schedule (Ho et al., 2020)."""
    beta_start, beta_end = 1e-4, 0.02
    return torch.linspace(beta_start, beta_end, timesteps)


def cosine_beta_schedule(timesteps, s=0.008):
    """
    Cosine noise schedule (Nichol & Dhariwal, 2021 - 'Improved DDPM').

    Produces a smoother alpha_bar curve than the linear schedule, which
    tends to keep more signal for longer and can improve sample quality.
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 1e-4, 0.999)


def get_beta_schedule(schedule, timesteps):
    if schedule == "linear":
        return linear_beta_schedule(timesteps)
    elif schedule == "cosine":
        return cosine_beta_schedule(timesteps)
    else:
        raise ValueError(f"Unknown beta schedule: {schedule}")


@torch.no_grad()
def sample_images(
    model,
    device,
    num_samples=16,
    num_classes=10,
    img_size=(1, 28, 28),
    timesteps=200,
    class_labels=None,
    beta_schedule="linear",
):
    """Runs the reverse diffusion process (T -> 0) starting from pure noise."""
    betas = get_beta_schedule(beta_schedule, timesteps).to(device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, 0)

    imgs = torch.randn(num_samples, *img_size).to(device)

    if class_labels is None:
        labels = torch.tensor(
            [i % num_classes for i in range(num_samples)], device=device
        )
    else:
        labels = class_labels.to(device)

    for t in reversed(range(timesteps)):
        t_tensor = torch.full((num_samples,), t, device=device, dtype=torch.long)
        pred_noise = model(imgs, t_tensor, labels)
        alpha = alphas[t]
        alpha_bar = alphas_cumprod[t]

        # Reverse update: remove predicted noise, then add back a small
        # amount of fresh noise (except at the very last step, t == 0).
        noise = torch.randn_like(imgs) if t > 0 else torch.zeros_like(imgs)
        imgs = (1 / torch.sqrt(alpha)) * (
            imgs - ((1 - alpha) / torch.sqrt(1 - alpha_bar)) * pred_noise
        ) + torch.sqrt(betas[t]) * noise

    return imgs, labels


def train_diffusion(
    model,
    dataloader,
    device,
    num_classes,
    timesteps=200,
    epochs=20,
    lr=1e-4,
    beta_schedule="linear",
    checkpoint_name="diffusion_unet",
    checkpoint_dir="../checkpoints",
    checkpoint_every=5,
):
    """
    Trains the ConditionalUNet to predict the noise added at a random
    timestep t (forward diffusion, i.e. q-sampling), using MSE loss
    between predicted and actual noise.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    betas = get_beta_schedule(beta_schedule, timesteps).to(device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, 0)

    model.train()
    for epoch in range(epochs):
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs} [{beta_schedule}]")
        for imgs, labels in pbar:
            imgs, labels = imgs.to(device), labels.to(device)
            batch_size = imgs.size(0)

            # ------------------------------------------------------------
            # Forward diffusion (q-sample): pick a random timestep t per
            # image, then add the corresponding amount of Gaussian noise.
            # ------------------------------------------------------------
            t = torch.randint(0, timesteps, (batch_size,), device=device).long()
            noise = torch.randn_like(imgs)
            sqrt_alpha_bar = torch.sqrt(alphas_cumprod[t])[:, None, None, None]
            sqrt_one_minus_alpha_bar = torch.sqrt(1 - alphas_cumprod[t])[
                :, None, None, None
            ]
            noisy_imgs = sqrt_alpha_bar * imgs + sqrt_one_minus_alpha_bar * noise

            # ------------------------------------------------------------
            # Noise-prediction training step (MSE between predicted and
            # actual noise added at timestep t).
            # ------------------------------------------------------------
            pred_noise = model(noisy_imgs, t, labels)
            loss = F.mse_loss(pred_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            pbar.set_postfix(loss=loss.item())

        print(f"Epoch {epoch+1} completed. Loss: {loss.item():.4f}")

        if (epoch + 1) % checkpoint_every == 0:
            save_checkpoint(
                model, optimizer, epoch + 1, loss.item(),
                name=checkpoint_name, path=checkpoint_dir,
            )

    save_checkpoint(model, optimizer, epoch="final", loss=loss.item(),
                     name=checkpoint_name, path=checkpoint_dir)
    return model
