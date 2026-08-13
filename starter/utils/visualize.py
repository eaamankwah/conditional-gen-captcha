"""
visualize.py
------------
Utility functions for displaying batches of images.
"""

import matplotlib.pyplot as plt
import torch

def show_batch(images, labels, n=16):
    """
    Visualizes a batch of MNIST images with labels.
    """
    images = images[:n]
    labels = labels[:n]
    grid_size = int(n ** 0.5)
    
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(6,6))
    for i, ax in enumerate(axes.flatten()):
        ax.imshow(images[i].squeeze().cpu().numpy(), cmap="gray")
        ax.set_title(f"Label: {labels[i].item()}")
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def show_comparison_grid(image_rows, row_titles, row_colors=None, n_cols=10, title=None):
    """
    Displays a stacked grid comparing several sources of images side by
    side (e.g. Real vs. cGAN vs. Diffusion), one row per source.

    Args:
        image_rows (list[Tensor]): list of tensors, each of shape
            (n_cols, C, H, W), one tensor per row.
        row_titles (list[str]): label for each row.
        row_colors (list[str] or None): matplotlib color for each row label.
        n_cols (int): number of columns (classes/samples) to display.
        title (str or None): overall figure title.
    """
    n_rows = len(image_rows)
    if row_colors is None:
        row_colors = ["black"] * n_rows

    fig, axs = plt.subplots(n_rows, n_cols, figsize=(1.2 * n_cols, 1.3 * n_rows))
    if n_rows == 1:
        axs = axs[None, :]
    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold")

    for row_idx, row_imgs in enumerate(image_rows):
        for col_idx in range(n_cols):
            ax = axs[row_idx, col_idx]
            img = row_imgs[col_idx].detach().cpu().squeeze().numpy()
            ax.imshow(img, cmap="gray")
            ax.axis("off")
            if row_idx == 0:
                ax.set_title(f"Class {col_idx}", fontsize=8, pad=2)

    for idx, (row_title, color) in enumerate(zip(row_titles, row_colors)):
        fig.text(
            0.02,
            0.86 - idx * (0.8 / max(n_rows, 1)),
            row_title,
            fontsize=11,
            color=color,
            fontweight="bold",
            va="center",
        )

    plt.subplots_adjust(left=0.12, right=0.98, top=0.88, bottom=0.03, hspace=0.3)
    plt.show()


def plot_latent_interpolation(images, digit_label, n_steps):
    """
    Displays a horizontal strip of images showing a smooth latent-space
    walk between two noise vectors z1 -> z2, for a fixed class label
    (Standout: Latent Space Exploration).
    """
    fig, axes = plt.subplots(1, n_steps, figsize=(1.3 * n_steps, 1.6))
    for i, ax in enumerate(axes):
        ax.imshow(images[i].detach().cpu().squeeze().numpy(), cmap="gray")
        ax.axis("off")
    fig.suptitle(f"Latent Space Walk - Digit {digit_label}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.show()