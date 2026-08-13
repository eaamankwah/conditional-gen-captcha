"""
metrics.py
----------
Helper functions to calculate evaluation metrics: Frechet Inception
Distance (FID) for realism/diversity, and downstream classifier accuracy
for measuring the practical utility of synthetic data.
"""

import torch
import torch.nn as nn
from tqdm import tqdm
from torchmetrics.image.fid import FrechetInceptionDistance


@torch.no_grad()
def compute_fid(real_imgs, fake_imgs, device="cuda", batch_size=128):
    """
    Computes the Frechet Inception Distance between a set of real images
    and a set of generated (fake) images, in batches to avoid OOM.

    Images are expected to be in [-1, 1] (1-channel), and are converted
    to 3-channel [0, 1] tensors internally, as required by the Inception
    network used by torchmetrics' FrechetInceptionDistance.

    Lower FID = more realistic / diverse generated samples.
    """
    fid = FrechetInceptionDistance(normalize=True).to(device)
    fid.reset()

    def batched_update(imgs, real_flag):
        for i in tqdm(range(0, imgs.size(0), batch_size),
                      desc=f"FID {'real' if real_flag else 'fake'}"):
            batch = imgs[i:i + batch_size].to(device, non_blocking=True)
            fid.update(batch, real=real_flag)
            if device == "cuda":
                torch.cuda.empty_cache()

    real_imgs_rgb = torch.clamp((real_imgs.repeat(1, 3, 1, 1) + 1) / 2, 0, 1)
    fake_imgs_rgb = torch.clamp((fake_imgs.repeat(1, 3, 1, 1) + 1) / 2, 0, 1)

    batched_update(real_imgs_rgb, real_flag=True)
    batched_update(fake_imgs_rgb, real_flag=False)

    return fid.compute().item()


class SimpleCNN(nn.Module):
    """A small CNN classifier used to test the utility of synthetic data."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(),
        )
        self.fc = nn.Sequential(
            nn.Linear(128 * 7 * 7, 128), nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


def train_classifier(model, loader, device, epochs=10, lr=1e-3):
    """Trains a classifier (e.g. SimpleCNN) on the given dataloader."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    model.train()

    for epoch in range(epochs):
        total_loss = 0.0
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs)
            loss = criterion(preds, labels)

            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}: loss = {total_loss / len(loader):.4f}")
    return model


@torch.no_grad()
def test_accuracy(model, loader, device):
    """Evaluates classification accuracy of `model` on `loader`."""
    correct, total = 0, 0
    model.eval()
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        preds = model(imgs)
        correct += (preds.argmax(1) == labels).sum().item()
        total += len(labels)
    return correct / total
