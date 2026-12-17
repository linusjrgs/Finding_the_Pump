"""The two networks: a convolutional autoencoder and a metric-learning embedder."""
import torch.nn as nn


class Autoencoder(nn.Module):
    """Trained on normal wafers only. Input (B, 2, 64, 64), output logits for the bad-die map."""

    def __init__(self, latent=64):
        super().__init__()
        self.enc = nn.Sequential(                                      # 64 -> 32 -> 16 -> 8
            nn.Conv2d(2, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(128 * 8 * 8, latent),
        )
        self.dec = nn.Sequential(                                      # 8 -> 16 -> 32 -> 64
            nn.Linear(latent, 128 * 8 * 8), nn.ReLU(), nn.Unflatten(1, (128, 8, 8)),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),
        )

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z


class Embedder(nn.Module):
    """Maps a wafer to a point on the unit sphere; wafers with the same pattern land close together."""

    def __init__(self, in_ch=2, dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Flatten(), nn.Linear(128 * 8 * 8, dim),
        )

    def forward(self, x):
        return nn.functional.normalize(self.net(x), dim=1)
