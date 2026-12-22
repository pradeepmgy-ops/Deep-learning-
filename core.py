"""Shared model and scoring code used by train.py and app.py."""
import numpy as np
import torch
from torch import nn

FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

class AutoEncoder(nn.Module):
    """30 -> 16 -> 8 -> 16 -> 30. The narrow middle forces it to learn patterns."""
    def __init__(self, n=30):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, n))

    def forward(self, x):
        return self.decoder(self.encoder(x))

def errors(model, x):
    """Per-row mean squared reconstruction error = anomaly score."""
    model.eval()
    with torch.no_grad():
        t = torch.tensor(x, dtype=torch.float32)
        return ((model(t) - t) ** 2).mean(dim=1).numpy()

def scale(df, mean, std):
    return ((df[FEATURES].to_numpy(np.float64) - mean) / std).astype(np.float32)
