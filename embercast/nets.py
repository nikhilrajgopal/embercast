"""Small neural networks that read one day's maps and return a map of probabilities.

With kernel=1 each cell is judged on its own. With kernel=3 it is a CNN: every
layer lets a cell see one ring further out.
"""

import numpy as np
import torch
from torch import nn

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


class Net(nn.Module):
    def __init__(self, channels, kernel, width=48, layers=3, dropout=0.2):
        super().__init__()
        conv = lambda i, o: nn.Conv2d(i, o, kernel, padding=kernel // 2)
        self.first = conv(channels, width)
        self.middle = nn.ModuleList(conv(width, width) for _ in range(layers - 1))
        self.drop = nn.Dropout(dropout)
        self.last = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        h = torch.relu(self.first(x))
        for layer in self.middle:
            h = h + self.drop(torch.relu(layer(h)))
        return self.last(h)[:, 0]


class Scaler:
    """Mean 0 and spread 1, learned from the fitting days only. Missing becomes 0."""

    def fit(self, x, usable):
        rows = x[:, :, usable]
        self.mean = np.nanmean(rows, axis=(0, 2))[None, :, None, None]
        self.std = np.nanstd(rows, axis=(0, 2))[None, :, None, None] + 1e-6
        return self

    def __call__(self, x, usable):
        z = np.clip((x - self.mean) / self.std, -8, 8)
        return np.where(usable, np.nan_to_num(z), 0).astype("float32")


def stack(world, inputs, names, years):
    """(day, input, row, col)"""
    mask = np.isin(world.days.year, years)
    return np.stack([np.asarray(inputs[n][mask], dtype="float32") for n in names], axis=1)


def train(x, y, usable, kernel, epochs, seed=0, watch=None, batch=16):
    """Fit on (day, input, row, col) maps. `watch=(x, y)` also returns its loss after each epoch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net(x.shape[1], kernel).to(DEVICE)
    # Start at the base rate, so early steps aren't spent learning that fires are rare.
    rate = float(y[:, usable].mean())
    nn.init.constant_(net.last.bias, float(np.log(rate / (1 - rate))))
    optimiser = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    inside = torch.tensor(usable, device=DEVICE)
    xt, yt = torch.tensor(x, device=DEVICE), torch.tensor(y, device=DEVICE)
    losses = []
    for _ in range(epochs):
        net.train()
        for days in np.array_split(rng.permutation(len(x)), max(len(x) // batch, 1)):
            days = torch.tensor(days, device=DEVICE)
            loss = nn.functional.binary_cross_entropy_with_logits(net(xt[days])[:, inside], yt[days][:, inside])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        if watch is not None:
            p = np.clip(predict(net, watch[0], usable), 1e-6, 1 - 1e-6)
            t = watch[1][:, usable]
            losses.append(float(-(t * np.log(p) + (1 - t) * np.log(1 - p)).mean()))
    return net, losses


def predict(net, x, usable) -> np.ndarray:
    """(day, cell) probabilities, in the same order as features.target."""
    net.eval()
    with torch.no_grad():
        maps = [torch.sigmoid(net(torch.tensor(part, device=DEVICE))).cpu().numpy() for part in np.array_split(x, max(len(x) // 64, 1))]
    return np.concatenate(maps)[:, usable].astype("float64")
