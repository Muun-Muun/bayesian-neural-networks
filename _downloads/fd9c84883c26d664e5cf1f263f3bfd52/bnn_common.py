"""Shared functions for Chapter 7: regression data, a small MLP, the prior, and MAP training."""
import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)

SIGMA_Y = 0.15   # standard deviation of the observation noise
SIGMA_W = 2.0    # scale of the prior on the weights
SIGMA_B = 1.0    # standard deviation of the prior on the biases


def true_fn(x):
    return 0.5 * x + np.sin(2 * x)


def make_data(n=40, seed=0):
    """1D regression data with a gap in the middle (-1 < x < 1)."""
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.uniform(-3, -1, n // 2), rng.uniform(1, 3, n // 2)])
    y = true_fn(x) + SIGMA_Y * rng.normal(size=n)
    return torch.tensor(x)[:, None], torch.tensor(y)[:, None]


def make_mlp(hidden=50, seed=0):
    """A small MLP with two hidden layers (tanh)."""
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(1, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, 1),
    )


def prior_stds(net, sigma_w=SIGMA_W, sigma_b=SIGMA_B):
    """Prior standard deviation of each parameter: sigma_w / sqrt(fan_in) for weights, sigma_b for biases."""
    stds = []
    for p in net.parameters():
        stds.append(sigma_w / np.sqrt(p.shape[1]) if p.ndim == 2 else sigma_b)
    return stds


def neg_log_joint(net, x, y):
    """-log p(D | theta) - log p(theta), up to a constant."""
    nll = ((net(x) - y) ** 2).sum() / (2 * SIGMA_Y ** 2)
    nlp = sum((p ** 2).sum() / (2 * s ** 2) for p, s in zip(net.parameters(), prior_stds(net)))
    return nll + nlp


def train_map(net, x, y, steps=5000, lr=1e-2):
    """MAP estimate: minimize the negative log joint with Adam."""
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        opt.zero_grad()
        loss = neg_log_joint(net, x, y)
        loss.backward()
        opt.step()
        sched.step()
    return net


XS = torch.linspace(-6, 6, 241)[:, None]   # grid for plotting predictions
PROBE = [0.0, 2.0, 5.0]                    # in the gap, where there's data, and outside


def report(name, mean, std):
    """Print the predictive mean and standard deviation at the three probe points."""
    idx = [int(torch.argmin((XS[:, 0] - p).abs())) for p in PROBE]
    txt = "  ".join(f"x={p:+.0f}: {float(mean[i]):+.2f} +- {float(std[i]):.2f}" for p, i in zip(PROBE, idx))
    print(f"{name:<22s} {txt}")
