# 7.1 What Is a Bayesian Neural Network?

A **Bayesian neural network (BNN)** puts a prior on its weights, and makes predictions with the posterior it gets after seeing the data.

Imagine asking about tomorrow's weather. An ordinary neural network is like believing whatever a single forecaster tells you. A Bayesian neural network is like calling in many forecasters, all of whom have been right so far, and hearing them all out. If they agree, you can relax and trust them. If they don't, the honest answer is "I'm not sure about tomorrow." In this chapter, we'll write the weights as $\boldsymbol{\theta}$, the data as $\mathcal{D}$, and the posterior as $p(\boldsymbol{\theta} \mid \mathcal{D})$.

## What does an ordinary network miss?

Training a network $f(\mathbf{x}; \boldsymbol{\theta})$ usually means finding the one set of weights with the smallest loss. If you train with weight decay, then from a Bayesian point of view you're doing **maximum a posteriori (MAP)** estimation, and solving this.

$$
\hat{\boldsymbol{\theta}}_{\text{MAP}} = \arg\max_{\boldsymbol{\theta}} \; \bigl[ \log p(\mathcal{D} \mid \boldsymbol{\theta}) + \log p(\boldsymbol{\theta}) \bigr]
$$

The log of a Gaussian likelihood gives you the squared error, and the log of a Gaussian prior gives you the sum of the squared weights, which is weight decay. **A point estimate like this keeps a single peak of the posterior and throws away everything around it, including how many other weights explain the data about as well.** A neural network has far more parameters than data points. So there are countless sets of weights that fit the training data equally well and do completely different things where there's no data. A point estimate picks one of them and forgets the others ever existed.

## How does a BNN make predictions?

It takes the recipe from [Section 1.2](../ch1/bayesian-inference.md) and applies it to a neural network. From the prior $p(\boldsymbol{\theta})$ and the likelihood $p(\mathcal{D} \mid \boldsymbol{\theta})$, we get the posterior.

$$
p(\boldsymbol{\theta} \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid \boldsymbol{\theta}) \, p(\boldsymbol{\theta})}{p(\mathcal{D})}
$$

**To predict at a new input $\mathbf{x}_*$, you integrate over the weights, using the posterior.** This integral is called **Bayesian model averaging (BMA)**.

$$
p(y_* \mid \mathbf{x}_*, \mathcal{D}) = \int p(y_* \mid \mathbf{x}_*, \boldsymbol{\theta}) \, p(\boldsymbol{\theta} \mid \mathcal{D}) \, d\boldsymbol{\theta} \;\approx\; \frac{1}{S} \sum_{s=1}^{S} p(y_* \mid \mathbf{x}_*, \boldsymbol{\theta}^{(s)}), \qquad \boldsymbol{\theta}^{(s)} \sim p(\boldsymbol{\theta} \mid \mathcal{D})
$$

We can't compute the integral directly, so we average the predictions of $S$ samples of the weights. When you get down to it, the methods in this chapter differ in one thing: where those samples $\boldsymbol{\theta}^{(s)}$ come from.

## Two kinds of uncertainty

In regression, take the likelihood to be $p(y \mid \mathbf{x}, \boldsymbol{\theta}) = \mathcal{N}(y \mid f(\mathbf{x}; \boldsymbol{\theta}), \sigma_y^2)$. By the law of total variance, the predictive variance splits into two parts.

$$
\mathbb{V}[y_* \mid \mathbf{x}_*, \mathcal{D}] = \underbrace{\sigma_y^2}_{\text{aleatoric}} + \underbrace{\mathbb{V}_{p(\boldsymbol{\theta} \mid \mathcal{D})}\bigl[ f(\mathbf{x}_*; \boldsymbol{\theta}) \bigr]}_{\text{epistemic}}
$$

**Aleatoric uncertainty is the part that never goes away, such as measurement noise, no matter how much data you collect. Epistemic uncertainty is there because the model doesn't know yet, so it shrinks as you get more data.** A point estimate only has the first term. You need the second to be able to say "I don't know" where there's no data.

## Setting up the experiment: regression with a gap

Let's prepare the data and the network we'll use for most of this chapter. The true function is $y = 0.5x + \sin(2x)$, and we draw 40 inputs from $[-3, -1]$ and $[1, 3]$ only. There's no data in the gap $(-1, 1)$ or outside. The network is an MLP with two hidden layers of 50 tanh units each, which gives it 2,701 parameters. With 40 data points and 2,701 parameters, the data alone can't pin down the weights.

Save this block as {download}`bnn_common.py`. To run the code on the later pages, start with `from bnn_common import *`, then create `x`, `y`, and `net` as we do below.

```python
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
```

The prior is a Gaussian with mean 0, and we'll explain how to set its standard deviation in [Section 7.2](weight-priors.md). We'll compare the methods at three points: $x=0$ is in the gap, $x=2$ is where the data is, and $x=5$ is outside.

```python
x, y = make_data()
net = train_map(make_mlp(), x, y)

with torch.no_grad():
    mean = net(XS)[:, 0]
print("number of parameters:", sum(p.numel() for p in net.parameters()))
report("MAP (noise only)", mean, torch.full_like(mean, SIGMA_Y))
```

```text
number of parameters: 2701
MAP (noise only)       x=+0: +0.04 +- 0.15  x=+2: +0.23 +- 0.15  x=+5: +3.39 +- 0.15
```

For the MAP estimate, the predictive standard deviation is 0.15 everywhere, which is just the noise. That's the left side of the figure. The right side shows predictions from the posterior of the same model, sampled with Hamiltonian Monte Carlo (we'll get to that in [Section 7.3.5](hmc-and-sgld.md)). The light band is the mean plus or minus two standard deviations. On the right, each thin line is the function drawn by one set of weights from the posterior.

```{figure} ../figures/fig7_1a_map_vs_bnn.png
:alt: Left, the MAP prediction has a band of the same width everywhere. Right, the band of the Bayesian neural network is narrow at the data and widens in the gap and outside
:width: 95%
```

Where there's data, the two look almost the same. The difference is where there isn't any. Functions drawn from the posterior stay in a tight bundle over the data, then fan out in the gap and outside, and how far they spread is the uncertainty. At $x=0$, the Bayesian network has a predictive standard deviation of 1.01, about 7 times the 0.15 of the MAP estimate. At $x=2$, where there's data, it's 0.16, almost the same as MAP.

:::{note}
You can't get the posterior of a neural network from a formula, the way you can with a [conjugate prior](../ch1/conjugate-priors.md). The weights are inside a nonlinear function, so there's no conjugacy, and the marginal likelihood $p(\mathcal{D})$ is an integral over thousands of dimensions. That's why Bayesian neural networks always come with approximate inference.
:::

Before we approximate the posterior, there's one thing to decide: [which prior to put on the weights](weight-priors.md).
