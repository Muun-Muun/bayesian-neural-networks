---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 5.5 Large Datasets and Large Models

Two ideas let variational inference scale up. **Stochastic variational inference (SVI)** estimates the gradient of the ELBO from a small part of the data, called a minibatch. **Amortized VI** trains one neural network to do what would otherwise be a separate optimization for every data point.

Suppose you want to know whether the thousand students at a school like the lunches. You don't have to ask all thousand every time. Ask twenty a day, and your average will still be right on average. That's a minibatch. Now suppose every student needs advice. You could assign each one a counselor of their own. Or you could train one experienced counselor who can size up any student at a glance. That's amortization.

## What if you have millions of data points?

If the data points are independent, the log likelihood is a sum over them, so the ELBO is a sum as well.

$$
\mathcal{L}(\boldsymbol{\phi}) = \sum_{n=1}^{N}\mathbb{E}_{q_{\boldsymbol{\phi}}(\boldsymbol{\theta})}\big[\log p(\mathbf{x}_n \mid \boldsymbol{\theta})\big] - \mathrm{KL}\big(q_{\boldsymbol{\phi}}(\boldsymbol{\theta}) \,\Vert\, p(\boldsymbol{\theta})\big)
$$

**Estimate the sum from a minibatch $\mathcal{B}$ of size $B$ and multiply by $N/B$. You get unbiased estimates of the ELBO and its gradient.**

$$
\hat{\mathcal{L}}(\boldsymbol{\phi}) = \frac{N}{B}\sum_{n \in \mathcal{B}}\mathbb{E}_{q_{\boldsymbol{\phi}}(\boldsymbol{\theta})}\big[\log p(\mathbf{x}_n \mid \boldsymbol{\theta})\big] - \mathrm{KL}\big(q_{\boldsymbol{\phi}}(\boldsymbol{\theta}) \,\Vert\, p(\boldsymbol{\theta})\big)
$$

There are now two sources of randomness: which data you pick, and which samples you draw from $q$. Combine this with [reparameterization](reparameterization.md), and the procedure is exactly like training a neural network with SGD. The only difference is the loss, which is now the negative log likelihood plus a KL term.

```{code-cell} python
import numpy as np
from common import make_logistic_data, log_joint, grad_log_joint, Adam

def svi_logistic(X, y, batch_size, n_epochs=3, n_samples=1, lr=0.02, seed=0, prior_var=4.0):
    """Stochastic VI with minibatches: estimate the gradient of the likelihood term from a minibatch and multiply by N/B."""
    rng = np.random.default_rng(seed); N, D = X.shape
    params = np.zeros(2 * D); opt = Adam(lr); trace = []
    for epoch in range(n_epochs):
        perm = rng.permutation(N)
        for i in range(0, N, batch_size):
            idx = perm[i:i + batch_size]
            mu, sigma = params[:D], np.exp(params[D:]); eps = rng.standard_normal((n_samples, D))
            W = mu + sigma * eps
            p = 1 / (1 + np.exp(-(W @ X[idx].T)))
            G = (N / len(idx)) * ((y[idx] - p) @ X[idx]) - W / prior_var     # likelihood gradient times N/B
            g = np.concatenate([G.mean(0), (G * sigma * eps).mean(0) + 1.0])
            params = params + opt.step(g)
            trace.append((epoch + (i + len(idx)) / N, params.copy()))
    return params[:D], np.exp(params[D:]), trace

def amortized_vi(x, noise_var, n_steps=2000, lr=0.01, seed=0):
    """Model: z_n ~ N(0, 1), x_n ~ N(z_n, noise_var). Inference network (linear here): q(z_n | x_n) = N(a x_n + c, s^2).
    No separate optimization per data point. All the data shares (a, c, s)."""
    rng = np.random.default_rng(seed); params = np.zeros(3); opt = Adam(lr)
    for _ in range(n_steps):
        a, c, s = params[0], params[1], np.exp(params[2])
        xb = x[rng.choice(len(x), 32)]; eps = rng.standard_normal(32)
        z = a * xb + c + s * eps
        dz = -z + (xb - z) / noise_var                                       # d log p(x, z) / dz
        params = params + opt.step(np.array([(dz * xb).mean(), dz.mean(), (dz * s * eps).mean() + 1.0]))
    return params[0], params[1], np.exp(params[2])
```

Let's do logistic regression with 10,000 data points, and see how far we get in three passes over the data (3 epochs) with different minibatch sizes. For reference, we'll use the result of a long run on the full dataset.

```{code-cell} python
X, y = make_logistic_data(N=10000, seed=1)
# reference: a long run on the full dataset
mu_ref, sigma_ref, _ = svi_logistic(X, y, batch_size=10000, n_epochs=3000, n_samples=20, lr=0.02)
print(f"full-batch reference: mean = ({mu_ref[0]:.3f}, {mu_ref[1]:.3f}), std = ({sigma_ref[0]:.4f}, {sigma_ref[1]:.4f})")
for B in [10000, 100, 10]:
    mu, sigma, trace = svi_logistic(X, y, batch_size=B, n_epochs=3)
    err = [np.abs(p[:2] - mu_ref).max() for _, p in trace]
    print(f"batch size {B:5d}: {len(trace):4d} updates in 3 epochs, |mean error| = {err[-1]:.3f}")
```

**If every update uses all the data, three passes give you just 3 updates, and you've barely moved (an error of 2.0). With minibatches of 100, the same amount of computation gives you 300 updates, and the error is down to 0.06.** Go down to minibatches of 10 and you get 3,000 updates, but the error is actually larger, 0.14. The gradient estimates are noisier, so the parameters keep bouncing around the best point. To settle down, you'd need to lower the learning rate as you go.

```{figure} ../figures/fig5_5a_svi.png
:alt: Error of the posterior mean over three epochs. The full batch barely moves. Batch size 10 drops fast and then bounces around a noise floor. Batch size 100 falls steadily and ends lowest
:width: 90%
```

## What if every data point has its own hidden variable?

In some models, such as a mixture model, every data point $\mathbf{x}_n$ comes with a hidden variable $\mathbf{z}_n$. Then every data point needs its own set of variational parameters for $q(\mathbf{z}_n)$. With a million data points, that's a million sets, and when a new point arrives, you have to optimize all over again for it.

**Amortized VI trains a single inference network that takes a data point $\mathbf{x}_n$ and outputs its variational parameters.**

$$
q_{\boldsymbol{\phi}}(\mathbf{z}_n \mid \mathbf{x}_n) = \mathcal{N}\big(\mathbf{z}_n \mid \boldsymbol{\mu}_{\boldsymbol{\phi}}(\mathbf{x}_n),\ \mathrm{diag}(\boldsymbol{\sigma}^2_{\boldsymbol{\phi}}(\mathbf{x}_n))\big)
$$

All the data points share the network's weights $\boldsymbol{\phi}$, so the number of parameters doesn't depend on how much data you have. For a new data point, one pass through the network gives you its posterior. You pay the cost of inference up front, during training, and spread it over all the data. That's what "amortized" means. The encoder of a variational autoencoder (VAE) is exactly this kind of network.

Let's test it on the simplest model where we know the answer. If $z_n \sim \mathcal{N}(0, 1)$ and $x_n \sim \mathcal{N}(z_n, \sigma^2)$, the exact posterior is $\mathcal{N}\big(x_n/(1 + \sigma^2),\ \sigma^2/(1 + \sigma^2)\big)$. Our inference "network" is just a linear function, $\mu(x) = ax + c$.

```{code-cell} python
rng = np.random.default_rng(0)
noise_var = 0.5
z_true = rng.standard_normal(2000); x = z_true + np.sqrt(noise_var) * rng.standard_normal(2000)
a, c, s = amortized_vi(x, noise_var)
print(f"learned : q(z | x) = N({a:.3f} x {c:+.3f}, {s:.3f}^2)")
print(f"exact   : p(z | x) = N({1 / (1 + noise_var):.3f} x +0.000, {np.sqrt(noise_var / (1 + noise_var)):.3f}^2)")
```

**We never optimized for any of the 2,000 data points individually, and still the learned slope of 0.658 and standard deviation of 0.574 are close to the exact values, 0.667 and 0.577.** Three parameters describe 2,000 posteriors.

### What amortization costs

If the inference network isn't flexible enough, the ELBO ends up lower than if you'd optimized for each data point separately. The difference is called the **amortization gap**. You can narrow it by using the network's output as a starting point and taking a few more optimization steps for each data point, which is called **semi-amortized inference**.

:::{note}
A Bayesian neural network doesn't need amortization. Its weights are shared by all the data, so minibatches are enough. Amortization is for models such as VAEs, where every data point has a hidden variable of its own.
:::

There's an even quicker way to get an approximate posterior, one you can add to a model that's already trained. Let's see [how it compares](laplace-approximation.md).
