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

# 5.6 The Laplace Approximation

The **Laplace approximation** finds the peak of the posterior and fits a Gaussian there, using the curvature of the log posterior at that point.

Say you had to describe a mountain in one simple sketch. You could mark where the summit is, measure how quickly the ground falls away around it, and draw a bell shape that's just as sharp. Near the summit, it would be a good match. But if one side is a cliff and the other is a gentle slope, your sketch won't show it. The Laplace approximation is a sketch like that.

## Building it from the peak

Expand the log joint around its peak $\hat{\boldsymbol{\theta}}$ to second order. At the peak the gradient is zero, so the first-order term disappears.

$$
\log p(\mathcal{D}, \boldsymbol{\theta}) \approx \log p(\mathcal{D}, \hat{\boldsymbol{\theta}}) - \frac{1}{2}(\boldsymbol{\theta} - \hat{\boldsymbol{\theta}})^\top\mathbf{H}\,(\boldsymbol{\theta} - \hat{\boldsymbol{\theta}}), \qquad \mathbf{H} = -\nabla^2\log p(\mathcal{D}, \boldsymbol{\theta})\Big\rvert_{\hat{\boldsymbol{\theta}}}
$$

**If a log density is quadratic, it's a Gaussian. So the approximate posterior is a Gaussian whose mean is the peak and whose covariance is the inverse of the Hessian $\mathbf{H}$.**

$$
q(\boldsymbol{\theta}) = \mathcal{N}\big(\boldsymbol{\theta} \mid \hat{\boldsymbol{\theta}},\ \mathbf{H}^{-1}\big), \qquad \log p(\mathcal{D}) \approx \log p(\mathcal{D}, \hat{\boldsymbol{\theta}}) + \frac{D}{2}\log(2\pi) - \frac{1}{2}\log\lvert\mathbf{H}\rvert
$$

All it takes is one optimization, to find the MAP estimate, and one Hessian. The big advantage is that you can add it afterward to a network that's already been trained. You don't touch the training at all. Take the trained weights as the peak, and compute the Hessian there.

## How is it different from variational inference?

**The Laplace approximation is local. It only uses what's happening at the peak. Variational inference is global. It matches expectations over the whole distribution.** Even if both give you a Gaussian, it may not be the same one. When the posterior is skewed, the peak isn't at the center of the probability, and Laplace puts its Gaussian on the peak anyway. The Gaussian from variational inference shifts toward where most of the probability is as it maximizes the ELBO.

If we give [logistic regression](reparameterization.md) only 15 data points, the posterior is visibly skewed. We'll compare three methods: Laplace, VI with a full-covariance Gaussian, and 200,000 samples from [random walk Metropolis](../ch3/metropolis-hastings.md) as the reference. (The code uses `common.py` from Section 5.4.1.)

```{code-cell} python
import numpy as np, time
from scipy.optimize import minimize
from common import make_logistic_data, log_joint, grad_log_joint, Adam

def laplace(X, y, prior_var=4.0):
    """Laplace approximation: find the peak (MAP), and use the inverse of the negative Hessian there as the covariance."""
    res = minimize(lambda w: -log_joint(w[None], X, y)[0], np.zeros(2), jac=lambda w: -grad_log_joint(w[None], X, y)[0])
    p = 1 / (1 + np.exp(-(X @ res.x)))
    H = (X * (p * (1 - p))[:, None]).T @ X + np.eye(2) / prior_var
    return res.x, np.linalg.inv(H)

def full_cov_vi(X, y, n_steps=3000, n_samples=10, lr=0.03, seed=0):
    """VI with a full-covariance Gaussian: w = mu + L eps, with L lower triangular."""
    rng = np.random.default_rng(seed); mu = np.zeros(2); L = np.eye(2)
    opt = Adam(lr)
    for _ in range(n_steps):
        eps = rng.standard_normal((n_samples, 2)); W = mu + eps @ L.T
        G = grad_log_joint(W, X, y)
        g_mu = G.mean(0)
        g_L = np.tril(G.T @ eps / n_samples) + np.diag(1 / np.diag(L))       # gradient of the entropy log|L|
        step = opt.step(np.concatenate([g_mu, g_L.ravel()]))
        mu = mu + step[:2]; L = np.tril(L + step[2:].reshape(2, 2))
    return mu, L @ L.T

def random_walk_metropolis(X, y, n_samples=200000, step=0.9, seed=0):
    """MCMC samples to use as the reference."""
    rng = np.random.default_rng(seed); w = np.zeros(2); lp = log_joint(w[None], X, y)[0]
    out = np.empty((n_samples, 2))
    for t in range(n_samples):
        w_new = w + step * rng.standard_normal(2); lp_new = log_joint(w_new[None], X, y)[0]
        if np.log(rng.uniform()) < lp_new - lp: w, lp = w_new, lp_new
        out[t] = w
    return out[5000:]
```

```{code-cell} python
X, y = make_logistic_data(N=15, seed=5)                      # little data, so the posterior is skewed

t0 = time.perf_counter(); S = random_walk_metropolis(X, y); t_mc = time.perf_counter() - t0
t0 = time.perf_counter(); m_la, C_la = laplace(X, y); t_la = time.perf_counter() - t0
t0 = time.perf_counter(); m_vi, C_vi = full_cov_vi(X, y); t_vi = time.perf_counter() - t0

def show(name, m, C, t):
    print(f"{name:8s}: mean = ({m[0]:.2f}, {m[1]:.2f}), std = ({np.sqrt(C[0, 0]):.2f}, {np.sqrt(C[1, 1]):.2f}), "
          f"corr = {C[0, 1] / np.sqrt(C[0, 0] * C[1, 1]):+.2f}, time = {t:.2f} s")
show("MCMC", S.mean(0), np.cov(S.T), t_mc)
show("Laplace", m_la, C_la, t_la)
show("VI", m_vi, C_vi, t_vi)
skew = np.mean(((S[:, 0] - S[:, 0].mean()) / S[:, 0].std()) ** 3)
print(f"skewness of w_1 in MCMC samples = {skew:.2f} (a Gaussian has 0)")
```

**The mean from VI, $(3.25, -0.26)$, is almost the same as MCMC's, $(3.23, -0.25)$. The Laplace approximation gives $(2.84, -0.22)$, so its first weight is about 0.4 too small.** The MCMC samples have a skewness of 0.38, which means the posterior has a longer tail toward large values. The peak is on the other side from the tail, so it's smaller than the mean. The standard deviations are similar for all three, though Laplace's are a bit smaller. As for speed, Laplace is the fastest and MCMC is the slowest. (The times will vary from one computer to another.)

```{figure} ../figures/fig5_6a_laplace_vi_mcmc.png
:alt: Posterior of two weights with a long tail to the right. The Laplace ellipse is centered on the peak, and the VI ellipse is shifted toward the tail, close to the exact posterior mean
:width: 80%
```

:::{note}
VI did well here because we used a full covariance and the posterior has a single peak. With mean field, or with a posterior that's more strongly curved, its error would be larger.
:::

## Which method should you use?

**If accuracy matters most and the model is small, start with MCMC. If the data and the model are large, start with variational inference. If you want to add uncertainty to a model that's already trained, start with the Laplace approximation.**

| Method | What you get | Cost | Strength | Weakness |
| --- | --- | --- | --- | --- |
| Laplace approximation | A Gaussian around the peak | One optimization and a Hessian | Simple, and you can add it after training | Misses skew and extra peaks. In a large model, the Hessian has to be approximated too |
| [Variational inference](what-is-vi.md) | The family member with the smallest reverse KL | Stochastic optimization | Scales with minibatches, and the ELBO shows your progress | Variances tend to be too small, and you're limited by the family |
| [MCMC](../ch3/mcmc.md) | Samples from the exact posterior | Long chains | Exact if you run it long enough | Slow, and it's hard to tell if it has converged |

They can also work together. You might start MCMC from a variational solution, or use MCMC to check how far off a variational approximation is. All three come back in [Chapter 7](../ch7/index.md) for Bayesian neural networks, along with ways to make them work on millions of weights.

Before that, we'll take the Gaussian processes from Chapter 4 and put them to work on a practical problem: deciding which experiment to run next. That's [Bayesian optimization](../ch6/index.md), in Chapter 6.
