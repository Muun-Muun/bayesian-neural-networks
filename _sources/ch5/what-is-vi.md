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

# 5.1 What Is Variational Inference?

**Variational inference (VI)** doesn't compute the posterior $p(\mathbf{z} \mid \mathbf{x})$ directly. It takes a set of simple distributions $q(\mathbf{z})$ and uses optimization to find the one closest to the posterior.

Imagine drawing a complicated coastline on a map. You can't trace every twist and turn, so you use the ellipse or the polygon that fits best. First you decide what kinds of shapes are allowed, then you pick the one closest to the real coast. In variational inference, the allowed set of distributions is called the **variational family**, and the $q$ you pick from it is the **variational distribution**.

## How do you measure closeness?

**We measure how different two distributions are with the KL divergence. Variational inference minimizes the KL divergence from $q$ to the posterior.**

$$
\mathrm{KL}\big(q(\mathbf{z}) \,\Vert\, p(\mathbf{z} \mid \mathbf{x})\big) = \mathbb{E}_{q(\mathbf{z})}\left[\log\frac{q(\mathbf{z})}{p(\mathbf{z} \mid \mathbf{x})}\right]
$$

It's never negative, and it's 0 only when the two distributions are the same. But it isn't a true distance, because swapping the two gives you a different value. We'll come back to that below.

There's a problem here. The formula contains the posterior, $p(\mathbf{z} \mid \mathbf{x}) = p(\mathbf{x}, \mathbf{z})/p(\mathbf{x})$, which is the very thing we don't know. We couldn't compute the posterior because we couldn't compute the evidence $p(\mathbf{x})$, so we can't compute this KL divergence either.

## The ELBO: how do you minimize something you can't compute?

Write the posterior as the joint divided by the evidence, and the KL divergence splits in two.

$$
\mathrm{KL}\big(q \,\Vert\, p(\mathbf{z} \mid \mathbf{x})\big) = \log p(\mathbf{x}) - \underbrace{\mathbb{E}_{q(\mathbf{z})}\big[\log p(\mathbf{x}, \mathbf{z}) - \log q(\mathbf{z})\big]}_{\mathcal{L}(q)}
$$

The first part, $\log p(\mathbf{x})$, doesn't depend on $q$. **So minimizing the KL divergence is the same as maximizing $\mathcal{L}(q)$, and for that, all you need is the joint distribution $p(\mathbf{x}, \mathbf{z})$.** Also, since the KL divergence is never negative, we get an inequality.

$$
\mathcal{L}(q) = \mathbb{E}_{q(\mathbf{z})}\big[\log p(\mathbf{x}, \mathbf{z})\big] + \mathbb{H}[q] \ \le\ \log p(\mathbf{x})
$$

$\mathcal{L}(q)$ is always at or below the log evidence, so it's called the **evidence lower bound (ELBO)**. Its two terms pull in opposite directions. The first pulls $q$ toward places where the joint probability is high. The second, the entropy $\mathbb{H}[q] = -\mathbb{E}_q[\log q]$, pushes $q$ to spread out. Without the entropy, $q$ would collapse onto a single point, the mode, and you'd be back to a MAP estimate.

You can also write the ELBO another way. This version says, "explain the data well, but don't stray too far from the prior."

$$
\mathcal{L}(q) = \mathbb{E}_{q(\mathbf{z})}\big[\log p(\mathbf{x} \mid \mathbf{z})\big] - \mathrm{KL}\big(q(\mathbf{z}) \,\Vert\, p(\mathbf{z})\big)
$$

:::{note}
The ELBO is useful for [model selection](../ch1/model-selection.md) too. When you can't compute the log evidence, you can compare ELBOs in its place, or maximize the ELBO with respect to the hyperparameters.
:::

## What if you swap the order?

Variational inference uses $\mathrm{KL}(q \Vert p)$, called the **reverse KL**. Swap the two and you get $\mathrm{KL}(p \Vert q)$, the **forward KL**.

- The reverse KL is an expectation under $q$. If $q$ puts probability where $p$ is close to 0, then $\log(q/p)$ blows up, so $q$ avoids any place $p$ doesn't cover. If there are several peaks, **it picks one and stays inside it**. This is called mode-seeking.
- The forward KL is an expectation under $p$. Now there's a heavy penalty if $q$ is missing from a place that $p$ covers, so $q$ **spreads out to cover every peak**. This is called mass-covering. If $q$ is Gaussian, the best choice simply matches the mean and variance of $p$.

Let's see both on a mixture with peaks at $\pm 2$, approximated by a single Gaussian. We've multiplied the target by 3 on purpose, to mimic not knowing the normalizing constant.

```{code-cell} python
import numpy as np
from scipy.optimize import minimize

def log_p_tilde(z):
    """Unnormalized target: a two-peak mixture multiplied by the constant Z = 3."""
    p = 0.5 * np.exp(-0.5 * (z + 2) ** 2 / 0.6**2) / (0.6 * np.sqrt(2 * np.pi)) \
      + 0.5 * np.exp(-0.5 * (z - 2) ** 2 / 0.6**2) / (0.6 * np.sqrt(2 * np.pi))
    return np.log(3.0 * p)

def log_gauss(z, m, s):
    return -0.5 * (z - m) ** 2 / s**2 - np.log(s) - 0.5 * np.log(2 * np.pi)

def elbo(m, s, grid):
    """ELBO = E_q[log p_tilde(z) - log q(z)], computed by integrating on a grid."""
    q = np.exp(log_gauss(grid, m, s)); dz = grid[1] - grid[0]
    return np.sum(q * (log_p_tilde(grid) - log_gauss(grid, m, s))) * dz

def fit_reverse_kl(m0, grid):
    """Minimizing KL(q || p) is the same as maximizing the ELBO."""
    res = minimize(lambda v: -elbo(v[0], np.exp(v[1]), grid), [m0, 0.0], method="Nelder-Mead")
    return res.x[0], np.exp(res.x[1]), -res.fun

def fit_forward_kl(grid):
    """Minimizing KL(p || q) means matching the mean and variance of p (moment matching)."""
    p = np.exp(log_p_tilde(grid)); p /= p.sum()
    m = np.sum(p * grid)
    return m, np.sqrt(np.sum(p * (grid - m) ** 2))
```

```{code-cell} python
grid = np.linspace(-12, 12, 4801)
log_Z = np.log(np.sum(np.exp(log_p_tilde(grid))) * (grid[1] - grid[0]))
print(f"true log Z = {log_Z:.4f}")

for m0 in [-1.0, 1.0]:
    m, s, L = fit_reverse_kl(m0, grid)
    print(f"reverse KL (start {m0:+.0f}): mean = {m:+.3f}, std = {s:.3f}, ELBO = {L:.4f}, log Z - ELBO = {log_Z - L:.4f}")
m, s = fit_forward_kl(grid)
print(f"forward KL (moment match): mean = {m:+.3f}, std = {s:.3f}, ELBO = {elbo(m, s, grid):.4f}")
```

**With the reverse KL, $q$ settles neatly into one peak, left or right depending on where it started. Its standard deviation is 0.605, and the real peak's is 0.6. With the forward KL, $q$ tries to cover both peaks and puts its mean in the middle, where there's almost no probability at all.** The ELBO is 0.407, which is 0.692 below the true value $\log 3 = 1.099$. That gap is the KL divergence. It's close to $\log 2 = 0.693$, because $q$ missed one of two equal peaks entirely.

```{figure} ../figures/fig5_1a_forward_reverse_kl.png
:alt: Left, minimizing the reverse KL puts q on one of the two peaks and ignores the other. Right, minimizing the forward KL gives a wide q centered between the peaks, where the target has almost no mass
:width: 95%
```

:::{note}
The forward KL needs an expectation under the posterior, so it's hard to optimize directly. A method called expectation propagation minimizes it piece by piece.
:::

## How is this different from MCMC?

**MCMC gets more accurate the longer it runs, but it's slow. Variational inference is fast, but its accuracy is limited by the family you picked.**

| | MCMC | Variational inference |
| --- | --- | --- |
| How it works | Sampling | Optimization |
| With more computation | Converges to the exact posterior | Stops at the best member of the family |
| Large datasets | Every step needs all the data (stochastic gradient methods are the exception) | Minibatches work naturally |
| Knowing when to stop | Needs [diagnostics](../ch3/convergence.md), and they're not easy | Done when the ELBO stops rising |
| Typical failures | Can't cross between peaks, mixes slowly | Variances too small, only one peak found |
| Bonus | None | A lower bound on the log evidence |

So a lot depends on which family you choose. [That's our next topic](variational-family.md).
