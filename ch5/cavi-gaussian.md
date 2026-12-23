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

# 5.3.1 Example: The Mean and Precision of a Gaussian

Let's use coordinate ascent on a Gaussian where we know neither the mean $\mu$ nor the precision $\tau$. For this model, we also have the exact posterior, so we can see just where the approximation is right and where it goes wrong.

Say you've bought a new scale, and to test it you weigh the same object ten times. You want to know two things: how heavy the object is (the mean), and how much the scale wobbles (the precision). The two are tied together. If the scale wobbles a lot, you're also less sure about the weight. Mean field cuts that tie. Let's see what happens.

## The model and the approximation

Here are the data and the priors. The precision $\tau$ is one over the variance.

$$
x_n \sim \mathcal{N}(\mu, \tau^{-1}), \qquad \mu \mid \tau \sim \mathcal{N}\big(\mu_0, (\kappa_0\tau)^{-1}\big), \qquad \tau \sim \mathrm{Gamma}(a_0, b_0)
$$

This prior is [conjugate](../ch1/conjugate-priors.md), so the exact posterior is a normal-gamma distribution. **For the approximation, we assume the two are independent, $q(\mu, \tau) = q(\mu)\,q(\tau)$.** In the exact posterior, the variance of $\mu$ depends on $\tau$. In the approximation, it can't.

## Deriving the two updates

Apply the [CAVI formula](cavi.md), $\log q_j^\star = \mathbb{E}_{-j}[\log p(\mathbf{x}, \mathbf{z})] + \text{const}$, to each factor in turn.

### Updating $q(\mu)$

Collect the terms of the log joint that contain $\mu$, and average over $\tau$.

$$
\log q^\star(\mu) = -\frac{\mathbb{E}[\tau]}{2}\left[\sum_{n=1}^{N}(x_n - \mu)^2 + \kappa_0(\mu - \mu_0)^2\right] + \text{const}
$$

It's quadratic in $\mu$, so it's a Gaussian. Complete the square to get

$$
q^\star(\mu) = \mathcal{N}(\mu \mid m, \lambda^{-1}), \qquad m = \frac{\kappa_0\mu_0 + N\bar{x}}{\kappa_0 + N}, \qquad \lambda = (\kappa_0 + N)\,\mathbb{E}[\tau]
$$

### Updating $q(\tau)$

Now collect the terms that contain $\tau$, and average over $\mu$.

$$
\log q^\star(\tau) = \left(a_0 - 1 + \frac{N + 1}{2}\right)\log\tau - \tau\left(b_0 + \frac{1}{2}\mathbb{E}_{q(\mu)}\left[\sum_{n}(x_n - \mu)^2 + \kappa_0(\mu - \mu_0)^2\right]\right) + \text{const}
$$

It's linear in $\log\tau$ and in $\tau$, so it's a gamma distribution.

$$
q^\star(\tau) = \mathrm{Gamma}(\tau \mid a, b), \qquad a = a_0 + \frac{N + 1}{2}, \qquad b = b_0 + \frac{1}{2}\mathbb{E}_{q(\mu)}\left[\sum_{n}(x_n - \mu)^2 + \kappa_0(\mu - \mu_0)^2\right]
$$

**To update $q(\mu)$, you need $\mathbb{E}[\tau] = a/b$ from $q(\tau)$. To update $q(\tau)$, you need the mean and variance of $q(\mu)$.** Each needs the other, so we take turns. Notice, too, that we never assumed a Gaussian or a gamma. They came out of the derivation.

```{code-cell} python
import numpy as np
from scipy.special import gammaln

def cavi_gaussian(x, mu0=0.0, kappa0=1.0, a0=1.0, b0=1.0, n_iter=6):
    """Model: x_n ~ N(mu, 1/tau), mu | tau ~ N(mu0, 1/(kappa0 tau)), tau ~ Gamma(a0, b0).
    Approximation: q(mu, tau) = q(mu) q(tau), q(mu) = N(m, 1/lam), q(tau) = Gamma(a, b)."""
    N, xbar = len(x), np.mean(x)
    m = (kappa0 * mu0 + N * xbar) / (kappa0 + N)          # the mean of q(mu) is fixed from the start
    a = a0 + (N + 1) / 2                                   # so is the shape parameter of q(tau)
    E_tau, history = a0 / b0, []
    for _ in range(n_iter):
        lam = (kappa0 + N) * E_tau                         # update q(mu): needs E[tau]
        E_sq = np.sum((x - m) ** 2) + N / lam              # E_q(mu)[sum (x_n - mu)^2]
        E_prior = (m - mu0) ** 2 + 1 / lam                 # E_q(mu)[(mu - mu0)^2]
        b = b0 + 0.5 * (E_sq + kappa0 * E_prior)           # update q(tau): needs expectations over mu
        E_tau = a / b
        history.append((lam, b, E_tau))
    return m, lam, a, b, history

def exact_posterior(x, mu0=0.0, kappa0=1.0, a0=1.0, b0=1.0):
    """The prior is conjugate, so the exact posterior is a normal-gamma distribution."""
    N, xbar = len(x), np.mean(x)
    kN = kappa0 + N; mN = (kappa0 * mu0 + N * xbar) / kN
    aN = a0 + N / 2
    bN = b0 + 0.5 * np.sum((x - xbar) ** 2) + 0.5 * kappa0 * N * (xbar - mu0) ** 2 / kN
    log_ev = gammaln(aN) - gammaln(a0) + a0 * np.log(b0) - aN * np.log(bN) \
             + 0.5 * (np.log(kappa0) - np.log(kN)) - 0.5 * N * np.log(2 * np.pi)
    return mN, kN, aN, bN, log_ev
```

We'll draw 10 data points from a Gaussian with mean 2 and standard deviation 1.5.

```{code-cell} python
rng = np.random.default_rng(0)
x = rng.normal(2.0, 1.5, size=10)                           # true mean 2, standard deviation 1.5 (precision 0.444)

m, lam, a, b, history = cavi_gaussian(x)
for i, (lam_i, b_i, E_tau) in enumerate(history, 1):
    print(f"iter {i}: E[tau] = {E_tau:.4f}, std of q(mu) = {1 / np.sqrt(lam_i):.4f}")

mN, kN, aN, bN, log_ev = exact_posterior(x)
print(f"exact: E[mu] = {mN:.4f}, E[tau] = {aN / bN:.4f}, std[mu] = {np.sqrt(bN / ((aN - 1) * kN)):.4f}, std[tau] = {np.sqrt(aN) / bN:.4f}")
print(f"VB   : E[mu] = {m:.4f}, E[tau] = {a / b:.4f}, std[mu] = {1 / np.sqrt(lam):.4f}, std[tau] = {np.sqrt(a) / b:.4f}")
```

## Right means, variances too small

It converges in about four rounds. **The posterior means of $\mu$ and $\tau$ match the exact values to four decimal places. But both standard deviations come out too small: 0.374 for $\mu$ instead of 0.410, and 0.255 for $\tau$ instead of 0.265.** This is the same shrinking we saw with mean field in the [last section](variational-family.md).

You can see the difference in the tails as well. In the exact posterior, the marginal of $\mu$ is a Student's t distribution, which has heavy tails, because not knowing the precision makes you even less sure of the mean. In mean field, $q(\mu)$ is a Gaussian, and it can't have tails like that.

```{figure} ../figures/fig5_3_1a_cavi_gaussian.png
:alt: Left, contours of the exact posterior widen in the mean when the precision is small, and the mean-field contours do not. Right, on a log scale, the exact marginal of the mean has heavier tails than the approximation
:width: 100%
```

:::{note}
With more data, the dependence between $\mu$ and $\tau$ in the posterior gets weaker, and so does the error of mean field. We used only 10 data points here so you could see the difference.
:::

This works nicely because the model is conjugate. For the many models that aren't, we need [something more general](gradient-based-vi.md).
