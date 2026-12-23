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

# 3.1.1 Sampling from Simple Distributions

To sample from a simple distribution, you take uniform random numbers between 0 and 1 and transform them. The basic random numbers a computer gives you come from the uniform distribution $\mathrm{U}(0, 1)$, so every other sample, whether it's exponential or Gaussian, starts out as one of those.

It's like using a die to flip a coin. Decide that 1 to 3 means heads and 4 to 6 means tails, and every roll of the die becomes a coin flip. In this section, we'll work out rules like that for continuous distributions. The samplers we get will be used as parts in the more complicated methods later on.

:::{note}
A computer's random numbers are really **pseudorandom**: they come out of a fixed calculation. Start from the same seed and you get the same sequence, so you can reproduce an experiment exactly.
:::

## The inverse CDF method

Let $F$ be the cumulative distribution function (CDF) of the distribution we want, and $F^{-1}$ its inverse. **Draw a uniform random number $u \sim \mathrm{U}(0, 1)$ and set $x = F^{-1}(u)$. Then $x$ follows the distribution whose CDF is $F$.** This is the **inverse CDF method**, also known as the inverse probability transform, and it takes one line to check.

$$
\Pr\!\left(F^{-1}(U) \le x\right) = \Pr\!\left(U \le F(x)\right) = F(x)
$$

The first step works because $F$ is increasing, so applying it to both sides keeps the inequality the same. The second is just how the uniform distribution behaves: $\Pr(U \le y) = y$.

It's easier to see in a picture. Pick $u$ on the vertical axis, go right until you hit the curve $F$, then drop down and read off $x$. The values of $u$ are evenly spread. But where the curve is steep, which is where the density is high, many of them get squeezed into a narrow range of $x$.

```{figure} ../figures/fig3_1_1a_inverse_cdf.png
:alt: Evenly spread values of u on the vertical axis are mapped through the CDF of an exponential distribution, and the resulting x values crowd together where the curve is steep
:width: 75%
```

### The exponential distribution

The exponential distribution $\mathrm{Expon}(x \mid \lambda) = \lambda e^{-\lambda x}$, for $x \ge 0$, has this CDF and inverse.

$$
F(x) = 1 - e^{-\lambda x}, \qquad F^{-1}(u) = -\frac{\ln(1 - u)}{\lambda}
$$

So draw a uniform $u$, compute $-\ln(1 - u)/\lambda$, and you have a sample from the exponential distribution.

:::{note}
Since $1 - U$ is uniform too, $-\ln(u)/\lambda$ works just as well. But some random number generators can return exactly 0, and then you'd be taking $\ln 0$. That's why the code below keeps $1 - u$.
:::

## The Box-Muller method: how do we get a Gaussian?

The inverse CDF of a Gaussian has no simple formula, so we can't use the last method directly. **The Box-Muller method gets around this by drawing two Gaussian samples at a time, as a single point in the plane.**

Think of two independent standard Gaussians $(z_1, z_2)$ as a point, and switch to polar coordinates $(r, \theta)$. Two things turn out to be true. The density $\frac{1}{2\pi}e^{-r^2/2}$ doesn't depend on direction, so the angle $\theta$ is uniform on $[0, 2\pi)$. And the squared distance $r^2 = z_1^2 + z_2^2$ follows $\mathrm{Expon}(1/2)$. **We know how to make both of those from uniform random numbers, so two uniforms $u_1, u_2$ give us two Gaussian samples.**

$$
z_1 = \sqrt{-2\ln u_1}\,\cos(2\pi u_2), \qquad z_2 = \sqrt{-2\ln u_1}\,\sin(2\pi u_2)
$$

The $-2\ln u_1$ is the exponential sampler we just built, with $\lambda = 1/2$.

:::{note}
A popular variant avoids the sine and cosine. It takes a point $(v_1, v_2)$ spread evenly inside the unit circle and computes $z_i = v_i\sqrt{-2\ln s / s}$ with $s = v_1^2 + v_2^2$. To get such a point, you draw from the square and throw away anything outside the circle. That's the simplest example of rejection sampling, which is up next.
:::

### The multivariate Gaussian

For a Gaussian with mean $\boldsymbol{\mu}$ and covariance $\boldsymbol{\Sigma}$, we start with standard Gaussian samples and apply a linear transformation. The **Cholesky decomposition** splits the covariance as $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$, where $\mathbf{L}$ is lower triangular. Draw $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ and transform it.

$$
\mathbf{y} = \mathbf{L}\mathbf{z} + \boldsymbol{\mu}, \qquad \mathrm{Cov}[\mathbf{y}] = \mathbf{L}\,\mathrm{Cov}[\mathbf{z}]\,\mathbf{L}^\top = \mathbf{L}\mathbf{L}^\top = \boldsymbol{\Sigma}
$$

Here are all three samplers. We'll draw 100,000 samples from each and see whether the means and variances come out right.

```{code-cell} python
import numpy as np

def sample_exponential(lam, n, rng):
    """Inverse CDF method: x = -ln(1 - u) / lambda"""
    u = rng.uniform(size=n)
    return -np.log(1.0 - u) / lam

def box_muller(n, rng):
    """Turn two sets of uniforms into two independent sets of standard Gaussian samples."""
    u1, u2 = rng.uniform(size=n), rng.uniform(size=n)
    r = np.sqrt(-2.0 * np.log(1.0 - u1))          # radius: r^2 ~ Expon(1/2)
    theta = 2.0 * np.pi * u2                      # angle: uniform
    return r * np.cos(theta), r * np.sin(theta)

def sample_mvn(mu, Sigma, n, rng):
    """Sample from N(mu, Sigma) using the Cholesky decomposition."""
    L = np.linalg.cholesky(Sigma)
    D = len(mu)
    z = np.column_stack([box_muller(n, rng)[0] for _ in range(D)])   # z ~ N(0, I)
    return mu + z @ L.T
```

```{code-cell} python
rng = np.random.default_rng(0)

x = sample_exponential(lam=2.0, n=100_000, rng=rng)
print(f"exponential: mean={x.mean():.3f} (exact 0.500), var={x.var():.3f} (exact 0.250)")

z1, z2 = box_muller(100_000, rng)
print(f"box-muller : mean={z1.mean():.3f}, var={z1.var():.3f}, corr(z1, z2)={np.corrcoef(z1, z2)[0, 1]:.3f}")

mu, Sigma = np.array([1.0, -1.0]), np.array([[2.0, 1.2], [1.2, 1.0]])
y = sample_mvn(mu, Sigma, 100_000, rng)
print("mvn mean   :", y.mean(axis=0).round(2))
print("mvn cov    :", np.cov(y.T).round(2).tolist())
```

The exponential samples have the mean $1/\lambda = 0.5$ and variance $1/\lambda^2 = 0.25$ we expect. The two sets from Box-Muller have mean 0 and variance 1, and they're uncorrelated with each other. The multivariate samples match the mean and covariance we asked for.

:::{note}
In real work, just use the samplers in your library, such as `rng.exponential`, `rng.standard_normal`, and `rng.multivariate_normal`. Inside, they use methods like these or faster versions of them.
:::

What if you don't know the inverse CDF, and there's no special trick like Box-Muller either? Then you need something else, and [rejection sampling](rejection-sampling.md) is the first option.
