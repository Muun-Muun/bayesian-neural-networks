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

# 4.2.1 Stationary Kernels

A **stationary kernel** depends only on the difference between two inputs, $K(\mathbf{x}, \mathbf{x}') = K(\mathbf{r})$ with $\mathbf{r} = \mathbf{x} - \mathbf{x}'$. It assumes the function varies in the same way wherever you look.

Think about the surface of water. A calm lake, a choppy sea on a windy day, and a steady swell rolling in all look completely different. Choosing a stationary kernel is like choosing the kind of water. Some kernels give you very smooth curves, some give you jagged ones, and some give you the same pattern over and over.

## The RBF kernel: the usual starting point

**In the RBF kernel, correlation falls off with distance in the shape of a Gaussian. The functions it produces are very smooth, with derivatives of every order.** It's also called the squared exponential kernel.

$$
K(r) = \sigma_f^2 \exp\left(-\frac{r^2}{2\ell^2}\right)
$$

### ARD: a length scale for each input

With several input dimensions, you can give each one its own length scale.

$$
K(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \exp\left(-\frac{1}{2}\sum_{d=1}^{D} \frac{(x_d - x'_d)^2}{\ell_d^2}\right)
$$

If some $\ell_d$ gets very large, changing that input hardly affects the correlation. In other words, that input barely matters for the output. Learn the length scales from data, and the useless inputs drop out by themselves. That's where the name comes from: **automatic relevance determination (ARD)**.

## Matérn kernels: when RBF is too smooth

Real physical processes often aren't as smooth as the RBF kernel assumes. **A Matérn kernel has a parameter $\nu$ that controls the smoothness. A larger $\nu$ means smoother functions, and as $\nu \to \infty$ you get the RBF kernel.** Three cases are used most often.

$$
K_{1/2}(r) = \exp\left(-\frac{r}{\ell}\right), \qquad
K_{3/2}(r) = \left(1 + \frac{\sqrt{3}\,r}{\ell}\right)\exp\left(-\frac{\sqrt{3}\,r}{\ell}\right)
$$

$$
K_{5/2}(r) = \left(1 + \frac{\sqrt{5}\,r}{\ell} + \frac{5r^2}{3\ell^2}\right)\exp\left(-\frac{\sqrt{5}\,r}{\ell}\right)
$$

A function from a Matérn kernel can be differentiated $\lceil \nu \rceil - 1$ times. With $\nu = 1/2$, it's continuous but has no derivative anywhere. In one dimension, that's the **Ornstein-Uhlenbeck process**, which is Brownian motion with a pull back toward the mean. With $\nu = 3/2$ you can differentiate once, and with $\nu = 5/2$, twice.

### The periodic kernel

For a function that repeats with period $p$, use this one.

$$
K(r) = \exp\left(-\frac{2\sin^2(\pi r / p)}{\ell^2}\right)
$$

Whenever $r$ is a whole number of periods, the sine is 0 and the correlation is 1. The length scale $\ell$ sets how complicated the shape can be within one period.

### The rational quadratic kernel

If you mix infinitely many RBF kernels with different length scales, you get this.

$$
K(r) = \left(1 + \frac{r^2}{2\alpha\ell^2}\right)^{-\alpha}
$$

It's a good fit for functions with both short and long variations. As $\alpha \to \infty$, it becomes the RBF kernel.

```{code-cell} python
import numpy as np

def sq_dist(X1, X2):
    return (X1[:, None] - X2[None, :]) ** 2

def rbf(X1, X2, ell=1.0):
    return np.exp(-0.5 * sq_dist(X1, X2) / ell**2)

def matern(X1, X2, ell=1.0, nu=1.5):
    """Matern kernel (nu = 1/2, 3/2, 5/2)."""
    r = np.sqrt(sq_dist(X1, X2)) / ell
    if nu == 0.5:
        return np.exp(-r)
    if nu == 1.5:
        return (1 + np.sqrt(3) * r) * np.exp(-np.sqrt(3) * r)
    if nu == 2.5:
        return (1 + np.sqrt(5) * r + 5 * r**2 / 3) * np.exp(-np.sqrt(5) * r)
    raise ValueError("nu must be 0.5, 1.5 or 2.5")

def periodic(X1, X2, ell=1.0, period=1.0):
    r = np.abs(X1[:, None] - X2[None, :])
    return np.exp(-2 * np.sin(np.pi * r / period) ** 2 / ell**2)

def rational_quadratic(X1, X2, ell=1.0, alpha=1.0):
    return (1 + sq_dist(X1, X2) / (2 * alpha * ell**2)) ** (-alpha)

def sample_prior(X, K, n_samples=1, seed=0):
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(K + 1e-8 * np.eye(len(X)))
    return (L @ rng.standard_normal((len(X), n_samples))).T

def roughness(F, dx):
    """Mean squared slope: how rough the function is."""
    return np.mean((np.diff(F, axis=-1) / dx) ** 2)
```

Let's draw 100 functions from each of four kernels and measure how rough they are by their mean squared slope. The grid spacing is $\Delta x = 0.01$.

```{code-cell} python
X = np.linspace(0, 5, 501); dx = X[1] - X[0]
kernels = {
    "Matern 1/2": matern(X, X, nu=0.5),
    "Matern 3/2": matern(X, X, nu=1.5),
    "Matern 5/2": matern(X, X, nu=2.5),
    "RBF":        rbf(X, X),
}
for name, K in kernels.items():
    F = sample_prior(X, K, n_samples=100)
    print(f"{name:11s}: roughness = {roughness(F, dx):8.2f}")
```

**The larger $\nu$ is, the smoother the function.** In theory, the mean squared slope is $-K''(0)$, which is 1 for RBF, 5/3 for Matérn 5/2, and 3 for Matérn 3/2. The measurements agree. Matérn 1/2 is the odd one out at about 200. That function has no derivative, so its slope just keeps growing as you make the grid finer. The value is close to $2/\Delta x = 200$, as expected.

```{figure} ../figures/fig4_2_1a_kernel_samples.png
:alt: Left, the four kernels as functions of distance. Right, one sample from each. Matérn 1/2 is jagged, and the samples get smoother up to RBF
:width: 100%
```

:::{note}
For engineering data, many people default to Matérn 5/2 rather than RBF. The RBF kernel's assumption of unlimited smoothness is very strong. Even a small kink in the data can push the length scale to be far too short.
:::

## Kernels in terms of frequency

**Bochner's theorem says that every stationary kernel is the Fourier transform of some positive measure $S(\boldsymbol{\omega})$, and that every function of this form is a stationary kernel.**

$$
K(\mathbf{r}) = \int S(\boldsymbol{\omega})\, e^{2\pi i\, \boldsymbol{\omega}^\top \mathbf{r}}\, d\boldsymbol{\omega}
$$

$S(\boldsymbol{\omega})$ is called the **spectral density** of the kernel. It tells you how much of each frequency the functions contain. For the RBF kernel it's a Gaussian, so high frequencies die out very quickly. Matérn kernels have heavier tails, so more of the high frequencies remain, and that's why their functions are rougher. If you let the spectral density be a mixture of Gaussians, you get the **spectral mixture kernel**.

What a stationary kernel can't express is something that depends on where you are, like a trend. For that, we need [nonstationary kernels and ways of combining kernels](combining-kernels.md).
