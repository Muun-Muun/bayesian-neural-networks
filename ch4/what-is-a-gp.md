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

# 4.1 What Is a Gaussian Process?

A **Gaussian process (GP)** is a random function. Pick any set of inputs you like, and the function's values at those inputs follow a multivariate Gaussian. All it takes to define one is a mean function and a covariance function.

Think of the temperature in your city over a day. At 2:00 p.m. and 2:10 p.m., it's nearly the same. At 2 p.m. and 4 a.m., it's quite different. You don't know the exact shape of the curve, but you do know that times close together have similar temperatures. A Gaussian process takes exactly this kind of knowledge, **that nearby inputs give similar outputs**, and turns it into a prior over functions.

## How do you put a distribution on a function?

A function $f$ has a value at every input, so you can think of it as an infinitely long vector. We can't work with an infinite-dimensional distribution directly, but we don't have to. All we ever need are the values $\mathbf{f}_X = [f(\mathbf{x}_1), \dots, f(\mathbf{x}_N)]$ at the finite set of points we care about, $X = \lbrace \mathbf{x}_1, \dots, \mathbf{x}_N \rbrace$. **If $\mathbf{f}_X$ is jointly Gaussian for every choice of points, $f$ is a Gaussian process.**

$$
f(\mathbf{x}) \sim \mathcal{GP}\big(m(\mathbf{x}),\ K(\mathbf{x}, \mathbf{x}')\big)
$$

The mean and covariance functions are defined like this.

$$
m(\mathbf{x}) = \mathbb{E}[f(\mathbf{x})], \qquad K(\mathbf{x}, \mathbf{x}') = \mathbb{E}\big[(f(\mathbf{x}) - m(\mathbf{x}))(f(\mathbf{x}') - m(\mathbf{x}'))\big]
$$

At any finite set of points, what you have is an ordinary multivariate Gaussian.

$$
p(\mathbf{f}_X \mid X) = \mathcal{N}(\mathbf{f}_X \mid \boldsymbol{\mu}_X, \mathbf{K}_{X,X}), \qquad \boldsymbol{\mu}_X = [m(\mathbf{x}_1), \dots, m(\mathbf{x}_N)], \qquad [\mathbf{K}_{X,X}]_{ij} = K(\mathbf{x}_i, \mathbf{x}_j)
$$

The covariance function $K$ is called the **kernel**. It can't be just any function. For $\mathbf{K}_{X,X}$ to work as a covariance matrix, it has to be positive definite no matter which points you pick. We'll look at that condition in the [next section](kernels.md).

:::{note}
The mean function is usually set to 0. You can subtract the mean of the data first, and most of what you know about the function's shape goes into the kernel anyway.
:::

## How are new points connected to the data?

Say you have two training points, $\mathbf{x}_1$ and $\mathbf{x}_2$, and a test point $\mathbf{x}_\ast$ where you want a prediction. The three function values $f_1, f_2, f_\ast$ share one joint Gaussian, and each observation $y_i$ depends only on its own $f_i$.

$$
p(\mathbf{y}, \mathbf{f}_X \mid X) = \mathcal{N}(\mathbf{f}_X \mid \boldsymbol{\mu}_X, \mathbf{K}_{X,X}) \prod_{i} p(y_i \mid f_i)
$$

**The kernel value $K(\mathbf{x}_\ast, \mathbf{x}_1)$ sets how strongly $f_\ast$ and $f_1$ are connected. So if the test point is similar to a training point, the prediction will be similar to what we observed there.** That's really all a GP does: it borrows from similar inputs, in proportion to how similar they are. And the kernel decides what counts as similar.

## What do functions from the prior look like?

The most popular kernel is the **RBF kernel** (radial basis function).

$$
K(x, x') = \sigma_f^2 \exp\left(-\frac{(x - x')^2}{2\ell^2}\right)
$$

Here $\ell$ is the **length scale**, the distance over which function values stay similar. If two inputs are much closer than $\ell$, their correlation is near 1. A few multiples of $\ell$ apart, it's nearly 0. The other parameter, $\sigma_f^2$, sets how far the function strays from its mean.

Drawing a function from the prior is easy. Build $\mathbf{K}_{X,X}$ on a fine grid, take its Cholesky decomposition $\mathbf{K}_{X,X} = \mathbf{L}\mathbf{L}^\top$, and set $\mathbf{f} = \mathbf{L}\boldsymbol{\epsilon}$ with $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$. The covariance of $\mathbf{f}$ is then $\mathbf{L}\mathbf{L}^\top = \mathbf{K}_{X,X}$, just as we saw in [Section 3.1.1](../ch3/simple-distributions.md).

```{code-cell} python
import numpy as np

def rbf_kernel(X1, X2, length_scale=1.0, variance=1.0):
    """RBF kernel: the closer two inputs are, the more similar their function values."""
    d2 = (X1[:, None] - X2[None, :]) ** 2
    return variance * np.exp(-0.5 * d2 / length_scale**2)

def sample_gp_prior(X, kernel, n_samples=3, jitter=1e-8, seed=0):
    """Draw f_X ~ N(0, K_XX) at a finite set of inputs X."""
    rng = np.random.default_rng(seed)
    K = kernel(X, X) + jitter * np.eye(len(X))
    L = np.linalg.cholesky(K)
    return (L @ rng.standard_normal((len(X), n_samples))).T

def count_zero_crossings(f):
    return np.sum(np.diff(np.sign(f), axis=-1) != 0, axis=-1)
```

Let's draw 200 functions for each of three length scales, and count how often they cross zero on $[0, 10]$.

```{code-cell} python
X = np.linspace(0, 10, 400)
for ell in [0.3, 1.0, 3.0]:
    F = sample_gp_prior(X, lambda a, b: rbf_kernel(a, b, ell), n_samples=200)
    print(f"length scale {ell:3.1f}: mean zero crossings on [0, 10] = {count_zero_crossings(F).mean():5.1f}")
```

**With a short length scale, the function wiggles quickly. With a long one, it changes slowly.** The number of crossings is roughly inversely proportional to the length scale. In theory, a function from an RBF kernel crosses zero $1/(\pi\ell)$ times per unit length on average. For length scales of 0.3, 1, and 3, that's 10.6, 3.2, and 1.1 crossings, close to what we counted.

```{figure} ../figures/fig4_1a_prior_samples.png
:alt: Three functions drawn from the prior for each of three length scales. With 0.3 they wiggle fast, and with 3.0 they change slowly
:width: 100%
```

:::{note}
We can't draw a function at infinitely many points, so each curve here is really 400 values joined up. Would using more points contradict what we've drawn? No. You'd just be looking at a different marginal of the same distribution. This consistency is what makes it possible to define a Gaussian process at all.
:::

So the kernel decides what the functions look like. Next, we'll see [which kernels there are](kernels.md) and what kind of functions each one makes.
