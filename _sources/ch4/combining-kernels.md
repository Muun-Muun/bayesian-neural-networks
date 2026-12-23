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

# 4.2.2 Combining Kernels

You can add or multiply kernels to build a new one that has the properties of each. And with a **nonstationary kernel**, whose value depends on where the inputs are and not just on their difference, you can describe things like trends.

Say you've recorded a city's electricity use for several years. It climbs steadily as the population grows (a trend). It goes up and down with summer and winter (a cycle). And on top of that, there are bumps from the weather. It's hard to get all three from a single kernel, but you can if you add three of them together.

## Nonstationary kernels

### The polynomial kernel

**The polynomial kernel is built from the inner product of the inputs. A GP with this kernel is the same as Bayesian polynomial regression of degree $M$.**

$$
K(\mathbf{x}, \mathbf{x}') = (\mathbf{x}^\top\mathbf{x}' + c)^M
$$

Set $M = 1$ and $c = 0$ and you get the **linear kernel**, $K(\mathbf{x}, \mathbf{x}') = \mathbf{x}^\top\mathbf{x}'$. Every function drawn from it is a straight line through the origin. The variance, $\lVert\mathbf{x}\rVert^2$, grows as you move away from the origin, so it isn't stationary.

### The Gibbs kernel

**The Gibbs kernel lets the length scale depend on the input, $\ell(\mathbf{x})$, so the function can change quickly in some places and slowly in others.** In one dimension, it looks like this.

$$
K(x, x') = \sqrt{\frac{2\,\ell(x)\,\ell(x')}{\ell(x)^2 + \ell(x')^2}}\ \exp\left(-\frac{(x - x')^2}{\ell(x)^2 + \ell(x')^2}\right)
$$

If $\ell(x)$ is constant, it's the RBF kernel. The square root in front isn't just decoration. It's what keeps the kernel positive definite.

### Kernels for structured inputs

A kernel only has to measure similarity, so the inputs don't even need to be vectors. There are kernels that compare strings by how many substrings they share, and kernels that compare graphs by the pieces they have in common. That's how you can use Gaussian processes on molecules and protein sequences, which are hard to turn into vectors.

## Mixing kernels together

**Add two Mercer kernels, or multiply them, and you get another Mercer kernel.** You can also multiply one by a positive constant, or pass the inputs through some other function first.

$$
K(\mathbf{x}, \mathbf{x}') = K_1(\mathbf{x}, \mathbf{x}') + K_2(\mathbf{x}, \mathbf{x}'), \qquad K(\mathbf{x}, \mathbf{x}') = K_1(\mathbf{x}, \mathbf{x}')\, K_2(\mathbf{x}, \mathbf{x}')
$$

The two operations mean different things.

- **Adding is like "or."** If $f = f_1 + f_2$, where $f_1$ and $f_2$ are independent Gaussian processes, the kernel of $f$ is $K_1 + K_2$. A trend plus a seasonal cycle is an example.
- **Multiplying is like "and."** Two points are strongly correlated only if they're similar according to $K_1$ *and* according to $K_2$. Multiply a linear kernel by a periodic one, and you get a function that cycles with a growing amplitude.

**Subtracting is another story. The difference of two kernels may not be positive definite, so you can't count on it being a kernel.**

```{code-cell} python
import numpy as np

def rbf(X1, X2, ell=1.0):
    return np.exp(-0.5 * (X1[:, None] - X2[None, :]) ** 2 / ell**2)

def periodic(X1, X2, ell=1.0, period=1.0):
    r = np.abs(X1[:, None] - X2[None, :])
    return np.exp(-2 * np.sin(np.pi * r / period) ** 2 / ell**2)

def linear(X1, X2, c=0.0):
    return (X1[:, None] - c) * (X2[None, :] - c)

def polynomial(X1, X2, degree=2, c=1.0):
    return (X1[:, None] * X2[None, :] + c) ** degree

def gibbs(X1, X2, ell_fn):
    """Gibbs kernel, where the length scale depends on the input."""
    l1, l2 = ell_fn(X1)[:, None], ell_fn(X2)[None, :]
    s = l1**2 + l2**2
    return np.sqrt(2 * l1 * l2 / s) * np.exp(-(X1[:, None] - X2[None, :]) ** 2 / s)

def min_eig(K):
    return np.linalg.eigvalsh(K).min()
```

We'll build kernel matrices at 200 points and look at the smallest eigenvalue of each. If a matrix is positive definite, none of its eigenvalues should be below 0.

```{code-cell} python
X = np.linspace(-3, 3, 200)
candidates = {
    "RBF + Periodic":    rbf(X, X, 2.0) + periodic(X, X),
    "Linear x Periodic": linear(X, X) * periodic(X, X),
    "Polynomial (d=2)":  polynomial(X, X),
    "Gibbs":             gibbs(X, X, lambda x: 0.2 + 0.3 * np.abs(x)),
    "RBF - Periodic":    rbf(X, X, 2.0) - periodic(X, X),
}
for name, K in candidates.items():
    print(f"{name:18s}: smallest eigenvalue = {min_eig(K): .2e}")
```

For the sum, the product, the polynomial, and the Gibbs kernel, the smallest eigenvalue is around $10^{-13}$ in size. That's rounding error, so it's effectively 0, and they all pass. But **take the RBF kernel and subtract the periodic one, and you get an eigenvalue of $-41.8$. That can't be a covariance matrix.**

```{figure} ../figures/fig4_2_2a_composite_samples.png
:alt: Samples from three kernels. RBF plus periodic gives a wave on top of a slow drift. Linear times periodic gives a wave whose amplitude grows with distance from 0. The Gibbs kernel changes fast near 0 and slowly far away
:width: 100%
```

:::{note}
Rounding error can leave a kernel matrix with a slightly negative eigenvalue, and then the Cholesky decomposition fails. So in practice, people add a small number like $10^{-8}$ to the diagonal, called jitter. The code in this book does it too.
:::

We can now describe the kinds of functions we expect. It's time to [bring in some data](gp-regression.md).
