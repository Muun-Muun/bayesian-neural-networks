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

# 4.3.3 The Marginal Likelihood

The **marginal likelihood** $p(\mathbf{y} \mid X)$ is the likelihood averaged over every possible function. It tells you how well a kernel and its hyperparameters explain the data. For GP regression, we can compute it exactly.

Clothes that fit you perfectly are great. But when something stretchy that fits absolutely anyone also fits you, that doesn't say much about your size. We met this idea in [model selection](../ch1/model-selection.md), and in a Gaussian process it shows up in the choice of length scale. A kernel with a very short length scale is the stretchy one. It can pass through any data at all.

## Data fit against complexity

Since $\mathbf{y} \sim \mathcal{N}(\mathbf{0}, \mathbf{K}_\sigma)$, the log marginal likelihood for kernel hyperparameters $\boldsymbol{\theta}$ is

$$
\log p(\mathbf{y} \mid X, \boldsymbol{\theta}) = \underbrace{-\frac{1}{2}\mathbf{y}^\top\mathbf{K}_\sigma^{-1}\mathbf{y}}_{\text{data fit}}\ \underbrace{-\ \frac{1}{2}\log\lvert\mathbf{K}_\sigma\rvert}_{\text{complexity}}\ -\ \frac{N}{2}\log(2\pi)
$$

**The first term says how well the model fits the data. The second says how wide a variety of data the model could have produced. The marginal likelihood is a balance between the two.** With a short length scale, the function can follow the data easily, so the first term is good. But the model could have produced all sorts of other data too, so its probability is spread thin, $\log\lvert\mathbf{K}_\sigma\rvert$ is large, and the second term suffers. With a length scale that's too long, it's the reverse.

```{code-cell} python
import numpy as np

def rbf(X1, X2, ell=1.0, var=1.0):
    return var * np.exp(-0.5 * (X1[:, None] - X2[None, :]) ** 2 / ell**2)

def log_marginal_likelihood(X, y, ell, var, noise_var):
    """log p(y | X) = data fit + complexity + constant. Returns the terms separately."""
    N = len(X)
    K = rbf(X, X, ell, var) + noise_var * np.eye(N)
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    data_fit = -0.5 * y @ alpha
    complexity = -np.sum(np.log(np.diag(L)))           # -1/2 log det K
    const = -0.5 * N * np.log(2 * np.pi)
    return data_fit + complexity + const, data_fit, complexity
```

Let's take 25 noisy observations of $\sin x$ and see how the terms change with the length scale.

```{code-cell} python
rng = np.random.default_rng(2)
X = np.sort(rng.uniform(-5, 5, 25)); y = np.sin(X) + 0.2 * rng.standard_normal(25)

print(" ell   log p(y)   data fit   complexity")
for ell in [0.1, 0.3, 1.0, 3.0, 10.0]:
    lml, fit, comp = log_marginal_likelihood(X, y, ell, var=1.0, noise_var=0.04)
    print(f"{ell:4.1f}  {lml:8.2f}  {fit:9.2f}  {comp:10.2f}")

grid = np.logspace(-1.5, 1.5, 300)
best = grid[np.argmax([log_marginal_likelihood(X, y, l, 1.0, 0.04)[0] for l in grid])]
print(f"best length scale on the grid: {best:.2f}")
```

At a length scale of 0.1, the data fit is quite good at $-6.5$, but the complexity term is the worst of all at 1.31. At a length scale of 10, the complexity term is great at 34.87, but the model can't fit the data at all, and the data fit drops to $-180.8$. **The marginal likelihood is highest where the two balance, at a length scale of about 1.3,** which suits the shape of $\sin x$ well.

```{figure} ../figures/fig4_3_3a_marginal_likelihood.png
:alt: Left, the log marginal likelihood peaks near a length scale of 1.3, between a rising complexity curve and a falling data fit curve. Right, posterior means for three length scales. 0.1 chases the noise, 10 is nearly flat, and 1.3 follows the sine
:width: 100%
```

:::{note}
Choosing hyperparameters by maximizing the marginal likelihood is called **empirical Bayes**, or type II maximum likelihood. [Section 4.4.1](hyperparameters.md) does it with gradients.
:::

## Why is it slow with lots of data?

**An exact GP needs a Cholesky decomposition of an $N \times N$ matrix, so training takes $O(N^3)$ time and $O(N^2)$ memory.** With 1,000 data points, it's done in no time. With 100,000, the matrix alone takes 80 GB. Once you have the decomposition, each test point costs $O(N)$ for the mean and $O(N^2)$ for the variance.

### Keeping it numerically stable

When inputs are very close together or the length scale is long, some rows of $\mathbf{K}_{X,X}$ are nearly identical, and the matrix is close to impossible to invert (it's **ill-conditioned**). Adding the noise variance $\sigma_y^2$ to the diagonal helps, because then no eigenvalue is smaller than $\sigma_y^2$. Even when there's no noise, people usually add something like $10^{-6}$ to $10^{-8}$.

The log determinant comes straight out of the Cholesky decomposition as well.

$$
\log\lvert\mathbf{K}_\sigma\rvert = 2\sum_{n=1}^{N}\log L_{nn}
$$

Always use this formula. If you compute the determinant itself, it easily gets too large or too small for the computer to store.

We've been trying out length scales by hand. Next, we'll let the data [choose the kernel's settings](learning-the-kernel.md).
