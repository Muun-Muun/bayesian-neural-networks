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

# 4.3.2 Weight Space and Function Space

There are two ways to look at the same model. In the **weight space** view, you put a prior on the weights of some features and find the posterior of the weights. In the **function space** view, you put a Gaussian process prior on the function itself. If the kernel matches the features, the two views give exactly the same predictions.

You can describe a drive across the country in two ways. You can list the pieces: take this highway for so many miles, then get off at that exit. Or you can draw the route on a map. It's the same drive either way. Weight space and function space are like that too.

## Is Bayesian linear regression a GP?

Take linear regression with a feature vector $\boldsymbol{\phi}(\mathbf{x}) \in \mathbb{R}^D$, so $f(\mathbf{x}) = \mathbf{w}^\top\boldsymbol{\phi}(\mathbf{x})$, and put the prior $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}_w)$ on the weights. The function values are a linear transformation of a Gaussian, so they're Gaussian as well.

$$
\mathbb{E}[f(\mathbf{x})] = 0, \qquad \mathrm{Cov}[f(\mathbf{x}), f(\mathbf{x}')] = \boldsymbol{\phi}(\mathbf{x})^\top\boldsymbol{\Sigma}_w\,\boldsymbol{\phi}(\mathbf{x}')
$$

**So yes. Bayesian linear regression is a Gaussian process with the kernel $K(\mathbf{x}, \mathbf{x}') = \boldsymbol{\phi}(\mathbf{x})^\top\boldsymbol{\Sigma}_w\boldsymbol{\phi}(\mathbf{x}')$.** That means both calculations have to give the same predictive distribution.

In weight space, you find the posterior of the weights, $p(\mathbf{w} \mid \mathcal{D}) = \mathcal{N}(\mathbf{w} \mid \mathbf{A}^{-1}\boldsymbol{\Phi}^\top\mathbf{y}/\sigma_y^2,\ \mathbf{A}^{-1})$, with $\mathbf{A} = \boldsymbol{\Phi}^\top\boldsymbol{\Phi}/\sigma_y^2 + \boldsymbol{\Sigma}_w^{-1}$. That involves a $D \times D$ matrix. In function space, you solve with the $N \times N$ matrix $\mathbf{K}_\sigma$. You can prove they agree with the matrix inversion lemma (the Woodbury identity). Here, we'll just check with numbers.

```{code-cell} python
import numpy as np

def features(x):
    """Features phi(x) = [1, x, x^2, sin x]."""
    return np.stack([np.ones_like(x), x, x**2, np.sin(x)], axis=1)

def blr_predict(X, y, Xs, Sigma_w, noise_var):
    """Weight space: find the posterior of the weights, then predict. Inverts a D x D matrix."""
    P, Ps = features(X), features(Xs)
    A = P.T @ P / noise_var + np.linalg.inv(Sigma_w)
    A_inv = np.linalg.inv(A)
    w_mean = A_inv @ P.T @ y / noise_var
    return Ps @ w_mean, np.einsum("ij,jk,ik->i", Ps, A_inv, Ps)

def gp_predict(X, y, Xs, Sigma_w, noise_var):
    """Function space: GP prediction with the kernel K(x, x') = phi(x)^T Sigma_w phi(x'). Solves with an N x N matrix."""
    k = lambda a, b: features(a) @ Sigma_w @ features(b).T
    K = k(X, X) + noise_var * np.eye(len(X))
    Ks = k(X, Xs)
    mean = Ks.T @ np.linalg.solve(K, y)
    var = np.diag(k(Xs, Xs)) - np.sum(Ks * np.linalg.solve(K, Ks), axis=0)
    return mean, var
```

We'll use the four features $[1, x, x^2, \sin x]$ and 30 data points.

```{code-cell} python
rng = np.random.default_rng(0)
X = rng.uniform(-3, 3, 30); y = 0.5 * X**2 - np.sin(X) + 0.3 * rng.standard_normal(30)
Xs = np.linspace(-4, 4, 9)
Sigma_w, noise_var = np.diag([1.0, 1.0, 0.5, 2.0]), 0.09

m1, v1 = blr_predict(X, y, Xs, Sigma_w, noise_var)
m2, v2 = gp_predict(X, y, Xs, Sigma_w, noise_var)
print(f"max |mean difference|     = {np.abs(m1 - m2).max():.1e}")
print(f"max |variance difference| = {np.abs(v1 - v2).max():.1e}")
```

The means and the variances differ by about $10^{-13}$. Apart from rounding error, they're identical.

## So which one should you use?

**If you have fewer features than data points ($D < N$), weight space is cheaper. If you have fewer data points than features ($N < D$), function space is.** Weight space costs $O(ND^2 + D^3)$, and function space costs $O(N^3)$. The RBF kernel is an inner product of infinitely many features, so you can't compute it in weight space at all. Function space is the only way. That's the biggest reason to use kernels. In the other direction, with hundreds of thousands of data points, people approximate the kernel with a finite number of random features and work in weight space.

## Can you mix a kernel with a parametric model?

Sometimes you know the overall shape of a function, a straight line for example, and only want to be flexible about the smaller variations around it. **A semiparametric GP is a parametric model plus a Gaussian process.**

$$
g(\mathbf{x}) = \boldsymbol{\beta}^\top\boldsymbol{\phi}(\mathbf{x}) + f(\mathbf{x}), \qquad f \sim \mathcal{GP}(0, K), \qquad \boldsymbol{\beta} \sim \mathcal{N}(\mathbf{b}, \mathbf{B})
$$

Integrate out $\boldsymbol{\beta}$, and $g$ is a Gaussian process too.

$$
g \sim \mathcal{GP}\big(\boldsymbol{\phi}(\mathbf{x})^\top\mathbf{b},\ K(\mathbf{x}, \mathbf{x}') + \boldsymbol{\phi}(\mathbf{x})^\top\mathbf{B}\,\boldsymbol{\phi}(\mathbf{x}')\big)
$$

This is what we said about [adding kernels](combining-kernels.md): it means adding two functions. Outside the range of the data, $f$ goes back to 0 but the parametric part stays, so this model extrapolates more sensibly than a plain GP.

:::{note}
These two views matter for Bayesian neural networks as well. Putting a prior on the weights of a network is the weight space view. Asking what kind of functions that prior produces is the function space view. When the network is infinitely wide, the answer is a Gaussian process, as we'll see in [Section 4.5](gps-and-neural-networks.md).
:::

So far, we've taken the hyperparameters as given. To judge whether they're any good, we need the [marginal likelihood](marginal-likelihood.md).
