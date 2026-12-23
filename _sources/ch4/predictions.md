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

# 4.3.1 Making Predictions

To make a prediction with **GP regression**, put the function values at the training points and the test points into one joint Gaussian, then condition on what you observed. Both the predictive mean and the predictive variance have exact formulas.

Suppose you want to guess your exam score. You know how two friends did, A and B. If you study a lot like A and only a little like B, you'd expect a score closer to A's. If you study like neither of them, their scores don't tell you much, and your guess will be vague. That's exactly how a Gaussian process predicts.

## When there's no noise

Say we observed the exact function values $\mathbf{f}_X$ at the training inputs $X$, and want to predict $\mathbf{f}_\ast$ at the test inputs $X_\ast$. The two are jointly Gaussian.

$$
\begin{pmatrix} \mathbf{f}_X \\ \mathbf{f}_\ast \end{pmatrix} \sim \mathcal{N}\left(\mathbf{0},\ \begin{pmatrix} \mathbf{K}_{X,X} & \mathbf{K}_{X,\ast} \\ \mathbf{K}_{\ast,X} & \mathbf{K}_{\ast,\ast} \end{pmatrix}\right)
$$

**Apply the formula for conditioning a Gaussian, and the predictive distribution is a Gaussian with this mean and covariance.**

$$
\boldsymbol{\mu}_{\ast \mid X} = \mathbf{K}_{\ast,X}\mathbf{K}_{X,X}^{-1}\mathbf{f}_X, \qquad
\boldsymbol{\Sigma}_{\ast \mid X} = \mathbf{K}_{\ast,\ast} - \mathbf{K}_{\ast,X}\mathbf{K}_{X,X}^{-1}\mathbf{K}_{X,\ast}
$$

The predictive variance is the prior variance $\mathbf{K}_{\ast,\ast}$ minus however much the training points tell you. At a training point, the variance is 0, so the function goes straight through the observation. Far from the data, almost nothing is subtracted, and you're back to the prior variance. So **a noise-free GP passes exactly through the data, and it also tells you how uncertain it is in between.** That makes it handy as a **surrogate model**, a cheap stand-in for a simulation that's expensive to run.

## When there's noise

If $y_n = f(\mathbf{x}_n) + \epsilon_n$, then $\mathrm{Cov}[\mathbf{y}] = \mathbf{K}_{X,X} + \sigma_y^2\mathbf{I}$. **Just replace $\mathbf{K}_{X,X}$ with $\mathbf{K}_\sigma = \mathbf{K}_{X,X} + \sigma_y^2\mathbf{I}$, and you have the new predictive distribution.**

$$
\boldsymbol{\mu}_{\ast \mid X} = \mathbf{K}_{\ast,X}\mathbf{K}_\sigma^{-1}\mathbf{y}, \qquad
\boldsymbol{\Sigma}_{\ast \mid X} = \mathbf{K}_{\ast,\ast} - \mathbf{K}_{\ast,X}\mathbf{K}_\sigma^{-1}\mathbf{K}_{X,\ast}
$$

Now the variance isn't 0 even at the training points. The observations are noisy, so we can't be completely sure of the function value there either. To predict a new observation $y_\ast$ rather than the function itself, add $\sigma_y^2\mathbf{I}$ to the covariance once more.

### Another way to read the mean

Let $\boldsymbol{\alpha} = \mathbf{K}_\sigma^{-1}\mathbf{y}$. The predictive mean at a single test point is then

$$
\mu_\ast = \sum_{n=1}^{N} \alpha_n\, K(\mathbf{x}_\ast, \mathbf{x}_n)
$$

In other words, you place a kernel-shaped bump at each training point, scale it by $\alpha_n$, and add them all up.

## Computing it without an inverse

Computing $\mathbf{K}_\sigma^{-1}$ directly is numerically unstable. **Instead, do one Cholesky decomposition, $\mathbf{K}_\sigma = \mathbf{L}\mathbf{L}^\top$, and get $\boldsymbol{\alpha}$ by solving two triangular systems.** The decomposition takes $O(N^3)$. After that, each test point costs $O(N)$ for the mean and $O(N^2)$ for the variance.

$$
\boldsymbol{\alpha} = \mathbf{L}^{-\top}(\mathbf{L}^{-1}\mathbf{y}), \qquad \mathbf{v} = \mathbf{L}^{-1}\mathbf{k}_\ast, \qquad \sigma_\ast^2 = K(\mathbf{x}_\ast, \mathbf{x}_\ast) - \mathbf{v}^\top\mathbf{v}
$$

```{code-cell} python
import numpy as np

def rbf(X1, X2, ell=1.0, var=1.0):
    return var * np.exp(-0.5 * (X1[:, None] - X2[None, :]) ** 2 / ell**2)

def gp_predict(X, y, Xs, kernel, noise_var=0.0, jitter=1e-8):
    """Predictive mean and variance of GP regression, using a Cholesky decomposition."""
    K = kernel(X, X) + (noise_var + jitter) * np.eye(len(X))
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))     # (K + s^2 I)^{-1} y
    Ks = kernel(X, Xs)
    mean = Ks.T @ alpha
    V = np.linalg.solve(L, Ks)
    var = np.diag(kernel(Xs, Xs)) - np.sum(V**2, axis=0)
    return mean, np.maximum(var, 0.0)
```

Let's predict $f(x) = \sin x + 0.3x$ from five training points. We'll try four test points: one right on a training point ($x = -3$), one between two of them ($x = -2$), one a little way off ($x = 1$), and one very far away ($x = 6$).

```{code-cell} python
rng = np.random.default_rng(0)
f = lambda x: np.sin(x) + 0.3 * x
X = np.array([-4.0, -3.0, -1.0, 0.0, 2.0])
Xs = np.array([-3.0, -2.0, 1.0, 6.0])        # on a training point, between two, a little way off, very far away

for noise_var in [0.0, 0.1]:
    y = f(X) + np.sqrt(noise_var) * rng.standard_normal(len(X))
    mean, var = gp_predict(X, y, Xs, rbf, noise_var)
    print(f"noise variance {noise_var}:")
    for x, m, v in zip(Xs, mean, var):
        print(f"  x = {x:4.1f}: mean = {m: .3f}, std = {np.sqrt(v):.3f}   (true f = {f(x): .3f})")
```

**Without noise, the standard deviation is 0 at the training point. It grows as you move away from the data, and very far away you're back to the prior, with mean 0 and standard deviation 1.** At $x = 6$, the true value is 1.52 and the prediction is 0. Where the data has nothing to say, the model says "I don't know." With noise, some uncertainty remains even at the training point, a standard deviation of 0.29, and the mean no longer follows every observation exactly.

```{figure} ../figures/fig4_3_1a_posterior.png
:alt: Posterior mean with a band of two standard deviations. Left, without noise, the band shrinks to zero at each data point and widens back to the prior far away. Right, with noise, the band stays open even at the data
:width: 100%
```

:::{note}
Predictions go back to 0 far from the data because we set the mean function to 0. If your data has a clear trend, you'll extrapolate better by putting the trend in the mean function, or by adding a linear part as in the [semiparametric GP](weight-space.md).
:::

It turns out you can get these same predictions from Bayesian linear regression, by a different calculation. [Let's compare the two](weight-space.md).
