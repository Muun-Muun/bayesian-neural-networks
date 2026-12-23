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

# 4.4.1 Estimating Hyperparameters

To set the length scale, the signal variance, and the noise variance of a kernel, you can either follow the gradient of the marginal likelihood to its maximum, or draw samples from their posterior.

Two people can look at the same few points and see different things. One says they sit exactly on a curve that goes up and down quickly. The other says it's a slowly changing curve with a lot of noise around it. With so little data, both are believable, and the marginal likelihood ends up with two peaks.

## Following the gradient

**Here's the derivative of the log marginal likelihood with respect to a hyperparameter $\theta_j$. Give it to an optimizer such as L-BFGS.**

$$
\frac{\partial}{\partial\theta_j}\log p(\mathbf{y} \mid X, \boldsymbol{\theta}) = \frac{1}{2}\mathrm{tr}\left(\big(\boldsymbol{\alpha}\boldsymbol{\alpha}^\top - \mathbf{K}_\sigma^{-1}\big)\frac{\partial\mathbf{K}_\sigma}{\partial\theta_j}\right), \qquad \boldsymbol{\alpha} = \mathbf{K}_\sigma^{-1}\mathbf{y}
$$

Once you have $\mathbf{K}_\sigma^{-1}$, each hyperparameter costs only $O(N^2)$. Length scales and variances have to be positive, so we optimize their logarithms instead. That way there are no constraints to worry about, and values of very different sizes get treated evenly. For the RBF kernel, the derivative with respect to the log length scale is

$$
\frac{\partial K(x, x')}{\partial\log\ell} = K(x, x')\,\frac{(x - x')^2}{\ell^2}
$$

## Is there only one best answer?

**Not always. The marginal likelihood isn't a concave function of the hyperparameters, so it can have several local maxima, and which one you reach depends on where you start.** Let's see it with 10 data points. We drew them from a GP with a length scale of 1 and a signal standard deviation of 1, then added noise with a standard deviation of 0.1.

```{code-cell} python
import numpy as np
from scipy.optimize import minimize

def rbf(X1, X2, ell, var):
    return var * np.exp(-0.5 * (X1[:, None] - X2[None, :]) ** 2 / ell**2)

def neg_log_ml_and_grad(log_params, X, y):
    """Negative log marginal likelihood and its gradient with respect to log(ell), log(var), log(noise_var)."""
    ell, var, noise_var = np.exp(log_params)
    N = len(X)
    K = rbf(X, X, ell, var) + noise_var * np.eye(N)
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    K_inv = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(N)))
    nll = 0.5 * y @ alpha + np.log(np.diag(L)).sum() + 0.5 * N * np.log(2 * np.pi)
    Kf = K - noise_var * np.eye(N)
    D2 = (X[:, None] - X[None, :]) ** 2
    dK = [Kf * D2 / ell**2, Kf, noise_var * np.eye(N)]          # dK / dlog(theta)
    W = np.outer(alpha, alpha) - K_inv
    grad = np.array([-0.5 * np.sum(W * dKi) for dKi in dK])     # -1/2 tr((aa^T - K^{-1}) dK)
    return nll, grad

def sample_hyperparams(X, y, n_samples=20000, step=0.3, prior_std=1.5, seed=0):
    """Sample from the posterior of the log hyperparameters with random walk Metropolis."""
    rng = np.random.default_rng(seed)
    log_post = lambda q: -neg_log_ml_and_grad(q, X, y)[0] - 0.5 * np.sum(q**2) / prior_std**2
    q = np.zeros(3); lp = log_post(q); out = np.empty((n_samples, 3))
    for t in range(n_samples):
        q_new = q + step * rng.standard_normal(3)
        try:
            lp_new = log_post(q_new)
        except np.linalg.LinAlgError:
            lp_new = -np.inf
        if np.log(rng.uniform()) < lp_new - lp:
            q, lp = q_new, lp_new
        out[t] = q
    return np.exp(out)

def fit_hyperparams(X, y, init):
    res = minimize(neg_log_ml_and_grad, np.log(init), args=(X, y), jac=True, method="L-BFGS-B")
    return np.exp(res.x), -res.fun
```

```{code-cell} python
rng = np.random.default_rng(22)
N = 10
X = np.sort(rng.uniform(-7.5, 7.5, N))
y = np.linalg.cholesky(rbf(X, X, 1.0, 1.0) + 1e-8 * np.eye(N)) @ rng.standard_normal(N) + 0.1 * rng.standard_normal(N)

for ell0, noise0 in [(0.5, 0.01), (1.0, 0.01), (5.0, 0.5), (10.0, 0.5)]:
    (ell, var, nv), lml = fit_hyperparams(X, y, [ell0, 1.0, noise0])
    print(f"start (ell={ell0:4.1f}, noise_var={noise0:4.2f}) -> ell = {ell:4.2f}, signal std = {np.sqrt(var):4.2f}, "
          f"noise std = {np.sqrt(nv):5.3f}, log p(y) = {lml:6.2f}")
```

Different starting points lead to two different answers. **One has a length scale of 1.35 and a noise standard deviation of 0.13: a function that changes quickly, with little noise. The other has a length scale of 3.55 and a noise standard deviation of 0.60: a function that changes slowly, with a lot of noise.** Their log marginal likelihoods, $-13.47$ and $-13.95$, are almost the same. With just 10 points, it's hard to say which is right. In fact, the values we used to make the data are closer to the first one.

```{figure} ../figures/fig4_4_1a_two_optima.png
:alt: Left, contours of the log marginal likelihood with two peaks, one at a short length scale with small noise and one at a long length scale with large noise. Right, the two resulting fits through the same 10 points
:width: 100%
```

:::{note}
In practice, people run the optimizer from several starting points and keep the best result. It also helps to start with a noise variance around 10% of the variance of the data, and a length scale that's a fraction of the input range.
:::

## Keeping both explanations

**Put a prior on the hyperparameters as well, and use [MCMC](../ch3/mcmc.md) to sample from their posterior, $p(\boldsymbol{\theta} \mid \mathcal{D}) \propto p(\mathbf{y} \mid X, \boldsymbol{\theta})\,p(\boldsymbol{\theta})$. Then every explanation counts in proportion to its probability.** To predict, you average the predictive distributions over the samples. We can compute the marginal likelihood exactly, so MCMC over a handful of hyperparameters isn't hard.

Here we give the log hyperparameters a Gaussian prior with a standard deviation of 1.5, draw 20,000 samples with random walk Metropolis, and drop the first 5,000 as burn-in.

```{code-cell} python
samples = sample_hyperparams(X, y)[5000:]
ell_s = samples[:, 0]
print(f"posterior samples: p(ell < 2) = {np.mean(ell_s < 2):.2f}, p(ell > 2) = {np.mean(ell_s > 2):.2f}")
```

**About half the samples have a short length scale, and half have a long one.** Empirical Bayes picks a single point, so it has to throw one of the explanations away. Full Bayes uses both, and it's more honest about its uncertainty in places without data. When there are many hyperparameters or a lot of data, this gets expensive, and a more efficient sampler such as [HMC](../ch3/hamiltonian-monte-carlo.md) helps.

We've now seen how to define a GP, make predictions with it, and tune it. There's one more thing to see, and it's the reason GPs keep coming up in deep learning: [how they relate to neural networks](gps-and-neural-networks.md).
