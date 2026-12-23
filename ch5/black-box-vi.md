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

# 5.4.2 Black-Box Variational Inference

**Black-box variational inference (BBVI)** works with any model, as long as you can compute the value of its log joint. It never differentiates the model. It gets the gradient of the ELBO from something called the score function estimator.

Imagine looking for the top of a hill with a blindfold on. If you can feel the slope under your feet, just walk uphill. But what if all you have is an altimeter, which tells you how high you are and nothing else? Then you have to try a few spots around you and drift toward the higher ones. It's much slower, but it works even where there's no slope to feel. That's black-box VI.

## A gradient without differentiating the model

There's a handy identity, $\nabla_{\boldsymbol{\phi}} q = q\,\nabla_{\boldsymbol{\phi}}\log q$. It lets us write the gradient of an expectation as another expectation under $q$. **Apply it to the ELBO and you get the score function estimator, also known as REINFORCE.**

$$
\nabla_{\boldsymbol{\phi}}\mathcal{L} = \mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z})}\Big[\nabla_{\boldsymbol{\phi}}\log q_{\boldsymbol{\phi}}(\mathbf{z})\,\big(\log p(\mathbf{x}, \mathbf{z}) - \log q_{\boldsymbol{\phi}}(\mathbf{z})\big)\Big]
$$

The term $\nabla_{\boldsymbol{\phi}}\log q$ is called the **score function**. Here's how to read the formula. Draw samples from $q$. For each one, find the direction that would make it come up more often, and weight that direction by how good the sample was, $\log p - \log q$. Then average. We only use the value of $\log p$ and never its derivative, so the model can have discrete variables or parts you can't differentiate. The only derivative you need is that of $q$, which you chose yourself.

## So why isn't it used more?

**It's unbiased, but its variance is so high that, used as is, training hardly gets anywhere.** [Reparameterization](reparameterization.md) knows which way is uphill, because it has the gradient of $\log p$. The score function estimator has to guess the direction from a single number per sample.

### Lowering the variance with a baseline

The score function has an expected value of 0, $\mathbb{E}_q[\nabla_{\boldsymbol{\phi}}\log q] = \mathbf{0}$. So you can subtract any constant $c$ from the weight without changing the answer on average.

$$
\nabla_{\boldsymbol{\phi}}\mathcal{L} = \mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z})}\Big[\nabla_{\boldsymbol{\phi}}\log q_{\boldsymbol{\phi}}(\mathbf{z})\,\big(\log p(\mathbf{x}, \mathbf{z}) - \log q_{\boldsymbol{\phi}}(\mathbf{z}) - c\big)\Big]
$$

Set $c$ close to the average weight, and the variance drops a lot. In statistics this is called a **control variate**, and in reinforcement learning, a **baseline**. Instead of asking how good a sample was, you ask how much better than average it was.

```{code-cell} python
import numpy as np
from common import make_logistic_data, log_joint, grad_log_joint

def reparam_grad_mu(mu, sigma, X, y, eps):
    """Pathwise (reparameterization) estimator: uses d log p / dw directly for each sample."""
    return grad_log_joint(mu + sigma * eps, X, y)

def score_grad_mu(mu, sigma, X, y, eps, baseline=0.0):
    """Score function (REINFORCE) estimator: d log q / dmu * (log p - log q - baseline)."""
    W = mu + sigma * eps
    log_q = -0.5 * np.sum(eps**2, axis=1) - np.sum(np.log(sigma)) - np.log(2 * np.pi)
    f = log_joint(W, X, y) - log_q
    return (eps / sigma) * (f - baseline)[:, None]         # d log q / dmu = (w - mu) / sigma^2
```

We'll take the logistic regression from the [last section](reparameterization.md), fix the variational parameters at one point, and make 200,000 gradient estimates from a single sample each.

```{code-cell} python
X, y = make_logistic_data()
rng = np.random.default_rng(0)
mu, sigma = np.array([1.0, -0.5]), np.array([0.5, 0.5])
eps = rng.standard_normal((200000, 2))

g_rep = reparam_grad_mu(mu, sigma, X, y, eps)
g_sf = score_grad_mu(mu, sigma, X, y, eps)
W = mu + sigma * eps
f_mean = np.mean(log_joint(W, X, y) + 0.5 * np.sum(eps**2, axis=1) + np.sum(np.log(sigma)) + np.log(2 * np.pi))
g_cv = score_grad_mu(mu, sigma, X, y, eps, baseline=f_mean)

print("gradient of ELBO w.r.t. mu_1 (single-sample estimators)")
for name, g in [("reparameterization", g_rep), ("score function", g_sf), ("score function + baseline", g_cv)]:
    print(f"  {name:26s}: mean = {g[:, 0].mean():6.3f}, variance = {g[:, 0].var():9.2f}")
```

All three have a mean of about 4.5, so all three are unbiased. **But the variance is 9.5 with reparameterization and 2,215 with the score function, about 230 times larger. Subtracting a baseline brings it down to 54, which is still 6 times as large as reparameterization.** To get an equally accurate gradient, you'd need that many times more samples.

```{figure} ../figures/fig5_4_2a_gradient_variance.png
:alt: Histograms of single-sample gradient estimates with the same mean. Reparameterization is narrow, the score function is extremely wide, and adding a baseline falls in between
:width: 85%
```

:::{note}
The gap gets wider as the dimension goes up. So people use reparameterization for continuous variables, and save the score function estimator for cases with no other option, such as discrete variables. Policy gradient methods in reinforcement learning use it for the same reason: you can't differentiate the environment.
:::

We can now compute gradients for just about any model. The next question is what to do when there's [too much data to look at in one step](stochastic-and-amortized-vi.md).
