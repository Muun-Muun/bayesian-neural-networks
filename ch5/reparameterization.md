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

# 5.4.1 The Reparameterization Trick

The **reparameterization trick** writes a sample from the variational distribution as a differentiable function of some noise that doesn't depend on the parameters. That lets you push the gradient of the ELBO right through the sample.

Picture a game where you roll a die, double the number, and add 3. The result is random, but all the randomness is in the die. The rule, "double it and add 3," is fixed. So whatever you rolled, you can say exactly how the result would change if you tweaked the rule. Reparameterization splits sampling in the same way, into a die and a rule.

## How do you differentiate a sample?

You can draw from a Gaussian $q_{\boldsymbol{\phi}}(\mathbf{z}) = \mathcal{N}(\boldsymbol{\mu}, \mathrm{diag}(\boldsymbol{\sigma}^2))$ like this.

$$
\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})
$$

**Now the expectation is over $p(\boldsymbol{\epsilon})$, which has nothing to do with $\boldsymbol{\phi}$, so the derivative can go inside.**

$$
\nabla_{\boldsymbol{\phi}}\,\mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z})}\big[f(\mathbf{z})\big] = \mathbb{E}_{p(\boldsymbol{\epsilon})}\big[\nabla_{\boldsymbol{\phi}} f(\boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon})\big] = \mathbb{E}_{p(\boldsymbol{\epsilon})}\left[\nabla_{\mathbf{z}} f(\mathbf{z})\,\frac{\partial\mathbf{z}}{\partial\boldsymbol{\phi}}\right]
$$

Draw a few values of $\boldsymbol{\epsilon}$, take the average, and you have an unbiased estimate of the gradient. It's also called the **pathwise gradient estimator**, because you differentiate along the path the sample took. And since it uses the gradient $\nabla_{\mathbf{z}} f$ itself, it knows which direction makes $f$ larger.

### The gradients for a Gaussian

For a diagonal Gaussian, the entropy has a closed form, $\mathbb{H}[q] = \sum_d \log\sigma_d + \text{const}$. Each $\sigma_d$ has to be positive, so we use $\log\sigma_d$ as the parameter. Then the gradients of the ELBO are

$$
\nabla_{\boldsymbol{\mu}}\mathcal{L} = \mathbb{E}_{\boldsymbol{\epsilon}}\big[\nabla_{\mathbf{z}}\log p(\mathbf{x}, \mathbf{z})\big], \qquad
\nabla_{\log\boldsymbol{\sigma}}\mathcal{L} = \mathbb{E}_{\boldsymbol{\epsilon}}\big[\nabla_{\mathbf{z}}\log p(\mathbf{x}, \mathbf{z}) \odot \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}\big] + \mathbf{1}
$$

The mean moves toward higher joint probability. The $\mathbf{1}$ at the end of the second gradient comes from the entropy, and it pushes the distribution to widen. The width settles where that push balances the pull toward high probability.

## Trying it on Bayesian logistic regression

With logistic regression, the prior is Gaussian but the likelihood isn't conjugate to it, so the posterior has no closed form. It's about the simplest model where coordinate ascent doesn't work directly.

$$
\mathbf{w} \sim \mathcal{N}(\mathbf{0}, 4\mathbf{I}), \qquad y_n \sim \mathrm{Ber}\big(\sigma(\mathbf{w}^\top\mathbf{x}_n)\big)
$$

We'll use a few functions again in later sections, so save this first block as {download}`common.py`. It makes the data, computes the log joint and its gradient, and defines the Adam optimizer.

```{code-cell} python
import numpy as np

def make_logistic_data(N=40, seed=5):
    """Logistic regression data with 2D inputs (no bias). The true weights are (2, -1)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N, 2))
    y = (rng.uniform(size=N) < 1 / (1 + np.exp(-X @ np.array([2.0, -1.0])))).astype(float)
    return X, y

def log_joint(W, X, y, prior_var=4.0):
    """log p(y, w) = log likelihood + log prior. W has shape (S, 2), so it handles many samples at once."""
    logits = W @ X.T
    loglik = np.sum(y * logits - np.logaddexp(0, logits), axis=1)
    return loglik - 0.5 * np.sum(W**2, axis=1) / prior_var - np.log(2 * np.pi * prior_var)

def grad_log_joint(W, X, y, prior_var=4.0):
    p = 1 / (1 + np.exp(-(W @ X.T)))
    return (y - p) @ X - W / prior_var

class Adam:
    def __init__(self, lr=0.05, b1=0.9, b2=0.999):
        self.lr, self.b1, self.b2, self.m, self.v, self.t = lr, b1, b2, 0.0, 0.0, 0
    def step(self, g):
        """Return the update for a step uphill along the gradient g."""
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g**2
        return self.lr * (self.m / (1 - self.b1**self.t)) / (np.sqrt(self.v / (1 - self.b2**self.t)) + 1e-8)
```

With that in place, reparameterized VI takes only a few more lines.

```{code-cell} python
import numpy as np
from common import make_logistic_data, log_joint, grad_log_joint, Adam

def elbo_and_grad(mu, log_sigma, X, y, eps):
    """Reparameterization: w = mu + sigma * eps. Monte Carlo estimates of the ELBO and its gradient with respect to (mu, log sigma)."""
    sigma = np.exp(log_sigma)
    W = mu + sigma * eps                                   # (S, D)
    entropy = np.sum(log_sigma) + 0.5 * len(mu) * (1 + np.log(2 * np.pi))
    elbo = np.mean(log_joint(W, X, y)) + entropy
    G = grad_log_joint(W, X, y)                            # d log p / dw
    g_mu = G.mean(0)                                       # dw/dmu = 1
    g_ls = (G * sigma * eps).mean(0) + 1.0                 # dw/dlog sigma = sigma * eps, and the gradient of the entropy is 1
    return elbo, g_mu, g_ls

def fit_reparam_vi(X, y, n_steps=1500, n_samples=5, lr=0.05, seed=0):
    rng = np.random.default_rng(seed); D = X.shape[1]
    params = np.zeros(2 * D); opt = Adam(lr); trace = []
    for _ in range(n_steps):
        elbo, g_mu, g_ls = elbo_and_grad(params[:D], params[D:], X, y, rng.standard_normal((n_samples, D)))
        params = params + opt.step(np.concatenate([g_mu, g_ls]))
        trace.append(elbo)
    return params[:D], np.exp(params[D:]), np.array(trace)
```

We'll train on 40 data points for 1,500 steps, using 5 samples to estimate the gradient at each step.

```{code-cell} python
X, y = make_logistic_data()
mu, sigma, trace = fit_reparam_vi(X, y)
print(f"posterior mean = ({mu[0]:.3f}, {mu[1]:.3f}), std = ({sigma[0]:.3f}, {sigma[1]:.3f})")
for lo, hi in [(0, 10), (90, 100), (450, 500), (1400, 1500)]:
    print(f"steps {lo + 1:4d}-{hi:4d}: average ELBO estimate = {trace[lo:hi].mean():8.3f}")
```

**The ELBO estimate climbs from $-31$ to about $-20$ in the first 100 steps, and hardly changes after that.** The small ups and downs are Monte Carlo noise, since each estimate uses only 5 samples. The posterior mean, $(2.32, -0.79)$, is near the weights that generated the data, $(2, -1)$. The standard deviations of around 0.45 are the uncertainty that remains after seeing 40 data points.

```{figure} ../figures/fig5_4_1a_reparam_elbo.png
:alt: Left, the ELBO rises quickly in the first 100 steps and then levels off. Right, contours of the exact posterior and the mean-field approximation, with the true weights inside both
:width: 100%
```

:::{note}
In real code, you don't derive gradients by hand. You leave that to automatic differentiation in PyTorch or JAX. Just write `z = mu + sigma * eps`, and backpropagation does the rest. Apply this to the weights of a neural network and you have Bayes by Backprop, which we'll get to in [Chapter 7](../ch7/bayes-by-backprop.md).
:::

## What if it isn't Gaussian?

**You can reparameterize any distribution whose samples can be written as fixed noise passed through a differentiable function.** Location-scale distributions, such as the Gaussian, Laplace, and logistic, use $z = \mu + \sigma\epsilon$. If the [inverse CDF](../ch3/simple-distributions.md) is differentiable, you can transform a uniform random number. For the gamma and beta distributions, there are methods based on implicit differentiation. Discrete distributions are the problem, because their samples jump rather than change smoothly with the parameters. For those, you can use a continuous relaxation such as Gumbel-softmax, or the [method in the next section](black-box-vi.md).
