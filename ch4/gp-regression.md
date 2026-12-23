# 4.3 GP Regression

**Gaussian process regression** puts a Gaussian process prior on the function and assumes that the observation noise is Gaussian too. When both are Gaussian, the posterior is another Gaussian process, so we get the exact predictive distribution, with no approximation.

In [Section 1.6](../ch1/why-approximate.md), we said it's rare to be able to compute a posterior exactly. This is one of those rare cases. The prior is Gaussian and the likelihood is Gaussian, so the joint distribution is Gaussian, and if you condition a Gaussian on part of itself, you get another Gaussian. It's the Gaussian-Gaussian update from [conjugate priors](../ch1/conjugate-priors.md), done for a whole function at once.

## The model

**Assume the function $f$ was drawn from a Gaussian process, and that each observation is the function value plus some Gaussian noise.**

$$
f \sim \mathcal{GP}(0, K), \qquad y_n = f(\mathbf{x}_n) + \epsilon_n, \qquad \epsilon_n \sim \mathcal{N}(0, \sigma_y^2)
$$

Integrate out the function values, and the distribution of the observations $\mathbf{y}$ comes right out.

$$
p(\mathbf{y} \mid X) = \mathcal{N}(\mathbf{y} \mid \mathbf{0}, \mathbf{K}_{X,X} + \sigma_y^2\mathbf{I})
$$

Prediction, model comparison, and hyperparameter learning all follow from this one line.

| Section | What it covers | Key idea |
| --- | --- | --- |
| [4.3.1 Making Predictions](predictions.md) | The predictive mean and variance, and how to compute them | Conditioning a Gaussian |
| [4.3.2 Weight Space and Function Space](weight-space.md) | How GPs relate to Bayesian linear regression | $K = \boldsymbol{\phi}^\top\boldsymbol{\Sigma}_w\boldsymbol{\phi}$ |
| [4.3.3 The Marginal Likelihood](marginal-likelihood.md) | Balancing data fit and complexity, and the $O(N^3)$ cost | $\log p(\mathbf{y} \mid X)$ |

:::{note}
For now, we'll assume the kernel's hyperparameters (length scale, signal variance, and noise variance) are given. [Section 4.4](learning-the-kernel.md) shows how to get them from data.
:::

First up: given some training data, how do we predict the function at a new input?
