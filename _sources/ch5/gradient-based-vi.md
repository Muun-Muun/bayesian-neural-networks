# 5.4 Gradient-Based Variational Inference

In **gradient-based VI**, the variational distribution $q_{\boldsymbol{\phi}}(\mathbf{z})$ has parameters $\boldsymbol{\phi}$. You estimate the gradient of the ELBO with Monte Carlo, and optimize with stochastic gradient ascent.

With [coordinate ascent](cavi.md), you have to derive the updates by hand for every new model, and if the model isn't conjugate, you can't use it at all. It's like a tailored suit: it fits beautifully, but it takes a lot of work. Gradient-based methods are more like buying off the rack. As long as you can compute the log joint $\log p(\mathbf{x}, \mathbf{z})$, the same recipe works for any model.

## What makes the gradient hard?

Here's what we want to maximize.

$$
\mathcal{L}(\boldsymbol{\phi}) = \mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z})}\big[\log p(\mathbf{x}, \mathbf{z}) - \log q_{\boldsymbol{\phi}}(\mathbf{z})\big]
$$

The expectation itself is easy to estimate: draw samples from $q$ and use [Monte Carlo](../ch3/monte-carlo.md). **It's the gradient that's hard. The parameters $\boldsymbol{\phi}$ are inside the distribution you're averaging over, so you can't simply move the derivative inside the expectation.**

$$
\nabla_{\boldsymbol{\phi}}\,\mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z})}\big[f(\mathbf{z})\big] \ne \mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z})}\big[\nabla_{\boldsymbol{\phi}} f(\mathbf{z})\big]
$$

As soon as you draw a sample $\mathbf{z}$, it's just a number. You've lost the information about how it would have changed if $\boldsymbol{\phi}$ had been a little different. There are two ways to deal with this.

| Section | Method | What it needs | Variance of the gradient |
| --- | --- | --- | --- |
| [5.4.1 The Reparameterization Trick](reparameterization.md) | Write the sample as a differentiable function of some noise | $\log p$ differentiable in $\mathbf{z}$, and a $q$ you can reparameterize | Low |
| [5.4.2 Black-Box VI](black-box-vi.md) | Weight the samples by the score function $\nabla_{\boldsymbol{\phi}}\log q$ | Only the value of $\log p$, so discrete variables are fine | High |

:::{note}
Both give unbiased estimates of the gradient. The difference is in the variance. High variance forces you to use a lower learning rate, and convergence slows down. So when you can use reparameterization, it's nearly always the better choice.
:::

We'll start with reparameterization, which is the basic tool for training Bayesian neural networks.
