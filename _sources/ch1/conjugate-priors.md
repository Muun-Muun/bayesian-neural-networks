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

# 1.3 Conjugate Priors

A prior is **conjugate** to a likelihood if the posterior comes out as the same kind of distribution as the prior. Finding the posterior then takes nothing more than updating a few numbers.

Think of keeping a budget. If your running balance and today's receipts are in the same format, you add them up and you're done. If they aren't, you have to work everything out again from scratch each time.

## Conjugacy: why does the posterior keep its shape?

Go back to the [coin example](bayesian-inference.md). The likelihood was $\theta^{N_1}(1 - \theta)^{N_0}$ and the beta prior was $\theta^{a-1}(1 - \theta)^{b-1}$. As functions of $\theta$, they have the same form. **When the prior has the same form as the likelihood, multiplying them keeps that form, and only the exponents change.** In general, if the prior belongs to a family $\mathcal{F}$ and the posterior always lands in $\mathcal{F}$ too, the prior is conjugate to that likelihood.

These are the pairs you'll meet most often.

| Likelihood | Unknown | Conjugate prior | How the posterior updates |
| --- | --- | --- | --- |
| Bernoulli, binomial | Success probability $\theta$ | Beta $\mathrm{Beta}(a, b)$ | $a + N_1,\ b + N_0$ |
| Categorical, multinomial | Category probabilities $\boldsymbol{\theta}$ | Dirichlet $\mathrm{Dir}(\boldsymbol{\alpha})$ | $\alpha_k + N_k$ |
| Gaussian, known variance | Mean $\mu$ | Gaussian | Add the precisions |
| Gaussian, known mean | Variance $\sigma^2$ | Inverse gamma | Add the count and the sum of squares |
| Gaussian | Mean and variance | Normal-inverse-gamma | Both of the above together |
| Poisson | Rate $\lambda$ | Gamma | Add the total count and the number of observations |

:::{note}
All of these likelihoods belong to the exponential family. For that family, a handful of sufficient statistics sums up all the data, a conjugate prior always exists, and the posterior comes from adding those statistics to the prior's parameters.
:::

## More than two outcomes: the Dirichlet-multinomial model

A die has more than two outcomes. For $K$ outcomes we use the **Dirichlet distribution**, which extends the beta distribution to $K$ probabilities. If category $k$ came up $N_k$ times, the posterior and its mean are

$$
p(\boldsymbol{\theta} \mid \mathcal{D}) = \mathrm{Dir}(\boldsymbol{\theta} \mid \alpha_1 + N_1, \dots, \alpha_K + N_K), \qquad \mathbb{E}[\theta_k \mid \mathcal{D}] = \frac{\alpha_k + N_k}{\sum_j (\alpha_j + N_j)}
$$

**A category you've never seen still gets some probability, thanks to its pseudo-count $\alpha_k$.** If you've worked with n-gram language models, you may know the trick of adding 1 to every count so that unseen combinations don't get zero probability. That's this posterior mean with $\alpha_k = 1$.

## Precision-weighted averages: updating a Gaussian mean

Now let's estimate the mean $\mu$ of a Gaussian whose variance $\sigma^2$ we already know. With a prior $\mathcal{N}(\mu \mid m_0, \tau_0^2)$ and data $y_1, \dots, y_N$ with average $\bar y$, the posterior is Gaussian too.

$$
p(\mu \mid \mathcal{D}) = \mathcal{N}(\mu \mid m_N, \tau_N^2), \qquad \frac{1}{\tau_N^2} = \frac{1}{\tau_0^2} + \frac{N}{\sigma^2}, \qquad m_N = \tau_N^2\left(\frac{m_0}{\tau_0^2} + \frac{N\bar y}{\sigma^2}\right)
$$

One over the variance is called the **precision**. **The posterior precision is the prior's precision plus the data's. The posterior mean is an average of the prior mean and the sample mean, weighted by those precisions.** Each new data point adds $1/\sigma^2$ to the precision, so the posterior keeps getting narrower, and its mean moves away from the prior mean and toward the sample mean.

```{code-cell} python
import numpy as np

def gaussian_posterior(m0, tau0_sq, sigma_sq, y):
    """
    Gaussian model with unknown mean mu and known variance sigma_sq.
    Returns the posterior N(m_N, tau_N_sq) of mu from the prior N(m0, tau0_sq) and data y.
    """
    N = len(y)
    prec = 1.0 / tau0_sq + N / sigma_sq                    # precisions add
    tau_N_sq = 1.0 / prec
    m_N = tau_N_sq * (m0 / tau0_sq + np.sum(y) / sigma_sq) # precision-weighted average
    return m_N, tau_N_sq

def dirichlet_posterior(alpha, counts):
    """Posterior Dir(alpha + counts) from a Dirichlet prior and category counts."""
    return np.asarray(alpha) + np.asarray(counts)
```

The true mean here is 3, but we'll start from a prior that's off on purpose, $\mathcal{N}(0, 1)$.

```{code-cell} python
rng = np.random.default_rng(0)
y = rng.normal(3.0, 2.0, size=50)          # true mean 3, standard deviation 2

for n in [0, 1, 5, 50]:
    m, t2 = gaussian_posterior(m0=0.0, tau0_sq=1.0, sigma_sq=4.0, y=y[:n])
    ybar = y[:n].mean() if n > 0 else float("nan")
    print(f"N={n:>2}: sample mean={ybar:5.2f}, posterior mean={m:.2f}, posterior std={np.sqrt(t2):.2f}")
```

With a single data point, the prior still dominates and the posterior mean only gets to 0.65. By 50 points it's at 3.02. The prior was wrong, and the data corrected it. Meanwhile the posterior standard deviation has dropped from 1.00 to 0.27.

```{figure} ../figures/fig1_3a_gaussian_update.png
:alt: The posterior over the mean moves from the prior at 0 toward the true mean 3 and gets narrower as the data grows from 1 to 50 points
:width: 85%
```

Here's the die, using the other function.

```{code-cell} python
counts = np.array([3, 1, 0, 2, 1, 3])      # how often each face came up in 10 rolls
alpha_post = dirichlet_posterior(np.ones(6), counts)
print("MLE           :", np.round(counts / counts.sum(), 3))
print("posterior mean:", np.round(alpha_post / alpha_post.sum(), 3))
```

Three never came up in 10 rolls, but the posterior mean gives it a probability of about 0.06 instead of zero.

:::{note}
You'll see the precision-weighted average again. The [Kalman filter](../ch8/kalman-filter.md) in Chapter 8 repeats this same update at every time step, blending a prediction with a new measurement.
:::

## What if there's no conjugate prior?

**Most models don't have a conjugate prior, and then the posterior has no closed form.** Logistic regression is already one of them. Its likelihood is a product of sigmoid functions, and multiplying that by a Gaussian prior doesn't give any distribution with a name. Neural networks are far beyond that.

There's also a risk in choosing a conjugate prior only because the math is easy: it may not say what you actually believe. Mixing several conjugate priors gives you a bit more flexibility. For most models, though, we end up needing approximations such as sampling ([Chapter 3](../ch3/index.md)) or variational inference ([Chapter 5](../ch5/index.md)).

So how much does the choice of prior matter, and how should you make it? That's the next section.
