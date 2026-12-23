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

# 5.2 Choosing a Variational Family

The **variational family** is the set of distributions you're willing to use as an approximation. A more flexible family can get closer to the posterior, but it's harder to optimize and costs more to compute.

It's like picking a tool to draw a portrait. A quick pencil outline is fast but rough. An oil painting looks far more like the person, and takes far longer. At the fast and rough end, we have the mean-field approximation.

## Mean field: the simplest choice

**The mean-field approximation assumes the hidden variables are independent in the posterior, and gives each one (or each group) its own distribution.**

$$
q(\mathbf{z}) = \prod_{j=1}^{J} q_j(\mathbf{z}_j)
$$

With $D$ variables, a full covariance takes $O(D^2)$ parameters, and mean field takes only $O(D)$. That's why it's the default for neural networks with millions of weights. The price is that it can't express any correlation between the variables.

## What does assuming independence cost you?

If the target is a correlated Gaussian $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$, you can work out the best mean-field approximation by hand. With the precision matrix $\boldsymbol{\Lambda} = \boldsymbol{\Sigma}^{-1}$, it's

$$
q_j(z_j) = \mathcal{N}\big(z_j \mid \mu_j,\ \Lambda_{jj}^{-1}\big)
$$

The means are exact. But look at the variance. It isn't $\Sigma_{jj}$, the marginal variance. It's $\Lambda_{jj}^{-1}$, the **conditional variance**, meaning the variance left over once you know all the other variables. **The stronger the correlation, the smaller that is compared with the marginal variance, so mean field makes you look more certain than you should be.** The [reverse KL](what-is-vi.md) punishes $q$ heavily for going outside the target. To fit an upright ellipse inside a tilted one, you have no choice but to shrink it.

```{code-cell} python
import numpy as np

def mean_field_gaussian(mu, Sigma, n_iter=2000):
    """Mean-field q(z) = prod_j N(z_j | m_j, 1/Lambda_jj) for the target N(mu, Sigma), by coordinate ascent."""
    Lam = np.linalg.inv(Sigma); D = len(mu)
    m = np.zeros(D)
    for _ in range(n_iter):
        for j in range(D):
            others = [k for k in range(D) if k != j]
            m[j] = mu[j] - Lam[j, others] @ (m[others] - mu[others]) / Lam[j, j]
    return m, 1.0 / np.diag(Lam)

def gaussian_entropy(cov):
    cov = np.atleast_2d(cov)
    return 0.5 * np.linalg.slogdet(2 * np.pi * np.e * cov)[1]
```

Let's check it on a two-dimensional Gaussian with variance 1 and correlation $\rho$.

```{code-cell} python
mu = np.array([1.0, -1.0])
print(" rho   true var   mean-field var   entropy gap")
for rho in [0.0, 0.5, 0.9, 0.99]:
    Sigma = np.array([[1.0, rho], [rho, 1.0]])
    m, v = mean_field_gaussian(mu, Sigma)
    gap = gaussian_entropy(Sigma) - gaussian_entropy(np.diag(v))
    print(f"{rho:4.2f}   {Sigma[0, 0]:8.3f}   {v[0]:14.3f}   {gap:11.3f}   (mean error {np.abs(m - mu).max():.1e})")
```

**The mean-field variance is exactly $1 - \rho^2$. At a correlation of 0.9, that's only 19% of the true variance, and at 0.99, it's 2%.** If you're using a Bayesian method because you want to know the uncertainty, and the uncertainty comes out far too small, that's a real problem. Keep it in mind whenever you look at mean-field results.

```{figure} ../figures/fig5_2a_mean_field.png
:alt: A target ellipse and its mean-field approximation for correlations 0, 0.5, and 0.9. As the correlation grows, the approximation shrinks to fit inside the tilted ellipse
:width: 100%
```

## Capturing correlations with a Gaussian

**Keep $q(\mathbf{z}) = \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$, and by changing the structure of the covariance you can choose how much flexibility to pay for.**

| Covariance | Number of parameters | What it can express |
| --- | --- | --- |
| Diagonal (mean field) | $2D$ | A mean and a variance for each variable |
| Diagonal plus low rank, $\mathrm{diag}(\mathbf{d}) + \mathbf{U}\mathbf{U}^\top$ | $2D + DR$ | Correlations along the $R$ main directions |
| Block diagonal | Depends on the block sizes | Correlations within a block, such as one layer of a network |
| Full, $\mathbf{L}\mathbf{L}^\top$ | $D + D(D+1)/2$ | Correlations between every pair |

For a full covariance, we use a lower triangular matrix $\mathbf{L}$ as the parameter, so the result is always positive definite. Still, a Gaussian has just one peak and is symmetric. If the posterior is skewed or has several peaks, you need something more flexible, such as a mixture or a normalizing flow.

:::{note}
In mean field, the individual factors don't have to be Gaussian. If the model has a conjugate structure, the best form for each factor comes out of the math by itself. That's what happens with coordinate ascent in the next section.
:::

Once you've chosen a family, you have to maximize the ELBO within it. We'll start with the classic method for mean field, [coordinate ascent](cavi.md).
