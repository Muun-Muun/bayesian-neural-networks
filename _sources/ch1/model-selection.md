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

# 1.5 Bayesian Model Selection

**Bayesian model selection** compares several models by their posterior probability, given the data. It's Bayes' rule one more time, applied to models instead of parameters.

Think of guessing someone's build from their clothes. One shirt fits closely, another is a little loose, and a third is so big that anyone could wear it. The huge one "fits" everybody, but that's exactly why it tells you nothing about its owner. A complicated model is like that. It can fit almost any data, so it doesn't get much credit for fitting yours.

## The marginal likelihood: how do we compare models?

For a candidate model $m$, the posterior probability is

$$
p(m \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid m)\,p(m)}{\sum_{m'} p(\mathcal{D} \mid m')\,p(m')}
$$

If all the models start out equally probable, the best one is simply the one with the largest $p(\mathcal{D} \mid m)$. **That number is the likelihood averaged over the prior, and it's called the marginal likelihood or the evidence.**

$$
p(\mathcal{D} \mid m) = \int p(\mathcal{D} \mid \boldsymbol{\theta}, m)\,p(\boldsymbol{\theta} \mid m)\,d\boldsymbol{\theta}
$$

We've seen it before, on the bottom of [Bayes' rule](bayes-rule.md). When we were estimating parameters, it was a constant we could ignore. When we compare models, it's the main thing we care about.

## Bayesian Occam's razor: why don't complex models win?

If you compare nested models by maximum likelihood, the one with more parameters never loses, because each model is judged after its parameters have been tuned to the data. The marginal likelihood doesn't tune anything. It averages over the whole prior.

**Probabilities have to add up to 1, so a model that can produce many different datasets can't give much probability to any one of them.** A simple model covers fewer datasets but gives each of those more. As a result, the evidence tends to favor the simplest model that still explains the data. This is **Bayesian Occam's razor**. You don't have to add a penalty for complexity, because it's already built in.

### Choosing the degree of a polynomial

Let's test this on polynomial regression. Give the weights a Gaussian prior $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \alpha^{-1}\mathbf{I})$ and assume the noise is $\mathcal{N}(0, \sigma^2)$. Then we can integrate the weights out exactly. With $\boldsymbol{\Phi}$ as the matrix of polynomial features, the marginal likelihood is

$$
p(\mathbf{y} \mid m) = \mathcal{N}\!\left(\mathbf{y} \mid \mathbf{0},\ \sigma^2\mathbf{I} + \alpha^{-1}\boldsymbol{\Phi}\boldsymbol{\Phi}^\top\right)
$$

```{code-cell} python
import numpy as np

def poly_features(x, degree):
    return np.vander(x, degree + 1, increasing=True)      # [1, x, x^2, ...]

def log_evidence(x, y, degree, alpha=1.0, sigma_sq=0.04):
    """
    Log marginal likelihood log p(y | degree) of Bayesian polynomial regression.
    The weights have prior N(0, I / alpha) and the noise has variance sigma_sq.
    Integrating out the weights gives y ~ N(0, sigma_sq I + Phi Phi^T / alpha).
    """
    Phi = poly_features(x, degree)
    C = sigma_sq * np.eye(len(x)) + Phi @ Phi.T / alpha
    sign, logdet = np.linalg.slogdet(C)
    return -0.5 * (y @ np.linalg.solve(C, y) + logdet + len(x) * np.log(2 * np.pi))

def max_log_likelihood(x, y, degree, sigma_sq=0.04):
    """For comparison: log-likelihood at the best-fitting weights. Never drops as the degree grows."""
    Phi = poly_features(x, degree)
    w = np.linalg.lstsq(Phi, y, rcond=None)[0]
    resid = y - Phi @ w
    return -0.5 * (resid @ resid / sigma_sq + len(x) * np.log(2 * np.pi * sigma_sq))
```

We'll draw 20 points from a quadratic and fit models of degree 0 through 7.

```{code-cell} python
rng = np.random.default_rng(1)
x = np.linspace(-1, 1, 20)
y = 0.5 - 1.0 * x + 1.5 * x**2 + rng.normal(0.0, 0.2, size=20)    # the truth is a quadratic

degrees = np.arange(0, 8)
log_ev = np.array([log_evidence(x, y, d) for d in degrees])
post = np.exp(log_ev - log_ev.max()); post /= post.sum()           # equal prior on every model
for d in degrees:
    print(f"degree {d}: max log-likelihood={max_log_likelihood(x, y, d):8.2f}, "
          f"log evidence={log_ev[d]:8.2f}, p(m | D)={post[d]:.3f}")
print(f"Bayes factor (degree 2 vs 3) = {np.exp(log_ev[2] - log_ev[3]):.1f}")
```

The maximum log-likelihood keeps creeping up, and degree 7 comes out on top. The log evidence peaks at degree 2 and falls from there, so the quadratic gets the most posterior probability, 0.64.

```{figure} ../figures/fig1_5a_model_selection.png
:alt: Left, polynomial fits of degree 1, 2, and 7 to 20 points. Right, the maximum likelihood keeps rising with degree while the evidence peaks at degree 2
:width: 100%
```

:::{note}
With this little data, neighboring degrees can trade places. Run the same experiment with a different random seed, and degree 3 sometimes edges out degree 2. So look at how big the difference is, not only at who came first.
:::

## Bayes factors: how big a difference is big enough?

The ratio of two marginal likelihoods is called the **Bayes factor**.

$$
B_{1,0} = \frac{p(\mathcal{D} \mid m_1)}{p(\mathcal{D} \mid m_0)}
$$

**Above 1, the data favors $m_1$, and the size tells you how strongly.** As a rule of thumb, anything under 3 is weak evidence, over 10 is strong, and over 100 is decisive. In our experiment, degree 2 beats degree 3 by a factor of 3.7. That's in its favor, but not enough to be sure. Between degree 2 and degree 1, on the other hand, the log evidence differs by more than 55, so the straight line is out.

## Bayesian model averaging: do you have to pick one?

If all you want is a good prediction, you don't need to choose a model at all. **You can average the predictions of all the models, weighted by their posterior probabilities. This is Bayesian model averaging (BMA).**

$$
p(y \mid \mathcal{D}) = \sum_{m} p(y \mid \mathcal{D}, m)\,p(m \mid \mathcal{D})
$$

It's the same idea as the [posterior predictive distribution](bayesian-inference.md), except that we're averaging over models as well as parameters. The prediction now reflects our doubt about which model is right.

:::{note}
The marginal likelihood is sensitive to the prior. Make a prior much wider than it needs to be, and the model's evidence drops. A wide prior is usually a safe choice for estimating parameters, but not for comparing models.
:::

Useful as it is, the marginal likelihood only has a closed form in special cases like this linear-Gaussian model. The next section is about what goes wrong everywhere else.
