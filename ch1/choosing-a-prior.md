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

# 1.4 Choosing a Prior

Choosing a prior means writing down, as a distribution, what you know about a parameter before you see any data. It can also mean writing down that you don't know much. No part of Bayesian statistics gets criticized more often, and when it's done well, few parts help more.

Imagine a new restaurant with only three reviews, all of them bad. You probably wouldn't conclude that 0% of its customers will ever be happy. You have a rough idea of how restaurants usually do, so three reviews don't move you very far. That rough idea is your prior. By the end of this section, we'll learn it from the data of other restaurants.

## How much does the prior change the result?

Let's try three priors on the [coin example](bayesian-inference.md): a uniform prior, where every value is equally plausible; the Jeffreys prior, which we'll get to in a moment; and $\mathrm{Beta}(20, 20)$, which strongly believes the coin is close to fair.

```{code-cell} python
import numpy as np
from scipy import stats, optimize
from scipy.special import betaln

def posterior_mean(a, b, n1, n):
    return (a + n1) / (a + b + n)
```

```{code-cell} python
priors = {"uniform Beta(1, 1)": (1, 1), "Jeffreys Beta(0.5, 0.5)": (0.5, 0.5), "strong Beta(20, 20)": (20, 20)}
for n1, n in [(7, 10), (700, 1000)]:
    print(f"{n1}/{n} heads")
    for name, (a, b) in priors.items():
        print(f"  {name:24s} {posterior_mean(a, b, n1, n):.3f}")
```

**With little data, the prior can change the answer a lot. With plenty of data, all three end up in nearly the same place.** After 10 flips, the posterior means range from 0.54 to 0.68. After 1,000, they're all between 0.69 and 0.70. The strong prior is worth 40 pseudo-counts, which outweighs 10 real flips but not 1,000.

:::{note}
Neural networks often have more parameters than data points, so the prior keeps mattering even when the dataset is large. In fact, if you've ever used weight decay, you've used a prior: it amounts to a Gaussian prior on the weights.
:::

## Noninformative priors: what if you know nothing?

If you have no prior knowledge, or don't want it to influence the result, you'd like a prior that says as little as possible. A uniform prior seems like the obvious choice, but it has a catch: it depends on how you write the parameter. A prior that's uniform over a probability $\theta$ isn't uniform over the odds $\theta/(1-\theta)$.

**The Jeffreys prior gives you the same conclusion no matter how you write the parameter.** It's proportional to the square root of the Fisher information.

$$
p(\theta) \propto \sqrt{F(\theta)}, \qquad F(\theta) = -\mathbb{E}\!\left[\frac{\partial^2}{\partial\theta^2}\log p(y \mid \theta)\right]
$$

For the Bernoulli model, $F(\theta) = 1/(\theta(1 - \theta))$, so the Jeffreys prior is $\mathrm{Beta}(1/2, 1/2)$. That's the second prior in the results above.

Another approach is the **maximum entropy prior**. Take everything you do know, such as a range or an average, and among all the distributions that fit, pick the one with the highest entropy. It's the one that assumes the least beyond what you told it. If you only know the range, you get a uniform distribution. If you know the mean and variance, you get a Gaussian.

:::{note}
No prior is completely free of information. That's why many people now use **weakly informative priors**, which are wide enough to rule out only the absurd values.
:::

## Hierarchical priors: can we learn the prior from data?

Say there are $J$ restaurants, and restaurant $j$ has $N_j$ likes out of $n_j$ reviews. We want its true satisfaction rate $\theta_j$. If we treat each restaurant separately, the ones with few reviews get wildly unreliable estimates. If we lump them all together, we lose the differences between them.

**A hierarchical model sits in between. It assumes that all the rates come from one shared distribution, and it puts a prior on the parameters of that distribution too.**

$$
\boldsymbol{\xi} \sim p(\boldsymbol{\xi}), \qquad \theta_j \mid \boldsymbol{\xi} \sim \mathrm{Beta}(a, b), \qquad N_j \mid \theta_j \sim \mathrm{Bin}(n_j, \theta_j), \qquad \boldsymbol{\xi} = (a, b)
$$

Since $\boldsymbol{\xi}$ holds the parameters of a prior, it's called a **hyperparameter**. Every restaurant's data helps estimate it, and the prior we get from it then helps estimate every restaurant. In effect, the restaurants share information through $\boldsymbol{\xi}$.

### Empirical Bayes

Finding the full posterior of the hyperparameters takes work. A simpler option is to pick the single value that makes the marginal likelihood as large as possible. This is **empirical Bayes**.

$$
\hat{\boldsymbol{\xi}} = \underset{\boldsymbol{\xi}}{\operatorname{argmax}}\ p(\mathcal{D} \mid \boldsymbol{\xi}) = \underset{\boldsymbol{\xi}}{\operatorname{argmax}} \prod_{j=1}^{J} \int \mathrm{Bin}(N_j \mid n_j, \theta_j)\,\mathrm{Beta}(\theta_j \mid a, b)\,d\theta_j
$$

For the beta-binomial model, each integral works out to a ratio of beta functions, $B(a + N_j,\ b + n_j - N_j)/B(a, b)$, times a constant that doesn't depend on $a$ or $b$. Let's make up 12 restaurants with anywhere from 3 to 400 reviews.

```{code-cell} python
def neg_log_marginal(log_ab, n1, n):
    """Negative log marginal likelihood, up to a constant: theta_j ~ Beta(a, b), n1_j ~ Bin(n_j, theta_j)."""
    a, b = np.exp(log_ab)
    return -np.sum(betaln(a + n1, b + n - n1) - betaln(a, b))

def empirical_bayes(n1, n):
    """Estimate the prior's parameters (a, b) by maximizing the marginal likelihood."""
    res = optimize.minimize(neg_log_marginal, x0=np.zeros(2), args=(n1, n), method="Nelder-Mead")
    return np.exp(res.x)
```

```{code-cell} python
rng = np.random.default_rng(1)
J = 12
theta_true = rng.beta(8.0, 12.0, size=J)                          # true satisfaction rates
n = np.array([3, 5, 8, 10, 15, 20, 30, 50, 80, 120, 200, 400])    # number of reviews
n1 = rng.binomial(n, theta_true)                                  # number of likes

a_hat, b_hat = empirical_bayes(n1, n)
mle = n1 / n
shrunk = posterior_mean(a_hat, b_hat, n1, n)
print(f"estimated prior: Beta({a_hat:.1f}, {b_hat:.1f}), prior mean={a_hat / (a_hat + b_hat):.3f}")
print(f"{'reviews':>7} {'likes':>5} {'MLE':>6} {'shrunk':>6} {'true':>6}")
for j in [0, 1, 5, 11]:
    print(f"{n[j]:>7} {n1[j]:>5} {mle[j]:>6.3f} {shrunk[j]:>6.3f} {theta_true[j]:>6.3f}")
print(f"RMSE: MLE={np.sqrt(np.mean((mle - theta_true)**2)):.3f}, shrunk={np.sqrt(np.mean((shrunk - theta_true)**2)):.3f}")
```

The restaurant with three reviews and no likes gets a rate of 0 on its own. The hierarchical model says 0.30, and the truth is 0.40. The restaurant with 400 reviews barely moves, from 0.320 to 0.321. **The less data a group has, the more its estimate gets pulled toward the overall average. This is called shrinkage.** Overall, the root mean square error (RMSE) falls by almost half, from 0.144 to 0.076.

```{figure} ../figures/fig1_4a_shrinkage.png
:alt: Estimated satisfaction for 12 restaurants. Those with few reviews are pulled strongly toward the prior mean, and those with many reviews barely move
:width: 90%
```

:::{note}
Empirical Bayes uses the data twice, once to set the prior and once to get the posterior, so it isn't strictly Bayesian. It ignores the uncertainty in the hyperparameters. With many groups, it's usually a good approximation.
:::

We just used the marginal likelihood to choose a prior. We can use it to choose a whole model, too.
