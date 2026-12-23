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

# 6.2 Surrogate Models

A **surrogate model** is a probabilistic model of the whole objective function, fitted to the observations so far. At every point, it gives you a prediction and tells you how far you can trust it.

Think of a weather forecast. You can't try out tomorrow's weather in advance, but the forecast says "70% chance of rain," which is a prediction and its uncertainty in one, and you use it to decide about the umbrella. In Bayesian optimization, the surrogate is the forecast, and the acquisition function is your rule for taking the umbrella. If the forecast is bad, even the best rule won't keep you dry.

## What do you need from a surrogate?

**It has to tell you how uncertain it is, not only its best guess, and it has to be cheap to update after each new observation.** A model with only a mean can't tell you which places are still unknown, so you can't explore.

### Gaussian processes

The most popular surrogate is a [Gaussian process](../ch4/what-is-a-gp.md). Given the observations $\mathcal{D}_t$, the posterior at any point $\mathbf{x}$ is a Gaussian with a closed form.

$$
\mu_t(\mathbf{x}) = \mathbf{k}_t(\mathbf{x})^\top(\mathbf{K}_t + \sigma^2\mathbf{I})^{-1}\mathbf{y}_t, \qquad \sigma_t^2(\mathbf{x}) = K(\mathbf{x}, \mathbf{x}) - \mathbf{k}_t(\mathbf{x})^\top(\mathbf{K}_t + \sigma^2\mathbf{I})^{-1}\mathbf{k}_t(\mathbf{x})
$$

It's a good match for the job. The weakness of a GP is its $O(N^3)$ cost, and that hardly matters with tens or hundreds of observations. Its strength is honest uncertainty from little data, and that's just what we need. For the kernel, a common choice is the [Matérn kernel](../ch4/stationary-kernels.md), which can handle functions less smooth than RBF assumes.

### Other options

Sometimes a GP isn't a good fit. You might have a categorical input, such as which optimizer to use, or many dimensions, or thousands of observations.

| Surrogate | Where the uncertainty comes from | Good for |
| --- | --- | --- |
| Gaussian process | A closed-form posterior | Continuous inputs, few dimensions, few observations |
| Random forest | Disagreement between the trees | Categorical or conditional inputs |
| Bayesian neural network | A posterior over the weights | Many observations, many dimensions |
| Tree-structured Parzen estimator | Ratio of the densities of good and bad points | Categorical or conditional inputs, many observations |

The **tree-structured Parzen estimator (TPE)** comes at the problem from the other side. Instead of modeling $p(y \mid \mathbf{x})$, it splits the observations into the top performers and the rest, estimates the density of the inputs in each group, $\ell(\mathbf{x})$ and $g(\mathbf{x})$, and picks points where $\ell(\mathbf{x})/g(\mathbf{x})$ is large. You'll find it in many hyperparameter tuning tools.

## What if the surrogate is wrong?

**When the assumptions of the surrogate don't fit the real function, its uncertainty is off too, and you end up spending evaluations in the wrong places with full confidence.** For a GP, the assumption that matters most is the length scale $\ell$ of the kernel. Here are the same five points, fitted with three different length scales.

```{figure} ../figures/fig6_2a_lengthscale.png
:alt: The same five points with three length scales. Too short, and the model knows nothing between points. Too long, and it's confident about a hill that doesn't exist
:width: 100%
```

If the length scale is too short, the model claims to know nothing as soon as you step away from a point. It learns nothing about the gaps, so you're almost back to random search. If it's too long, the model is nearly certain about one smooth curve through all five points. In the right-hand panel, the tall hill near $x = 0.2$ doesn't exist, and yet the band is too thin to see. A model that's wrong and sure of itself is the most dangerous kind.

### Letting the data choose the length scale

We can use the marginal likelihood from [Section 4.3.3](../ch4/marginal-likelihood.md) to choose the length scale from data. In each round, we'll take a list of candidate length scales, pick the one with the highest log marginal likelihood, and refit the surrogate.

```{code-cell} python
import numpy as np
from bo_common import forrester, rbf, gp_predict, bayes_opt, acq_rule

def log_marginal(X, y, ell, noise_var=1e-6):
    """Log marginal likelihood of the standardized observations."""
    z = (y - y.mean()) / (y.std() + 1e-9)
    L = np.linalg.cholesky(rbf(X, X, ell) + noise_var * np.eye(len(X)))
    a = np.linalg.solve(L, z)
    return -0.5 * a @ a - np.sum(np.log(np.diag(L))) - 0.5 * len(X) * np.log(2 * np.pi)

def fitted_rule(acq, ells=np.geomspace(0.03, 1.0, 15)):
    """In every round, pick the length scale with the highest marginal likelihood and refit the surrogate."""
    def rule(X, y, grid, rng):
        ell = ells[np.argmax([log_marginal(X, y, e) for e in ells])]
        mean, std = gp_predict(X, y, grid, ell=ell)
        return acq(mean, std, y.max())
    return rule
```

```{code-cell} python
grid = np.linspace(0, 1, 201)[:, None]
f_max = forrester(grid[:, 0]).max()
optimistic = lambda mean, std, best: mean + 2 * std

rules = {"ell = 0.03 (too short)": acq_rule(optimistic, ell=0.03),
         "ell = 0.15": acq_rule(optimistic, ell=0.15),
         "ell = 0.60 (too long)": acq_rule(optimistic, ell=0.60),
         "ell fitted each step": fitted_rule(optimistic)}
for name, rule in rules.items():
    best = np.array([bayes_opt(forrester, grid, rule, 3, 12, seed=s)[1].max() for s in range(50)])
    print(f"{name:24s}: global peak reached in {np.mean(best > f_max - 0.5):4.0%} of runs, mean regret = {np.mean(f_max - best):.3f}")
```

**Fix the length scale too long, and only 78% of the runs reach the high peak. Refit it in every round, and it's 98%, the best of the four.** The short length scale does fairly well here, at 94%, because this is an easy problem: with 15 evaluations, you can cover most of a one-dimensional interval. In higher dimensions you can't cover everything, and a length scale that's too short costs you a lot more.

:::{note}
Early on, with only three or four observations, you can't fully trust the length scale from the marginal likelihood either. As we saw in [Section 4.4.1](../ch4/hyperparameters.md), it can have more than one peak. So instead of settling on one value, people sometimes draw several from the posterior and average the acquisition function over them.
:::

Now that we have a forecast, we need a rule for acting on it: the [acquisition function](acquisition-functions.md).
