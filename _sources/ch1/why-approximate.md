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

# 1.6 Why We Need Approximations

Bayesian inference is full of integrals, and for most models we can't solve them. The principle fits on one line, [Bayes' rule](bayes-rule.md). Computing that line is where most of the work goes.

It's a bit like a recipe that says "simmer until it tastes right." You know exactly what you're supposed to do. Doing it is what takes the time and the skill.

## Three integrals

So far, we've run into three calculations that need an integral.

| Calculation | Formula | Where it's used |
| --- | --- | --- |
| Normalizing constant (marginal likelihood) | $p(\mathcal{D}) = \int p(\mathcal{D} \mid \boldsymbol{\theta})\,p(\boldsymbol{\theta})\,d\boldsymbol{\theta}$ | Normalizing the posterior, [model selection](model-selection.md) |
| Posterior expectation | $\mathbb{E}[f(\boldsymbol{\theta}) \mid \mathcal{D}] = \int f(\boldsymbol{\theta})\,p(\boldsymbol{\theta} \mid \mathcal{D})\,d\boldsymbol{\theta}$ | Posterior means, credible intervals |
| Posterior prediction | $p(y \mid \mathcal{D}) = \int p(y \mid \boldsymbol{\theta})\,p(\boldsymbol{\theta} \mid \mathcal{D})\,d\boldsymbol{\theta}$ | Predicting new data |

**For any single $\boldsymbol{\theta}$, the unnormalized posterior $p(\mathcal{D} \mid \boldsymbol{\theta})\,p(\boldsymbol{\theta})$ is easy to compute. Integrating it over every $\boldsymbol{\theta}$ is the hard part.** With a [conjugate prior](conjugate-priors.md), these integrals have closed forms. With logistic regression or a neural network, they don't.

## Grid approximation: why not just add up lots of points?

The simplest idea is to lay a grid over the parameter space, compute the unnormalized posterior at each point, and add everything up. For the coin, which has just one parameter, 100 grid points are enough to match the exact posterior.

```{code-cell} python
import numpy as np
from scipy import stats

def grid_posterior(log_joint, grid):
    """Evaluate the unnormalized log posterior on a grid and rescale it to integrate to 1."""
    logp = log_joint(grid)
    p = np.exp(logp - logp.max())
    return p / (p.sum() * (grid[1] - grid[0]))
```

```{code-cell} python
n1, n0 = 7, 3                                        # 7 heads, 3 tails, uniform prior
log_joint = lambda th: n1 * np.log(th) + n0 * np.log(1 - th)
grid = np.linspace(0.001, 0.999, 100)
p_grid = grid_posterior(log_joint, grid)
exact = stats.beta.pdf(grid, 1 + n1, 1 + n0)
print(f"max abs error of the grid posterior: {np.max(np.abs(p_grid - exact)):.4f}")
print(f"posterior mean: grid={np.sum(grid * p_grid) * (grid[1] - grid[0]):.4f}, exact={(1 + n1) / (2 + n1 + n0):.4f}")
```

**The trouble is that the number of grid points grows exponentially with the number of parameters.** Here's what 100 points per axis adds up to.

```{code-cell} python
for D in [1, 2, 3, 10, 100]:
    print(f"D={D:>3}: 100 points per axis -> 10^{2 * D} grid points")
```

Ten parameters already call for $10^{20}$ points. Even a small neural network has tens of thousands of weights, so a grid is out of the question. And most of the points would be wasted anyway. In high dimensions, nearly all the posterior probability sits in a tiny part of the space, and almost every grid point lands somewhere the probability is close to zero.

## Approximate inference: so what do we do instead?

We approximate. There are two main approaches.

| Approach | Idea | Strength | Weakness |
| --- | --- | --- | --- |
| Sampling | Draw samples from the posterior and replace integrals with averages | Gets closer to the exact answer as you draw more | Can be slow |
| Variational inference | Pick a family of simple distributions and optimize to find the one closest to the posterior | Fast, and works with large models | Only as accurate as the family you picked |

**Unlike a grid, sampling puts its points where the probability is high, so it still works when there are many parameters.** With samples $\boldsymbol{\theta}_1, \dots, \boldsymbol{\theta}_S$ in hand, the posterior predictive is just an average.

$$
p(y \mid \mathcal{D}) \approx \frac{1}{S}\sum_{s=1}^{S} p(y \mid \boldsymbol{\theta}_s), \qquad \boldsymbol{\theta}_s \sim p(\boldsymbol{\theta} \mid \mathcal{D})
$$

That leaves one question: how do you draw samples from a posterior when you don't even know its normalizing constant? [Chapter 3](../ch3/index.md) answers it with Markov chain Monte Carlo (MCMC), which relies on a surprising fact. Run the right kind of Markov chain for long enough, and the states it visits follow the distribution you want. To see why that works, we first need to know what a [Markov chain](../ch2/index.md) is.
