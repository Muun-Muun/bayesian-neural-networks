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

# 6.3.3 Thompson Sampling

**Thompson sampling (TS)** draws one function from the posterior, and evaluates the point where that function is highest.

$$
\tilde{f} \sim p(f \mid \mathcal{D}_t), \qquad \mathbf{x}_{t+1} = \arg\max_{\mathbf{x} \in \mathcal{X}} \tilde{f}(\mathbf{x})
$$

Picture three slot machines, and you don't know which one pays best. For each machine, draw a number from what you currently believe about its chance of winning, and pull the one with the highest number. For a machine you've played a lot, your belief is narrow, so you draw about the same number every time. For one you've hardly played, your belief is wide, so now and then you draw a very high number. That's how the less-played machines get their turn. Nobody designed any exploration here. It comes from the uncertainty itself.

## Why can you trust a single sample?

**Thompson sampling picks each point with a probability equal to the posterior probability that it's the maximum.** Any single function you draw may be wrong, but how often you pick a point matches how much you believe in it.

$$
p(\mathbf{x}_{t+1} = \mathbf{x} \mid \mathcal{D}_t) = p(\mathbf{x}^\ast = \mathbf{x} \mid \mathcal{D}_t)
$$

Points that are likely to be the maximum get picked often, which is exploitation. Unlikely points get picked now and then, as long as their probability isn't zero, and that's exploration. For the same data, EI and UCB always pick the same point. Thompson sampling is a random rule, so it can pick a different one each time.

To draw a function from a GP, you need the joint distribution over all the candidate points. Take the [Cholesky decomposition](../ch4/predictions.md) of the posterior covariance and multiply it by standard normal noise. We'll use this function again later, so it's in `bo_common.py` too.

```{code-cell} python
def gp_sample(X, y, grid, rng, n=1, **gp_kw):
    """Draw n functions on the grid from the GP posterior."""
    mean, cov = gp_predict(X, y, grid, full_cov=True, **gp_kw)
    L = np.linalg.cholesky(cov + 1e-6 * np.eye(len(grid)))
    return mean + (L @ rng.standard_normal((len(grid), n))).T
```

```{code-cell} python
import numpy as np
from bo_common import forrester, bayes_opt, gp_sample

def thompson_rule(X, y, grid, rng):
    """Thompson sampling: draw one function and use its values as the scores."""
    return gp_sample(X, y, grid, rng)[0]
```

After observing four points, let's draw 2,000 functions and count where their maxima fall.

```{code-cell} python
rng = np.random.default_rng(0)
grid = np.linspace(0, 1, 201)[:, None]
X = np.array([[0.05], [0.35], [0.60], [0.95]])
y = forrester(X[:, 0])

for n_obs, (Xo, yo) in {4: (X, y), 5: (np.vstack([X, [[0.78]]]), np.append(y, forrester(0.78)))}.items():
    argmax = grid[np.argmax(gp_sample(Xo, yo, grid, rng, n=2000), axis=1), 0]
    print(f"{n_obs} observations: share of sampled maximizers in [0.70, 0.85] = {np.mean((argmax > 0.70) & (argmax < 0.85)):.0%}, "
          f"in [0.00, 0.30] = {np.mean(argmax < 0.30):.0%}")
```

```{figure} ../figures/fig6_3_3a_thompson.png
:alt: Left, five functions drawn from the posterior and the maximizer of each. Right, a histogram of 2,000 maximizers, which gather in the gaps between the observed points
:width: 95%
```

On the left are five sampled functions, with a triangle at each maximum. On the right is a histogram of all 2,000 maximum locations. That histogram is an estimate of $p(\mathbf{x}^\ast \mid \mathcal{D}_t)$, and Thompson sampling amounts to drawing the next point from it. **With only four points, just 3% of the maxima fall in $[0.70, 0.85]$, where the real peak is. Evaluate $x = 0.78$ once, and it jumps to 98%.** When the belief changes, so does how often each point gets picked.

## How well does it do?

**On the same problem, Thompson sampling reached the high peak in 88% of the runs, less than the 100% of EI.**

```{code-cell} python
f_max = forrester(grid[:, 0]).max()
best = np.array([bayes_opt(forrester, grid, thompson_rule, 3, 12, seed=s)[1].max() for s in range(50)])
print(f"Thompson sampling: global peak reached in {np.mean(best > f_max - 0.5):4.0%} of runs, mean regret = {np.mean(f_max - best):.3f}")
```

When you only get 12 evaluations, it's costly to hand one of them over entirely to a random function. A few unlucky samples, and that part of your budget is gone. With more evaluations, the cost matters less.

So why use it? There are two good reasons. First, if you can evaluate several points at the same time, just draw several functions, and you naturally get several different points. Second, all you need is a sample from the posterior, so the surrogate doesn't have to be a GP. A Bayesian neural network works too, as long as you can draw samples of its weights.

:::{note}
With $M$ candidates, drawing a function takes the Cholesky decomposition of an $M \times M$ covariance matrix, which costs $O(M^3)$. If you have many candidates, or want to optimize over a continuous space, you can approximate the function with a finite number of weights, using a method called random Fourier features, and sample those instead.
:::

:::{note}
Thompson (1933) came up with the idea while working on how to compare two treatments in a clinical trial.
:::

We've now seen four ways to pick the next point. Let's [put them side by side](comparing-acquisition-functions.md).
