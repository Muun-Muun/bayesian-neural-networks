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

# 6.3.2 Upper Confidence Bound

The **upper confidence bound (UCB)** is the predicted mean plus $\beta$ times the standard deviation. It scores each point by how good it could be if you're optimistic.

$$
\alpha_{\mathrm{UCB}}(\mathbf{x}) = \mu_t(\mathbf{x}) + \beta_t\,\sigma_t(\mathbf{x})
$$

Say you're choosing a hotel. One has 500 reviews and a rating of 4.3. Another has 3 reviews and a rating of 4.5. The second could really be a 3.5, or it could be a 5.0. If you ask which one would be better if things went well, you'd pick the one with few reviews. If it turns out to be bad, you've learned that, and you won't pick it again. If it's good, you've found a good hotel. This attitude is called **optimism in the face of uncertainty**.

## Why be optimistic?

**A point with a high optimistic value is either really good or still unknown, and both are worth a try.** If it's good, you get a good value. If it isn't, the uncertainty there disappears, and you don't make the same mistake twice. And if a point can't beat the current best even when you're being optimistic, there's no reason to try it.

The number $\beta$ directly sets the balance between exploration and exploitation. At $\beta = 0$ you only look at the mean, which is pure exploitation. The larger $\beta$ gets, the more you're drawn to uncertain places.

```{figure} ../figures/fig6_3_2a_ucb_beta.png
:alt: UCB curves for beta 0.5, 2, and 5 on the same posterior. As beta grows, the maximizer moves from 0.49 to the wide gap near 0.2
:width: 80%
```

Here the posterior stays the same and only $\beta$ changes. With $\beta = 0.5$, the choice is near $x = 0.49$, where the mean is highest. With $\beta$ at 2 or 5, it moves to around $x = 0.2$, in a wide gap between observations.

## What should $\beta$ be?

**Too small, and you get stuck on the low peak. Too large, and you waste evaluations looking elsewhere even after you've found the high one.**

```{code-cell} python
import numpy as np
from bo_common import forrester, bayes_opt, acq_rule

def ucb(beta):
    """Upper confidence bound: the mean plus beta times the standard deviation."""
    return lambda mean, std, best: mean + beta * std

grid = np.linspace(0, 1, 201)[:, None]
f_max = forrester(grid[:, 0]).max()

for beta in [0.0, 0.5, 2.0, 5.0, 20.0]:
    runs = [bayes_opt(forrester, grid, acq_rule(ucb(beta)), 3, 12, seed=s) for s in range(50)]
    best = np.array([y.max() for _, y in runs])
    near = np.mean([np.mean(np.abs(X[3:, 0] - 0.757) < 0.05) for X, _ in runs])
    print(f"beta = {beta:4.1f}: global peak reached in {np.mean(best > f_max - 0.5):4.0%} of runs, "
          f"mean regret = {np.mean(f_max - best):.3f}, evaluations near the peak = {near:.0%}")
```

With $\beta$ at 0 or 0.5, about one run in five gets stuck on the low peak. From $\beta = 5$ up, all 50 runs reach the high one. $\beta = 20$ does just as well, but the share of evaluations near the peak has dropped from 65% to 50%. Exploring too much looks harmless here only because it's a one-dimensional problem, and 12 evaluations are enough to scan the whole interval. In higher dimensions, where you can't scan everything, a large $\beta$ does about as well as random search.

### What theory says

Srinivas and colleagues (2010) proved that if you let $\beta_t$ grow slowly, at a logarithmic rate in the number of rounds $t$, then with high probability the **cumulative regret** grows more slowly than the number of rounds.

$$
R_T = \sum_{t=1}^{T}\big(f(\mathbf{x}^\ast) - f(\mathbf{x}_t)\big), \qquad \lim_{T \to \infty}\frac{R_T}{T} = 0
$$

If the average regret goes to zero, you find the maximum in the end. This property is called **no regret**. The $\beta_t$ from the theory is far too large to be practical, though. In real use, people usually pick a constant around 2, or try a few values.

:::{note}
Compared with EI, UCB has a simpler formula and lets you control how much to explore. The downside is that you have to choose that number yourself.
:::

The next method doesn't compute a score at all. It just draws a function from the posterior and goes with it. That's [Thompson sampling](thompson-sampling.md).
