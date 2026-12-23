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

# 6.3 Acquisition Functions

An **acquisition function** takes the surrogate's posterior and gives each candidate point a score for how useful it would be to evaluate next.

It's a lot like deciding where to have lunch. At your usual place, you know what you'll get. You won't be disappointed, but you'll never find anything better. The new place might be a letdown, or it might be your new favorite. You lose out if you always go to the usual place, and you lose out if you always go somewhere new.

## Exploration and exploitation

**An acquisition function balances exploitation, which picks points with a high predicted mean, against exploration, which picks points with a lot of uncertainty.**

- **Exploitation**: evaluate where things look best now, where $\mu_t(\mathbf{x})$ is large.
- **Exploration**: evaluate where you know the least, where $\sigma_t(\mathbf{x})$ is large.

Let's try both extremes. One rule looks only at the mean, one looks only at the standard deviation, and one adds them together.

```{code-cell} python
import numpy as np
from bo_common import forrester, bayes_opt, acq_rule

grid = np.linspace(0, 1, 201)[:, None]
f_max = forrester(grid[:, 0]).max()

rules = {"exploit only (mean)": lambda mean, std, best: mean,
         "explore only (std)": lambda mean, std, best: std,
         "both (mean + 2 std)": lambda mean, std, best: mean + 2 * std}
for name, acq in rules.items():
    runs = [bayes_opt(forrester, grid, acq_rule(acq), 3, 12, seed=s) for s in range(50)]
    best = np.array([y.max() for _, y in runs])
    near = np.mean([np.mean(np.abs(X[3:, 0] - 0.757) < 0.05) for X, _ in runs])
    print(f"{name:20s}: global peak reached in {np.mean(best > f_max - 0.5):4.0%} of runs, "
          f"mean regret = {np.mean(f_max - best):.3f}, evaluations near the peak = {near:.0%}")
```

**If you only exploit, 74% of your evaluations go near the peak, but one run in five gets stuck on the low peak. If you only explore, you never get stuck, but just 8% of your evaluations go near the peak, and 16% of the runs miss it altogether.** The figure collects all the points evaluated over the 50 runs.

```{figure} ../figures/fig6_3a_explore_exploit.png
:alt: Where the evaluations went over 50 runs. Exploit only has a second pile at the low peak, explore only is spread evenly, and the combined rule gathers at the global peak after a few looks elsewhere
:width: 75%
```

With exploitation only, there's a second pile near $x = 0.14$, on the low peak. If the first three points land on the left, that area looks best, and there's no reason to check anywhere else, so it just stays there. Exploration only covers the interval evenly. It doesn't care whether a result was good or bad, so it isn't much different from a grid search. The combined rule checks a few other places, then gathers at the high peak.

## What kinds of acquisition functions are there?

**Most of them answer one of these questions. How much better than my best could this be? How good could it be if I'm optimistic? What if I take one plausible version of the function and trust it?**

| Idea | Acquisition function | Section |
| --- | --- | --- |
| Improvement | Probability of improvement, expected improvement | [6.3.1](expected-improvement.md) |
| Optimism | Upper confidence bound | [6.3.2](upper-confidence-bound.md) |
| Posterior samples | Thompson sampling | [6.3.3](thompson-sampling.md) |

There's another family that asks how much an evaluation would teach you about the maximum. Entropy search and the knowledge gradient belong to it. They're more expensive to compute, and we won't go into them here.

Whichever one you use, exploration and exploitation are both inside a single formula. What differs is how the mix is decided. We'll start with the oldest and most widely used idea, [improvement](expected-improvement.md).
