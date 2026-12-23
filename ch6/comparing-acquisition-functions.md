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

# 6.4 Comparing Acquisition Functions

We compare acquisition functions by their **simple regret**, the gap between the true maximum and the best value found so far. The question is how fast it shrinks as you evaluate more points.

$$
r_t = f(\mathbf{x}^\ast) - \max_{i \le t} f(\mathbf{x}_i)
$$

You wouldn't judge two runners by a single race. The result depends on how they felt that day and which lane they were in. Bayesian optimization is the same. A lot depends on where the first few points happen to fall, so you need to run it many times from different starting points and look at the average.

:::{note}
The cumulative regret in [Section 6.3.2](upper-confidence-bound.md) adds up everything you lost along the way. Simple regret only looks at the answer you end up with. In optimization, that's usually what you care about.
:::

## Setting up a fair comparison

**We give every method the same surrogate, the same starting points, and the same number of evaluations. Only the acquisition function changes, and we average the simple regret over 30 runs.** The contenders are random search, PI with $\xi = 0$, EI, UCB with $\beta = 2$, and Thompson sampling. There are two problems. One is the one-dimensional function we've been using. The other is the Branin function, a standard two-dimensional test problem.

```{code-cell} python
import numpy as np
from scipy.stats import norm
from bo_common import forrester, gp_predict, gp_sample, bayes_opt, acq_rule, random_rule, simple_regret

def branin(u, v):
    """Branin function with its sign flipped. On [0, 1]^2 it has three peaks, all with the maximum value of -0.398."""
    x1, x2 = 15 * u - 5, 15 * v
    return -((x2 - 5.1 / (4 * np.pi**2) * x1**2 + 5 / np.pi * x1 - 6) ** 2 + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x1) + 10)

def pi(mean, std, best):
    return norm.cdf((mean - best) / np.maximum(std, 1e-12))

def ei(mean, std, best):
    z = (mean - best) / np.maximum(std, 1e-12)
    return (mean - best) * norm.cdf(z) + std * norm.pdf(z)

def ucb(mean, std, best):
    return mean + 2 * std

def compare(f, grid, ell, n_init, n_iter, n_runs=30):
    """Run each method n_runs times and average the simple regret after each evaluation."""
    f_max = max(f(*x) for x in grid)
    rules = {"random": random_rule, "PI": acq_rule(pi, ell=ell), "EI": acq_rule(ei, ell=ell), "UCB": acq_rule(ucb, ell=ell),
             "Thompson": lambda X, y, grid, rng: gp_sample(X, y, grid, rng, ell=ell)[0]}
    return {name: np.mean([simple_regret(bayes_opt(f, grid, rule, n_init, n_iter, seed=s)[1], f_max) for s in range(n_runs)], axis=0)
            for name, rule in rules.items()}
```

### One dimension, two unequal peaks (Forrester)

```{code-cell} python
grid1 = np.linspace(0, 1, 201)[:, None]
res1 = compare(forrester, grid1, ell=0.15, n_init=3, n_iter=22)
print("Forrester (1-D), mean simple regret after 10 / 15 / 25 evaluations")
for name, r in res1.items():
    print(f"  {name:9s}: {r[9]:6.3f} / {r[14]:6.3f} / {r[24]:6.3f}")
```

### Two dimensions, three equal peaks (Branin)

```{code-cell} python
g = np.linspace(0, 1, 30)
grid2 = np.array([[a, b] for a in g for b in g])          # 30 x 30 = 900 candidates
res2 = compare(branin, grid2, ell=0.25, n_init=5, n_iter=35)
print("Branin (2-D), mean simple regret after 10 / 20 / 40 evaluations")
for name, r in res2.items():
    print(f"  {name:9s}: {r[9]:6.3f} / {r[19]:6.3f} / {r[39]:6.3f}")
```

```{figure} ../figures/fig6_4a_regret.png
:alt: Mean simple regret on a log scale. On the Forrester function, EI drops to zero while UCB and Thompson sampling level off. On Branin, PI is ahead for the first 30 evaluations and random search is far behind
:width: 100%
```

## Is there one that always wins?

**No. The ranking is different on the two problems, and no acquisition function is best on every problem.**

In one dimension, EI found the maximum in all 30 runs within 15 evaluations. UCB's mean regret stops at 0.168. That comes from a single run out of 30 that never got off the low peak. (The two peaks differ by about 5.03, and $5.03/30 = 0.168$.) The same thing happened to Thompson sampling three times. PI improves slowly, at about the same pace as random search. This function has a trap in it, the low peak, and methods that don't explore enough pay for it.

In two dimensions, it's the other way around, and PI is ahead at 20 evaluations. Its mean regret is 0.054, far less than the 0.732 of EI. All three peaks of the Branin function are the same height, so it doesn't matter which one you get stuck on. When there's no trap, it pays to be greedy and dig in right where things look good. By 40 evaluations, PI and EI have both found the best point on the grid, and UCB and Thompson sampling are within 0.02 of it.

What about random search? In two dimensions, it's far behind everything else. After 40 evaluations, its mean regret is still 1.086, dozens of times larger than the others. In one dimension, the picture is less clear. After 25 evaluations, random search (0.308) has even passed Thompson sampling (0.503), because it can't get stuck, and 25 random points are enough to cover the interval. The more dimensions you have, the less you can count on that.

| Acquisition function | Strength | Weakness |
| --- | --- | --- |
| Probability of improvement | The simplest formula | Explores too little, so traps catch it |
| Expected improvement | Balanced, with nothing to set | With a lot of noise, the best value so far is unreliable |
| Upper confidence bound | You control the exploration, and there's theory behind it | You have to choose $\beta$ |
| Thompson sampling | Good for parallel evaluations and any surrogate | Its randomness costs you when evaluations are few |

:::{note}
Keep in mind that these results come from a narrow setting: two functions, a fixed length scale, and 30 runs. For a real problem, it's reasonable to start with EI and try something else if you're not happy with the results.
:::

Now let's use all this on the problem it's most famous for, [tuning hyperparameters](hyperparameter-tuning.md).
