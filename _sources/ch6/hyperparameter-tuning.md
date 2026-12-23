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

# 6.5 Hyperparameter Tuning

**Hyperparameter tuning** means choosing the values you have to set before training a model, so that it does as well as possible on validation data. It's where Bayesian optimization is used the most.

It's like working out the oven temperature and the baking time for a new bread recipe. With the very same dough, these two numbers can give you a burnt loaf or a raw one. The only way to find out is to bake one, and every loaf costs you ingredients and time. And you can't set them one at a time, because they affect each other.

## What exactly are we optimizing?

**The objective is the validation error of a model trained with the hyperparameters $\boldsymbol{\lambda}$. One evaluation means training the model once.**

$$
\boldsymbol{\lambda}^\ast = \arg\min_{\boldsymbol{\lambda}} \mathcal{L}_{\mathrm{val}}\big(\hat{\mathbf{w}}(\boldsymbol{\lambda})\big), \qquad \hat{\mathbf{w}}(\boldsymbol{\lambda}) = \arg\min_{\mathbf{w}} \mathcal{L}_{\mathrm{train}}(\mathbf{w}; \boldsymbol{\lambda})
$$

As our example, we'll tune kernel ridge regression. Its prediction has the same form as the mean of [GP regression](../ch4/predictions.md), and it trains so fast that we can repeat the comparison hundreds of times. It has two hyperparameters: $\gamma$, which sets the width of the RBF kernel $K(\mathbf{x}, \mathbf{x}') = \exp(-\gamma\Vert\mathbf{x} - \mathbf{x}'\Vert^2)$, and $\lambda$, the strength of the ridge penalty. With a large $\gamma$, the function gets wiggly and overfits. With a large $\lambda$, it gets flat and underfits. Good values could be anywhere across several orders of magnitude, so we search on a log scale.

```{code-cell} python
import numpy as np
from scipy.stats import norm
from bo_common import bayes_opt, acq_rule, random_rule

def make_data(seed=0, n=60):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3, 3, size=(n + 300, 2))
    y = np.sin(2 * X[:, 0]) * np.cos(X[:, 1]) + 0.1 * X[:, 0] * X[:, 1] + 0.3 * rng.standard_normal(n + 300)
    return X[:n], y[:n], X[n:], y[n:]                      # 60 for training, 300 for validation

def val_mse(log_gamma, log_lam, data):
    """Train kernel ridge regression with an RBF kernel and return the validation MSE."""
    Xtr, ytr, Xva, yva = data
    k = lambda A, B: np.exp(-10.0**log_gamma * np.sum((A[:, None] - B[None]) ** 2, axis=-1))
    alpha = np.linalg.solve(k(Xtr, Xtr) + 10.0**log_lam * np.eye(len(Xtr)), ytr)
    return np.mean((k(Xva, Xtr) @ alpha - yva) ** 2)

def ei(mean, std, best):
    z = (mean - best) / np.maximum(std, 1e-12)
    return (mean - best) * norm.cdf(z) + std * norm.pdf(z)
```

### Grid search

First, the most common approach: a grid. We'll take five values along each axis, which means training 25 times.

```{code-cell} python
data = make_data()
to_hp = lambda u, v: (-3 + 5 * u, -6 + 7 * v)                    # [0, 1]^2 -> (log10 gamma, log10 lambda)
score = lambda u, v: -np.log10(val_mse(*to_hp(u, v), data))      # value to maximize: -log10(validation MSE)

g5 = (np.arange(5) + 0.5) / 5
cells = [(u, v) for u in g5 for v in g5]                         # 5 x 5 grid search
s = np.array([score(u, v) for u, v in cells])
hp = to_hp(*cells[int(np.argmax(s))])
print(f"grid search (25 runs): best validation MSE = {10**-s.max():.4f} at log10 gamma = {hp[0]:.2f}, log10 lambda = {hp[1]:.2f}")
```

## Can we do better with the same 25 runs?

**We repeated random search and Bayesian optimization 50 times each. After 25 training runs, the mean validation MSE was 0.1886 for random search and 0.1704 for Bayesian optimization.** There are $25 \times 25 = 625$ candidate combinations. Bayesian optimization starts with five random points and picks 20 more with expected improvement. We use $-\log_{10}(\text{validation MSE})$ as the objective, which turns it into a maximization problem.

```{code-cell} python
g = np.linspace(0, 1, 25)
cands = np.array([[u, v] for u in g for v in g])                 # 625 candidates
mse_all = np.array([val_mse(*to_hp(u, v), data) for u, v in cands])
print(f"best of all 625 candidates: validation MSE = {mse_all.min():.4f}; median candidate = {np.median(mse_all):.4f}")

results = {}
for name, rule in {"random search": random_rule, "Bayesian optimization": acq_rule(ei, ell=0.2)}.items():
    runs = [bayes_opt(score, cands, rule, n_init=5, n_iter=20, seed=s) for s in range(50)]
    best = np.array([[10 ** -y[:n].max() for n in (10, 15, 25)] for _, y in runs])
    results[name] = runs
    print(f"{name:21s}: mean best validation MSE after 10 / 15 / 25 runs = {best[:, 0].mean():.4f} / {best[:, 1].mean():.4f} / {best[:, 2].mean():.4f}"
          f", within 5% of the best in {np.mean(best[:, 2] < 1.05 * mse_all.min()):.0%} of repeats")
```

The best of all 625 candidates is 0.1634, and half of them are worse than 0.3170. Random search got within 5% of the best in 22% of the repeats, and Bayesian optimization in 76%. After just 10 runs, Bayesian optimization (0.1932) is already ahead of where random search is after 15 (0.1988).

```{figure} ../figures/fig6_5a_tuning.png
:alt: Validation error over log gamma and log lambda, with the 25 runs of each method. Darker is better. Grid and random search mostly miss the narrow dark region, and Bayesian optimization gathers its runs there
:width: 100%
```

Darker areas have a lower validation error, and the dots show where each method trained a model. The good region is a narrow strip that runs diagonally, so if you raise $\gamma$, you have to raise $\lambda$ with it. Only one or two of the 25 grid points fall in the strip, and random search isn't much luckier. Bayesian optimization checks the edges and corners at first, then gathers its runs inside the strip.

:::{note}
The grid's 0.1698 is better than the average of random search, and about the same as the 0.1704 of Bayesian optimization. That's because one of the grid lines happened to cross the good strip. Move the grid a little, and you'd get a different result. And every extra hyperparameter multiplies the number of runs by five. Grid search depends on luck, and it doesn't scale to many dimensions.
:::

## Is the gain always this big?

**No. If the good region is wide, random search is enough. The narrower the good region and the more expensive each run, the more you gain from Bayesian optimization.**

We made the same comparison for the learning rate and weight decay of a small neural network with one hidden layer, repeated 20 times. As long as the weight decay was reasonable, the validation error was nearly the same even when the learning rate changed by a factor of 100. After 25 runs, the mean validation MSE was 0.3567 for random search and 0.3561 for Bayesian optimization, so there was practically no difference. When a good share of the candidates are already good, you'll hit one wherever you aim.

Here's a rough guide to when it's worth it.

| Situation | What to use |
| --- | --- |
| Runs are cheap, and you can do thousands | Random search |
| One or two hyperparameters, and you roughly know the good range | Grid search or random search |
| Each run takes tens of minutes or more, and you can only do dozens | Bayesian optimization |
| The hyperparameters are strongly linked | Bayesian optimization |
| Dozens of variables or more | Random search, or a version of BO made for high dimensions |

:::{note}
Bergstra and Bengio (2012) explain why random search beats grid search, and Snoek, Larochelle, and Adams (2012) show how to use Bayesian optimization to tune machine learning models. This chapter is based on Section 6.6 of Murphy (2023). To go deeper, try *Bayesian Optimization* by Garnett (2023).
:::

That's the end of Bayesian optimization. In [Chapter 7](../ch7/index.md), we'll take everything we've learned so far and apply it to the weights of a neural network.
