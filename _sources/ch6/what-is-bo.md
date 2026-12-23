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

# 6.1 What Is Bayesian Optimization?

**Bayesian optimization (BO)** finds the maximum of an expensive black-box function $f$ in a small number of evaluations, guided by a posterior distribution over the function.

$$
\mathbf{x}^\ast = \arg\max_{\mathbf{x} \in \mathcal{X}} f(\mathbf{x})
$$

Say you're spending a week in a city you've never been to. There are hundreds of restaurants, and you have seven dinners. If the first place is good, you'd guess that others on the same street might be good too. About the neighborhoods you haven't visited, you know nothing. So every evening you weigh "one more on that nice street" against "somewhere completely new." You use what you've tasted so far to form a guess about the whole map, and you use that guess to pick the next place. That's how Bayesian optimization works.

:::{note}
To minimize something, just maximize $-f$. In this chapter, we'll always maximize.
:::

## When should you use it?

**Use it when you don't have a formula or a gradient, you can only see the output for each input you try, and each try is expensive.** A function like that is called a **black-box function**. If evaluations were cheap, you'd be better off with a method that uses tens of thousands of them. If you had gradients, you'd use gradient descent. Bayesian optimization tends to work best with up to about twenty inputs and a budget of tens to hundreds of evaluations.

| Problem | Input $\mathbf{x}$ | One evaluation |
| --- | --- | --- |
| Hyperparameter tuning | Learning rate, weight decay, number of layers | Training a model once |
| Engineering design | Shape of a wing, dimensions of an engine | Running a simulation once |
| Experimental design | Temperature, concentration, composition | Doing an experiment once |

## What happens in each round?

**Fit a surrogate model to the observations so far, $\mathcal{D}_t$. Evaluate the point where the acquisition function is highest. Add the result to your observations, and repeat.** This loop is called **sequential model-based optimization (SMBO)**.

- The **surrogate model** is the posterior $p(f \mid \mathcal{D}_t)$ given the observations $\mathcal{D}_t = \lbrace(\mathbf{x}_i, y_i)\rbrace_{i=1}^{t}$. It's a cheap stand-in for the real function. With a Gaussian process, you get a predictive mean $\mu_t(\mathbf{x})$ and a standard deviation $\sigma_t(\mathbf{x})$ at every point.
- The **acquisition function** $\alpha(\mathbf{x}; \mathcal{D}_t)$ is a score, computed from the surrogate, for how useful it would be to evaluate a point next.

$$
\mathbf{x}_{t+1} = \arg\max_{\mathbf{x} \in \mathcal{X}} \alpha(\mathbf{x}; \mathcal{D}_t), \qquad y_{t+1} = f(\mathbf{x}_{t+1}), \qquad \mathcal{D}_{t+1} = \mathcal{D}_t \cup \lbrace(\mathbf{x}_{t+1}, y_{t+1})\rbrace
$$

We've traded one hard optimization problem, maximizing $f$, for a series of easy ones, maximizing $\alpha$. Since $\alpha$ only needs the surrogate, you can evaluate it thousands of times without a second thought.

We'll use the same functions for the whole chapter, so save them as {download}`bo_common.py`. The file has the objective, the GP prediction from [Section 4.3.1](../ch4/predictions.md), and the loop above. To keep things simple, we maximize the acquisition function by scoring a grid of candidate points and taking the best one.

```{code-cell} python
import numpy as np

def forrester(x):
    """The objective to maximize. On [0, 1], the global maximum is 6.02, near x = 0.757."""
    return -(6 * x - 2) ** 2 * np.sin(12 * x - 4)

def rbf(A, B, ell):
    d2 = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1)
    return np.exp(-0.5 * d2 / ell**2)

def gp_predict(X, y, Xs, ell=0.15, noise_var=1e-6, full_cov=False):
    """Standardize the observations, then return the GP posterior mean and standard deviation (or covariance matrix)."""
    m0, s0 = y.mean(), y.std() + 1e-9
    L = np.linalg.cholesky(rbf(X, X, ell) + noise_var * np.eye(len(X)))
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, (y - m0) / s0))
    Ks = rbf(X, Xs, ell)
    V = np.linalg.solve(L, Ks)
    mean = m0 + s0 * (Ks.T @ alpha)
    if full_cov:
        return mean, s0**2 * (rbf(Xs, Xs, ell) - V.T @ V)
    return mean, s0 * np.sqrt(np.maximum(1 - np.sum(V**2, axis=0), 0))

def bayes_opt(f, grid, rule, n_init=3, n_iter=12, seed=0):
    """Sequential model-based optimization. Evaluate the grid point with the highest score from rule next."""
    rng = np.random.default_rng(seed)
    idx = list(rng.choice(len(grid), n_init, replace=False))      # the first few points are random
    y = [f(*grid[i]) for i in idx]
    for t in range(n_iter):
        score = np.array(rule(grid[idx], np.array(y), grid, rng), dtype=float)
        score[idx] = -np.inf                                      # skip points we've already evaluated
        j = int(np.argmax(score))
        idx.append(j)
        y.append(f(*grid[j]))
    return grid[idx], np.array(y)

def acq_rule(acq, **gp_kw):
    """Turn an acquisition function acq(mean, std, best) into a rule for bayes_opt."""
    def rule(X, y, grid, rng):
        mean, std = gp_predict(X, y, grid, **gp_kw)
        return acq(mean, std, y.max())
    return rule

def random_rule(X, y, grid, rng):
    return rng.random(len(grid))

def simple_regret(y, f_max):
    """Gap between the true maximum and the best value so far, after each evaluation."""
    return f_max - np.maximum.accumulate(y)
```

Our objective is a one-dimensional function with two peaks. There's a low one near $x = 0.14$ with a height of 0.99, and the real maximum near $x = 0.757$ with a height of 6.02. For now, our acquisition function will be the mean plus two standard deviations. It gives a high score to points with a high prediction or a lot of uncertainty, and we'll study it in [Section 6.3.2](upper-confidence-bound.md).

```{code-cell} python
import numpy as np
from bo_common import forrester, bayes_opt, acq_rule, random_rule

grid = np.linspace(0, 1, 201)[:, None]            # 201 candidate points
f_max = forrester(grid[:, 0]).max()
optimistic = lambda mean, std, best: mean + 2 * std

X, y = bayes_opt(forrester, grid, acq_rule(optimistic), n_init=3, n_iter=9, seed=0)
for t, (x_t, y_t) in enumerate(zip(X[:, 0], y), 1):
    tag = "init" if t <= 3 else "BO"
    print(f"eval {t:2d} ({tag:4s}): x = {x_t:.3f}, f = {y_t:7.3f}, best so far = {y[:t].max():.3f}")
print(f"true maximum on the grid = {f_max:.3f}")
```

The first three points were random, and the acquisition function picked everything from the fourth on. **By the fifth evaluation it's already near the peak, at $x = 0.740$, and by the eighth it's found the best point on the grid, 6.018.** The figure shows the surrogate after 3, 4, and 5 evaluations. The green line is the predictive mean, the light band covers two standard deviations on each side, and the triangle marks where we'll evaluate next.

```{figure} ../figures/fig6_1a_bo_loop.png
:alt: The surrogate after 3, 4, and 5 evaluations. It first tries the uncertain left edge, then the optimistic guess at 0.74, which lands near the true peak
:width: 100%
```

After three points, the left edge was the most uncertain, so it tried $x = 0$. That turned out badly, so next it went to $x = 0.74$, where the prediction was high and nobody had looked yet. It found the peak without ever seeing the true function, the dashed line.

## Is it better than guessing at random?

**We repeated both 50 times with the same 12 evaluations. Bayesian optimization reached the high peak in 94% of the runs, and random search in 60%.**

```{code-cell} python
hit = lambda y: y.max() > f_max - 0.5
bo = [hit(bayes_opt(forrester, grid, acq_rule(optimistic), 3, 9, seed=s)[1]) for s in range(50)]
rs = [hit(bayes_opt(forrester, grid, random_rule, 3, 9, seed=s)[1]) for s in range(50)]
print(f"12 evaluations, 50 runs: BO reaches the global peak in {np.mean(bo):.0%}, random search in {np.mean(rs):.0%}")
```

What makes the difference is whether you use the results to choose the next point. Random search picks the same way no matter what it has seen. Bayesian optimization stays away from places that were bad, and spends its evaluations near the good ones and in the unknown.

:::{note}
Notice that Bayesian optimization didn't reach 100%. If the first three points happen to land close together, the surrogate can become confident about something that's wrong. That's how much the surrogate matters, and it's our next topic.
:::

Let's take a closer look at the first part of the loop, the [surrogate model](surrogate-models.md).
