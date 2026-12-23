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

# 3.2.2 Gibbs Sampling

**Gibbs sampling** is an MCMC method that updates one variable at a time, drawing it from its conditional distribution with all the other variables held fixed. You don't have to choose a proposal, and every draw is accepted.

It's like finding a meeting time for a group. Settling everyone's schedule at once is hard. But if everyone else's schedule is fixed, picking your own slot is easy. Go around the group, let each person pick again in turn, and keep going. Before long, you have a combination that makes sense.

## What if we draw one variable at a time?

We want samples from $p(\mathbf{x})$, which has $D$ variables. Write $\mathbf{x}_{-i}$ for all of them except the $i$-th. Then $p(x_i \mid \mathbf{x}_{-i})$ is called the **full conditional** of $x_i$. **Gibbs sampling goes through the variables in order, draws each from its full conditional, and uses the new value right away when drawing the next one.** With three variables, one round looks like this.

$$
\begin{aligned}
x_1^{s+1} &\sim p(x_1 \mid x_2^{s}, x_3^{s}) \\
x_2^{s+1} &\sim p(x_2 \mid x_1^{s+1}, x_3^{s}) \\
x_3^{s+1} &\sim p(x_3 \mid x_1^{s+1}, x_2^{s+1})
\end{aligned}
$$

Even when the joint distribution is hard to sample from, the conditionals are often simple. In a graphical model, the conditional of $x_i$ depends only on its nearby variables (its Markov blanket), so it's cheap to compute as well.

## Why is every draw accepted?

One step of Gibbs sampling is [Metropolis-Hastings](metropolis-hastings.md) with the full conditional as its proposal. The proposal changes only $x_i$, so $\mathbf{x}'_{-i} = \mathbf{x}_{-i}$. Work out the acceptance ratio, and everything cancels.

$$
\frac{p(\mathbf{x}')\,q(\mathbf{x} \mid \mathbf{x}')}{p(\mathbf{x})\,q(\mathbf{x}' \mid \mathbf{x})}
= \frac{p(x_i' \mid \mathbf{x}_{-i})\,p(\mathbf{x}_{-i})\;p(x_i \mid \mathbf{x}_{-i})}{p(x_i \mid \mathbf{x}_{-i})\,p(\mathbf{x}_{-i})\;p(x_i' \mid \mathbf{x}_{-i})} = 1
$$

**The acceptance probability is always 1, so nothing gets rejected and there's no step size to tune.** That doesn't mean it mixes quickly, though.

## When does it slow down?

Take a two-dimensional Gaussian with mean 0, variance 1, and correlation $\rho$. The full conditionals are one-dimensional Gaussians.

$$
x_1 \mid x_2 \sim \mathcal{N}(\rho\,x_2,\ 1 - \rho^2), \qquad x_2 \mid x_1 \sim \mathcal{N}(\rho\,x_1,\ 1 - \rho^2)
$$

```{code-cell} python
import numpy as np

def gibbs_gaussian_2d(rho, n_steps, x0=(0.0, 0.0), seed=0):
    """
    Gibbs sampling for a 2D Gaussian with mean 0, variance 1, and correlation rho.
    Full conditionals: x1 | x2 ~ N(rho * x2, 1 - rho^2), x2 | x1 ~ N(rho * x1, 1 - rho^2)
    """
    rng = np.random.default_rng(seed)
    x1, x2 = x0
    s = np.sqrt(1.0 - rho**2)
    samples = np.empty((n_steps, 2))
    for t in range(n_steps):
        x1 = rho * x2 + s * rng.standard_normal()     # draw a new x1 (x2 fixed)
        x2 = rho * x1 + s * rng.standard_normal()     # draw x2 given the x1 we just drew
        samples[t] = x1, x2
    return samples

def autocorr(x, lag):
    x = x - x.mean()
    return np.sum(x[:-lag] * x[lag:]) / np.sum(x * x)
```

```{code-cell} python
for rho in [0.5, 0.9, 0.99]:
    xs = gibbs_gaussian_2d(rho, n_steps=20_000, seed=0)
    print(f"rho={rho:<4}: mean=({xs[:, 0].mean():5.2f}, {xs[:, 1].mean():5.2f}), var of x1={xs[:, 0].var():.2f}, "
          f"corr={np.corrcoef(xs.T)[0, 1]:.3f}, lag-1 autocorr={autocorr(xs[:, 0], 1):.3f} (theory {rho**2:.3f})")
```

The means and correlations come out right in all three cases. But look at how much each sample resembles the one before it. The lag-1 autocorrelation is about 0.25 when $\rho = 0.5$, and 0.98 when $\rho = 0.99$. In theory it's $\rho^2$. **When two variables are strongly tied together, fixing one leaves the other very little room to move, only about $\sqrt{1 - \rho^2}$. So Gibbs sampling creeps along the narrow ridge in tiny stair steps.**

```{figure} ../figures/fig3_2_2a_gibbs_path.png
:alt: Left, with correlation 0.5, the path takes large horizontal and vertical steps across the target. Right, with correlation 0.99, it takes tiny steps and stays in one corner of a narrow ridge
:width: 90%
```

Gibbs sampling can only move parallel to the axes, so a long diagonal distribution is bad news for it.

## How do we speed it up?

| Variant | Idea | When to use it |
| --- | --- | --- |
| Blocked Gibbs | Group strongly correlated variables and draw them together | You can sample from the joint conditional of the group |
| Collapsed Gibbs | Integrate some variables out by hand, and sample only the rest | The model is conjugate, so the integral has a closed form |
| Metropolis within Gibbs | For a variable you can't draw directly, take one MH step instead | Some of the conditionals aren't standard distributions |

Collapsed Gibbs samples fewer variables, so there's less randomness in the answer and the variance goes down. In our example, putting $x_1$ and $x_2$ in one block just means drawing straight from the two-dimensional Gaussian, and the autocorrelation drops to 0.

:::{note}
Gibbs sampling is a good fit when the conditionals are standard distributions. Typical examples are lattice models such as the Ising model, Gaussian mixtures, and topic models. It's also common in hierarchical models with conjugate priors.
:::

To get along a narrow ridge quickly, a sampler needs to know which way the ridge runs. The gradient can tell it, and [Hamiltonian Monte Carlo](hamiltonian-monte-carlo.md) is built around that idea.
