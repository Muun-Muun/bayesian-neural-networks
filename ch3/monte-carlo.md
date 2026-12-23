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

# 3.1 Monte Carlo

A **Monte Carlo method** computes an integral or an expectation by averaging random samples. Even if there's no formula for the integral, you can approximate it as long as you can draw samples.

Say you need the area of an oddly shaped pond. Put up a rectangular fence of 100 m² around it, and toss 1,000 pebbles inside the fence without aiming. If 300 of them splash, the pond covers about 30 m². You never had to describe its outline with an equation. You just counted splashes, and the more pebbles you throw, the better your answer gets.

:::{note}
The name comes from the casino in Monaco. Von Neumann and Ulam, who developed the method during and just after World War II, used it as a code name.
:::

## Monte Carlo integration: why use samples to do an integral?

With probability models, we keep needing the expected value of some function $f(\mathbf{x})$ of a random variable $\mathbf{x}$. A Bayesian neural network's prediction, for example, is an expectation over the posterior of its weights. By definition, it's an integral.

$$
\mathbb{E}[f(\mathbf{x})] = \int f(\mathbf{x})\, p(\mathbf{x})\, d\mathbf{x}
$$

In low dimensions, you could lay down a grid, evaluate the function at every grid point, and add everything up. But with just 10 points per axis, $D$ dimensions take $10^D$ points. It doesn't take many dimensions before that's hopeless.

**Monte Carlo integration replaces the grid with $N$ samples $\mathbf{x}_n$ from $p(\mathbf{x})$, and approximates the integral by the average of the function values.**

$$
\mathbb{E}[f(\mathbf{x})] \approx \frac{1}{N}\sum_{n=1}^{N} f(\mathbf{x}_n), \qquad \mathbf{x}_n \sim p(\mathbf{x})
$$

A grid spends just as many points where the probability is close to zero as it does anywhere else. Samples gather on their own where the probability is high. **There's no need to cover the whole space evenly, and that's why this still works in high dimensions.**

## Estimating pi by throwing points

A circle of radius 1 has area $\pi$. Scatter points evenly over the square $[-1, 1]^2$ around it, just like the pebbles, and each one lands inside the circle with probability $\pi/4$, the ratio of the two areas. **So the fraction of points inside the circle, times 4, is an estimate of $\pi$.** This is Monte Carlo integration of the function $f(x, y) = 4\,\mathbb{I}(x^2 + y^2 \le 1)$, which is 4 inside the circle and 0 outside.

$$
\pi = \int_{-1}^{1}\!\!\int_{-1}^{1} 4\,\mathbb{I}(x^2 + y^2 \le 1)\, p(x)\,p(y)\, dx\, dy \approx \frac{1}{N}\sum_{n=1}^{N} f(x_n, y_n), \qquad p(x) = p(y) = \tfrac{1}{2}
$$

```{code-cell} python
import numpy as np

def estimate_pi(n_samples, seed=0):
    """Estimate pi and its standard error from points spread evenly over [-1, 1]^2."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-1.0, 1.0, size=(n_samples, 2))
    f = 4.0 * (np.sum(xy**2, axis=1) <= 1.0)      # 4 inside the circle, 0 outside
    return f.mean(), f.std() / np.sqrt(n_samples)
```

```{code-cell} python
for n in [100, 10_000, 1_000_000]:
    pi_hat, se = estimate_pi(n)
    print(f"N={n:>9,}: pi_hat={pi_hat:.4f}, standard error={se:.4f}")
```

With 100 points we get 2.92, which is well off. With a million, we get 3.1416, correct to four decimal places. On the left below are 2,000 points. On the right, you can see the error shrink as the number of samples grows, for five runs with different random numbers.

```{figure} ../figures/fig3_1a_pi_estimate.png
:alt: Left, 2,000 points in a square, with 1,571 of them inside the circle, giving an estimate of 3.142. Right, the error of five runs falls along the line sigma over root N
:width: 100%
```

## Standard error: how many samples are enough?

Call the true value $\mu = \mathbb{E}[f(\mathbf{x})]$ and our estimate $\hat\mu$. When the samples are independent, the central limit theorem says the error is close to Gaussian for large $N$.

$$
(\hat\mu - \mu) \;\rightarrow\; \mathcal{N}\!\left(0, \frac{\sigma^2}{N}\right), \qquad \sigma^2 = \mathbb{V}[f(\mathbf{x})]
$$

We don't know $\sigma^2$, but the same samples give us an estimate of it, $\hat\sigma^2 = \frac{1}{N}\sum_n (f(\mathbf{x}_n) - \hat\mu)^2$. The quantity $\hat\sigma/\sqrt{N}$ is called the **standard error**, and it tells you how far to trust your estimate. About 95% of the time, the true value lies within $\hat\mu \pm 1.96\,\hat\sigma/\sqrt{N}$.

**The error shrinks like $1/\sqrt{N}$, so to get it below $\epsilon$ you need roughly $N \ge 4\hat\sigma^2/\epsilon^2$ samples.** In other words, an error 10 times smaller takes 100 times more samples. You can see that in the output above: each time $N$ went up by a factor of 100, the standard error dropped by a factor of 10. For $\pi$, we have $\sigma^2 = \pi(4 - \pi) \approx 2.7$, so getting the third decimal place right ($\epsilon = 0.001$) takes about 11 million samples.

:::{note}
Look at the error $\sigma/\sqrt{N}$ again. The dimension $D$ isn't in it. A grid gets worse very quickly as the dimension goes up, but in theory the accuracy of Monte Carlo depends only on the variance and the number of samples.
:::

## Where do the samples come from?

So far we've assumed that we can draw samples from $p(\mathbf{x})$. **In practice, that's the hard part, and most Monte Carlo methods exist to deal with it.** Here are the three we'll look at next.

| Method | Idea | What it's good for | Watch out for |
| --- | --- | --- | --- |
| [Sampling from simple distributions](simple-distributions.md) | Transform uniform random numbers into the distribution you want | Basic distributions, such as the exponential and the Gaussian | You need the inverse of the CDF, or a special trick |
| [Rejection sampling](rejection-sampling.md) | Draw from an envelope that covers the target, and throw some away | Distributions with no such transformation | In high dimensions, nearly everything gets thrown away |
| [Importance sampling](importance-sampling.md) | Draw from a different distribution, and correct with weights | Estimating expectations without wasting any samples | With a bad proposal, a few samples get all the weight |

These aren't enough for high-dimensional distributions. For those we'll need [Markov chain Monte Carlo](mcmc.md) and [sequential Monte Carlo](sequential-monte-carlo.md), and both of them are built from the pieces in this section. Let's start with the most basic piece.
