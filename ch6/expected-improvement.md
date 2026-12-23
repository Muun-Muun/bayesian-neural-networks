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

# 6.3.1 Expected Improvement

The **probability of improvement (PI)** is the probability that a candidate point beats the best value you've seen so far. The **expected improvement (EI)** is how much it beats that value by, on average.

Compare two lottery tickets. One gives you a 90% chance of winning a dollar. The other gives you a 30% chance of winning a hundred. If you only look at the chance of winning, the first is better. If you look at how much you'd win on average, the second is far better. PI looks at the chance of winning, and EI looks at the expected prize.

We'll write the best value so far as $f^+ = \max_i y_i$. It's called the **incumbent**.

## Probability of improvement: what's the chance of beating the best?

**The GP posterior is Gaussian, so the probability that $f(\mathbf{x})$ is above $f^+$ comes straight from the standard normal CDF, $\Phi$.**

$$
\alpha_{\mathrm{PI}}(\mathbf{x}) = p\big(f(\mathbf{x}) > f^+\big) = \Phi\left(\frac{\mu_t(\mathbf{x}) - f^+}{\sigma_t(\mathbf{x})}\right)
$$

There's a weakness here. Any improvement counts, so PI likes points that will almost certainly win by a tiny amount. Right next to the current best point, the mean is almost $f^+$ and the standard deviation is small, so the probability of improvement is high. To avoid that, people sometimes raise the bar by some $\xi > 0$.

$$
\alpha_{\mathrm{PI}}(\mathbf{x}; \xi) = \Phi\left(\frac{\mu_t(\mathbf{x}) - f^+ - \xi}{\sigma_t(\mathbf{x})}\right)
$$

## Expected improvement: what if the size matters too?

**The expected value of the improvement $I(\mathbf{x}) = \max(f(\mathbf{x}) - f^+, 0)$ also has a closed form.**

$$
\alpha_{\mathrm{EI}}(\mathbf{x}) = \mathbb{E}\big[\max(f(\mathbf{x}) - f^+, 0)\big] = \big(\mu_t(\mathbf{x}) - f^+\big)\,\Phi(z) + \sigma_t(\mathbf{x})\,\phi(z), \qquad z = \frac{\mu_t(\mathbf{x}) - f^+}{\sigma_t(\mathbf{x})}
$$

Here $\phi$ is the standard normal density. The first term gets larger as the mean rises above the best value, so it's the exploitation part. The second gets larger with the standard deviation, so it's the exploration part. The nice thing about EI is that nobody has to set the balance. The formula takes care of it. And at a point you've already evaluated, $\sigma_t = 0$ and $\mu_t \le f^+$, so EI is 0 and you won't pick it again.

:::{note}
The derivation is short. Write $f(\mathbf{x}) = \mu_t + \sigma_t\,\epsilon$ with $\epsilon \sim \mathcal{N}(0, 1)$. The improvement is positive when $\epsilon > -z$, so work out $\int_{-z}^{\infty}(\mu_t - f^+ + \sigma_t\,\epsilon)\,\phi(\epsilon)\,d\epsilon$ and you get the formula above.
:::

```{code-cell} python
import numpy as np
from scipy.stats import norm
from bo_common import forrester, gp_predict, bayes_opt, acq_rule

def prob_improvement(mean, std, best, xi=0.0):
    """Probability of improvement: the probability that f(x) is above best + xi."""
    return norm.cdf((mean - best - xi) / np.maximum(std, 1e-12))

def expected_improvement(mean, std, best, xi=0.0):
    """Expected improvement: the expected value of max(f(x) - best - xi, 0)."""
    std = np.maximum(std, 1e-12)
    z = (mean - best - xi) / std
    return (mean - best - xi) * norm.cdf(z) + std * norm.pdf(z)
```

Let's observe four points and compare three candidates. We'll also check the closed form of EI against 2 million samples.

```{code-cell} python
rng = np.random.default_rng(0)
grid = np.linspace(0, 1, 201)[:, None]
X = np.array([[0.05], [0.35], [0.60], [0.95]])
y = forrester(X[:, 0])
mean, std = gp_predict(X, y, grid)

for x0 in [0.595, 0.485, 0.20]:
    i = int(np.argmin(np.abs(grid[:, 0] - x0)))
    samples = mean[i] + std[i] * rng.standard_normal(2_000_000)
    mc = np.mean(np.maximum(samples - y.max(), 0))
    print(f"x = {x0:.3f}: mean = {mean[i]:6.3f}, std = {std[i]:.3f}, PI = {prob_improvement(mean[i], std[i], y.max()):.3f}, "
          f"EI = {expected_improvement(mean[i], std[i], y.max()):.4f} (Monte Carlo {mc:.4f})")
print(f"best observed = {y.max():.3f},  argmax PI: x = {grid[np.argmax(prob_improvement(mean, std, y.max())), 0]:.3f},  "
      f"argmax EI: x = {grid[np.argmax(expected_improvement(mean, std, y.max())), 0]:.3f}")
```

The closed form and the Monte Carlo estimate are almost the same. **Right next to the current best, $x = 0.595$ has the highest probability of improvement, 0.683, but its expected improvement is only 0.105. Between two observed points, $x = 0.485$ has a slightly lower probability, 0.593, but its expected improvement is 1.219, more than ten times as large.** The first would win by a hair. The second might win big.

```{figure} ../figures/fig6_3_1a_pi_ei.png
:alt: Top, the surrogate after four observations. Bottom, PI peaks right next to the best point, while EI peaks in the middle of an uncertain gap
:width: 85%
```

In the lower panel, PI (gray) is highest just left of the current best at $x = 0.60$, and EI (green) is highest in the middle of the uncertain gap between two observations.

## How much does it matter in practice?

**Over 50 runs of the same problem, PI with $\xi = 0$ reached the high peak only 58% of the time. EI reached it every time.**

```{code-cell} python
f_max = forrester(grid[:, 0]).max()
rules = {"PI (xi = 0)": lambda m, s, b: prob_improvement(m, s, b),
         "PI (xi = 1)": lambda m, s, b: prob_improvement(m, s, b, xi=1.0),
         "EI": expected_improvement}
for name, acq in rules.items():
    best = np.array([bayes_opt(forrester, grid, acq_rule(acq), 3, 12, seed=s)[1].max() for s in range(50)])
    print(f"{name:12s}: global peak reached in {np.mean(best > f_max - 0.5):4.0%} of runs, mean regret = {np.mean(f_max - best):.3f}")
```

With $\xi = 0$, PI keeps nibbling next to the current best until its 12 evaluations are gone. Raise the bar to $\xi = 1$ and it reaches the peak in every run, but its mean regret is 0.103, and EI's is 0.000. PI gets near the peak, and once no point is likely to be better by 1, it doesn't bother to polish the last bit. The right $\xi$ also depends on the scale of your function, so you'd have to set it again for every problem.

:::{note}
PI was proposed by Kushner (1964) and EI by Mockus (1975). EI became widely known through the EGO algorithm of Jones, Schonlau, and Welch (1998).
:::

Next, let's look at a rule that simply uses an optimistic prediction as its score, the [upper confidence bound](upper-confidence-bound.md).
