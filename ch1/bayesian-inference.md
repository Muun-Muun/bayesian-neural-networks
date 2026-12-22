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

# 1.2 Bayesian Inference

**Bayesian inference** treats the unknown parameters of a model as random variables and uses Bayes' rule to find their distribution after seeing the data. You don't settle on one value. You end up with a distribution that says how plausible every value is.

Say you find a coin on the street and want to know if it's fair. You flip it twice and get two heads. Nobody would conclude that this coin always lands heads. Two flips is too few, and you already know that most coins are close to fair. Bayesian inference puts both of those into the calculation: what you knew beforehand, and how unsure you should be with so little data.

## The posterior distribution of a parameter

Call the parameters $\boldsymbol{\theta}$ and the data $\mathcal{D}$. In [Bayes' rule](bayes-rule.md), $\boldsymbol{\theta}$ takes the place of the hypothesis.

$$
p(\boldsymbol{\theta} \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid \boldsymbol{\theta})\,p(\boldsymbol{\theta})}{p(\mathcal{D})}, \qquad p(\mathcal{D}) = \int p(\mathcal{D} \mid \boldsymbol{\theta})\,p(\boldsymbol{\theta})\,d\boldsymbol{\theta}
$$

**Multiply the prior $p(\boldsymbol{\theta})$ by the likelihood $p(\mathcal{D} \mid \boldsymbol{\theta})$, normalize, and you have the posterior.** The only thing that's changed from the last section is that the sum is now an integral, because the parameter is continuous.

### Flipping a coin: the beta-Bernoulli model

Let $\theta$ be the probability of heads. If we flip the coin $N$ times and see $N_1$ heads and $N_0$ tails, the likelihood is

$$
p(\mathcal{D} \mid \theta) = \theta^{N_1}(1 - \theta)^{N_0}
$$

For the prior we'll use a **beta distribution**, which lives on values between 0 and 1.

$$
\mathrm{Beta}(\theta \mid a, b) \propto \theta^{a - 1}(1 - \theta)^{b - 1}
$$

With $a = b = 1$ it's flat, so every value of $\theta$ is equally plausible. When we multiply the prior and the likelihood, the exponents add, and the posterior is another beta distribution.

$$
p(\theta \mid \mathcal{D}) \propto \theta^{N_1}(1 - \theta)^{N_0} \cdot \theta^{a - 1}(1 - \theta)^{b - 1} \quad\Longrightarrow\quad p(\theta \mid \mathcal{D}) = \mathrm{Beta}(\theta \mid a + N_1,\ b + N_0)
$$

The prior's $a$ and $b$ act like heads and tails you've already seen before the first flip. You just add the real counts to them. That's why they're often called **pseudo-counts**.

## Point estimates and credible intervals

Carrying a whole distribution around isn't always practical, so we often sum it up with a few numbers.

- **Posterior mean**: $\mathbb{E}[\theta \mid \mathcal{D}] = \dfrac{a + N_1}{a + b + N}$
- **Maximum a posteriori (MAP) estimate**: the highest point of the posterior. For a beta distribution with $a + N_1$ and $b + N_0$ both above 1, it's $\dfrac{a + N_1 - 1}{a + b + N - 2}$. With a flat prior, it's the same as the maximum likelihood estimate $N_1/N$.
- **Credible interval**: a range that holds, say, 95% of the posterior probability.

**A point estimate tells you where the posterior is. The credible interval tells you how far to trust that estimate.** Let's flip a coin that lands heads 70% of the time and watch the posterior change.

```{code-cell} python
import numpy as np
from scipy import stats

def beta_posterior(a, b, flips):
    """Posterior Beta(a + N1, b + N0) from a Beta(a, b) prior and coin flips (1 = heads)."""
    n1 = int(np.sum(flips))
    n0 = len(flips) - n1
    return a + n1, b + n0

def summarize(a, b, level=0.95):
    """Posterior mean, MAP estimate, and credible interval."""
    mean = a / (a + b)
    mode = (a - 1) / (a + b - 2) if a > 1 and b > 1 else np.nan
    lo, hi = stats.beta.ppf([(1 - level) / 2, (1 + level) / 2], a, b)
    return mean, mode, lo, hi
```

```{code-cell} python
rng = np.random.default_rng(3)
flips = (rng.uniform(size=100) < 0.7).astype(int)      # a coin with a 0.7 chance of heads

for n in [0, 1, 5, 20, 100]:
    a, b = beta_posterior(1.0, 1.0, flips[:n])
    mean, mode, lo, hi = summarize(a, b)
    print(f"N={n:>3}, heads={flips[:n].sum():>2}: Beta({a:.0f}, {b:.0f}), mean={mean:.3f}, "
          f"MAP={mode:.3f}, 95% interval=({lo:.3f}, {hi:.3f})")
```

Before the first flip, the interval runs from 0.025 to 0.975, which is another way of saying we know nothing. After 5 flips the mean is 0.71, but the interval is still wide, from 0.36 to 0.96. After 100 flips it has narrowed to 0.60 to 0.78. Look at the MAP estimate after 20 flips: 0.8 is a good way off from the true 0.7. The interval, 0.58 to 0.92, warned us that could happen.

```{figure} ../figures/fig1_2a_coin_posterior.png
:alt: The posterior over the probability of heads gets narrower around the true value 0.7 as the number of flips grows from 0 to 100
:width: 85%
```

:::{note}
A 95% credible interval means "given the data I've seen, there's a 95% probability that $\theta$ is in here." A frequentist confidence interval says something different: "if I repeated this experiment many times, 95% of the intervals I built would contain the true value."
:::

## The posterior predictive distribution

To predict a new observation $y$, we don't pick one parameter value and plug it in. **We make a prediction with every possible value and average them, weighted by the posterior.**

$$
p(y \mid \mathcal{D}) = \int p(y \mid \boldsymbol{\theta})\,p(\boldsymbol{\theta} \mid \mathcal{D})\,d\boldsymbol{\theta}
$$

This is the **posterior predictive distribution**. For the coin, the probability that the next flip is heads turns out to be the posterior mean.

$$
p(y = 1 \mid \mathcal{D}) = \int \theta\; \mathrm{Beta}(\theta \mid a + N_1, b + N_0)\,d\theta = \frac{a + N_1}{a + b + N}
$$

```{code-cell} python
a, b = beta_posterior(1.0, 1.0, flips[:5])
mle = flips[:5].mean()
print(f"after 5 flips ({flips[:5].sum()} heads): MLE predicts p(heads)={mle:.3f}, "
      f"posterior predictive p(heads)={a / (a + b):.3f}")
```

The maximum likelihood estimate says 0.8. The posterior predictive is less extreme, at 0.71. The gap gets more serious if you flip three times and see three heads. Maximum likelihood now predicts that tails will never happen, while the posterior predictive says $4/5 = 0.8$ and leaves some room for tails. With a flat prior, the formula $(N_1 + 1)/(N + 2)$ is known as **Laplace's rule of succession**.

:::{note}
A Bayesian neural network predicts with exactly this equation. There, $\boldsymbol{\theta}$ is all the weights in the network, and the prediction is an average over every plausible setting of them. That integral has no closed form, so in practice we average over samples from the posterior.
:::

It was no accident that the coin's posterior came out as a tidy beta distribution. We'll see why next.
