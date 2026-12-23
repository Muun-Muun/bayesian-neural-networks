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

# 3.1.3 Importance Sampling

**Importance sampling** draws samples from an easy distribution instead of the target, and uses weights to correct for the difference. Unlike [rejection sampling](rejection-sampling.md), it never throws a sample away.

Suppose you want to know the average commute time for a whole country, but you can only survey people in the capital. A plain average of their answers would be off. But you could weight each person by "how common people like this are in the whole country, divided by how common they are in the capital." People of a type the capital has too many of count for less, and people of a type it has too few of count for more. The weighted average then estimates the national figure.

## Using samples from the wrong distribution

We want the expectation of $\varphi(\mathbf{x})$ under a **target distribution** $\pi(\mathbf{x})$. We can compute $\pi$, but we can't sample from it. So we pick a **proposal distribution** $q(\mathbf{x})$ that we *can* sample from. Multiply and divide by $q$ inside the integral, and an expectation under $\pi$ becomes an expectation under $q$.

$$
\mathbb{E}_\pi[\varphi(\mathbf{x})] = \int \varphi(\mathbf{x})\,\pi(\mathbf{x})\,d\mathbf{x} = \int \varphi(\mathbf{x})\,\frac{\pi(\mathbf{x})}{q(\mathbf{x})}\,q(\mathbf{x})\,d\mathbf{x}
$$

**So draw samples $\mathbf{x}_n$ from $q$, multiply each value by its importance weight $\tilde w_n = \pi(\mathbf{x}_n)/q(\mathbf{x}_n)$, and average.**

$$
\mathbb{E}_\pi[\varphi(\mathbf{x})] \approx \frac{1}{N}\sum_{n=1}^{N} \tilde w_n\,\varphi(\mathbf{x}_n), \qquad \tilde w_n = \frac{\pi(\mathbf{x}_n)}{q(\mathbf{x}_n)}, \qquad \mathbf{x}_n \sim q(\mathbf{x})
$$

This estimate is unbiased, with one condition: $q$ can't be zero anywhere $\pi$ isn't. If $q$ never visits a region, no weight can make up for it.

### Example: the probability of a rare event

Importance sampling can help even when you're able to sample from the target. Take a standard Gaussian and ask for $P(X > 4)$. The answer is about $3.2 \times 10^{-5}$, so if you sample from the target directly, only about one sample in 30,000 gets past 4. With $q = \mathcal{N}(4, 1)$ as the proposal, half of them do.

```{code-cell} python
import numpy as np
from scipy import stats

def tail_prob_mc(n, rng):
    """Estimate P(X > 4), X ~ N(0, 1), by sampling from the target directly."""
    f = (rng.standard_normal(n) > 4.0).astype(float)
    return f.mean(), f.std() / np.sqrt(n)

def tail_prob_is(n, rng):
    """Estimate the same probability with the proposal q = N(4, 1)."""
    x = rng.normal(4.0, 1.0, n)
    w = stats.norm.pdf(x, 0.0, 1.0) / stats.norm.pdf(x, 4.0, 1.0)    # importance weights pi/q
    f = w * (x > 4.0)
    return f.mean(), f.std() / np.sqrt(n)
```

```{code-cell} python
rng = np.random.default_rng(0)
print(f"exact      : {stats.norm.sf(4.0):.3e}")
for name, estimator in [("plain MC", tail_prob_mc), ("importance", tail_prob_is)]:
    est, se = estimator(10_000, rng)
    print(f"{name:<11}: {est:.3e} +/- {se:.1e}")
```

With 10,000 direct samples, not one gets past 4, so the estimate is 0. With the same number of samples, importance sampling lands within 2% of the exact answer.

## What if we don't know the normalizing constant?

For the targets we really care about, such as a posterior $\pi(\mathbf{x}) = p(\mathbf{x} \mid \mathbf{y})$, we usually don't. All we can compute is the unnormalized version $\tilde\gamma(\mathbf{x}) = Z\,\pi(\mathbf{x})$. For a posterior, that's $\tilde\gamma(\mathbf{x}) = p(\mathbf{x}, \mathbf{y})$, with $Z = p(\mathbf{y})$.

**The fix is to estimate $Z$ from the same samples and divide by it.** Write the expectation as a ratio of two integrals, and use importance sampling for both.

$$
\mathbb{E}_\pi[\varphi(\mathbf{x})] = \frac{\int \varphi(\mathbf{x})\,\tilde\gamma(\mathbf{x})\,d\mathbf{x}}{\int \tilde\gamma(\mathbf{x})\,d\mathbf{x}} \approx \frac{\frac{1}{N}\sum_n \tilde w_n\,\varphi(\mathbf{x}_n)}{\frac{1}{N}\sum_n \tilde w_n}, \qquad \tilde w_n = \frac{\tilde\gamma(\mathbf{x}_n)}{q(\mathbf{x}_n)}
$$

It looks simpler with **normalized weights** $W_n$, which add up to 1. This is **self-normalized importance sampling (SNIS)**.

$$
\mathbb{E}_\pi[\varphi(\mathbf{x})] \approx \sum_{n=1}^{N} W_n\,\varphi(\mathbf{x}_n), \qquad W_n = \frac{\tilde w_n}{\sum_{m} \tilde w_m}
$$

In effect, we've replaced the target with a set of weighted samples, $\pi(\mathbf{x}) \approx \sum_n W_n\,\delta(\mathbf{x} - \mathbf{x}_n)$. The [particle filter](particle-filter.md) uses exactly this representation. And we get an estimate of the normalizing constant for free.

$$
\hat Z = \frac{1}{N}\sum_{n=1}^{N} \tilde w_n
$$

:::{note}
Because it's a ratio of two estimates, SNIS is slightly biased. The bias goes to zero as the number of samples grows.
:::

## How do we choose a proposal?

**A good proposal covers everywhere the target has high probability, without spreading itself too thin.** To see what goes wrong otherwise, let's take a target with two peaks, at $-20$ and $20$, and multiply it by 3 to get $\tilde\gamma$. The correct answers are a mean of 8 and $Z = 3$. The proposal will be $\mathcal{N}(0, s^2)$, and we'll vary its width $s$.

To measure how even the weights are, we use the **effective sample size (ESS)**, $1/\sum_n W_n^2$. If all the weights are equal, it's $N$. If one sample has all the weight, it's 1.

```{code-cell} python
def gamma_tilde(x):
    """Unnormalized target: a two-peak mixture multiplied by 3 (Z = 3, mean 8)"""
    return 3.0 * (0.3 * stats.norm.pdf(x, -20, 10) + 0.7 * stats.norm.pdf(x, 20, 10))

def snis(gamma_tilde, q_scale, n, rng):
    """Self-normalized importance sampling with the proposal q = N(0, q_scale^2)"""
    x = rng.normal(0.0, q_scale, n)
    w = gamma_tilde(x) / stats.norm.pdf(x, 0.0, q_scale)   # unnormalized weights
    W = w / w.sum()                                        # normalized weights
    return np.sum(W * x), w.mean(), 1.0 / np.sum(W**2)     # mean, Z, ESS
```

```{code-cell} python
for q_scale in [5, 30, 100]:
    runs = np.array([snis(gamma_tilde, q_scale, 5000, np.random.default_rng(s)) for s in range(20)])
    m, s = runs.mean(axis=0), runs.std(axis=0)
    print(f"q=N(0,{q_scale:>3}^2): mean={m[0]:5.2f} +/- {s[0]:.2f}, Z={m[1]:.3f} +/- {s[1]:.3f}, ESS={m[2]:6.0f}")
```

With a width of 5, the proposal barely reaches the peaks at $\pm 20$. The few samples that happen to land near one take almost all the weight, so out of 5,000 samples only 39 count, and the estimate changes wildly from run to run. A width of 30 covers both peaks, and both the mean and $Z$ come out right. A width of 100 still gives correct answers, but most of the samples land where there's little probability, so the ESS drops.

```{figure} ../figures/fig3_1_3a_proposal_width.png
:alt: Left, a proposal that is too narrow, where a few samples carry almost all the weight and the ESS is 11 of 300. Right, a proposal wide enough to cover both peaks, with an ESS of 186 of 300
:width: 100%
```

These two failures aren't equally bad. If the proposal is too wide, you just lose efficiency. If it's too narrow, you can't trust the answer at all. So when in doubt, give the proposal heavier tails than the target.

:::{note}
If you know the function $\varphi$ in advance, the best place to put your samples is where $\lvert\varphi(\mathbf{x})\rvert\,\pi(\mathbf{x})$ is large. That's why moving the proposal out into the tail worked so well for $P(X > 4)$.
:::

## Annealed importance sampling: when a good proposal is hard to find

In high dimensions, or when there are several peaks, it's hard to come up with one proposal that covers the target well. **Annealed importance sampling (AIS) starts from an easy distribution and moves toward the target through a series of in-between distributions, making many small corrections instead of one big one.**

Let the target be $p_0(\mathbf{x}) \propto f_0(\mathbf{x})$, and let $p_n(\mathbf{x}) \propto f_n(\mathbf{x})$ be a distribution that's easy to sample from. The prior is a typical choice. The distributions in between are blends of the two.

$$
f_j(\mathbf{x}) = f_0(\mathbf{x})^{\beta_j}\, f_n(\mathbf{x})^{1 - \beta_j}, \qquad 1 = \beta_0 > \beta_1 > \cdots > \beta_n = 0
$$

The number $\beta_j$ is called the inverse temperature. At 0 you have the easy distribution, and at 1 you have the target. Here's how to get one sample.

1. Start with a draw from the easy distribution, $\mathbf{v}_{n-1} \sim p_n$.
2. For $j = n-1, \dots, 1$, take one step of a Markov chain $T_j$ whose [stationary distribution](../ch2/stationary-distribution.md) is $p_j$, going from $\mathbf{v}_j$ to $\mathbf{v}_{j-1}$. A single step of [Metropolis-Hastings](metropolis-hastings.md) will do.
3. Use the last state, $\mathbf{x} = \mathbf{v}_0$, as the sample. Its weight is the product of the ratios between neighboring distributions along the way.

$$
w = \frac{f_{n-1}(\mathbf{v}_{n-1})}{f_n(\mathbf{v}_{n-1})}\cdot\frac{f_{n-2}(\mathbf{v}_{n-2})}{f_{n-1}(\mathbf{v}_{n-2})}\cdots\frac{f_0(\mathbf{v}_0)}{f_1(\mathbf{v}_0)}
$$

Neighboring distributions are nearly the same, so each ratio is close to 1 and the weights don't go to extremes. Why is this the right weight? If you treat the whole path $(\mathbf{v}_0, \dots, \mathbf{v}_{n-1})$ as one big variable, AIS is just ordinary importance sampling in that larger space. The average weight estimates the ratio of the two normalizing constants, $Z_0/Z_n$, so AIS is often used to compute hard ones like the marginal likelihood.

Let's go back to $\mathcal{N}(0, 5^2)$, the proposal that failed, and use it as the easy distribution. We'll raise the number of steps $K$ between it and the target. With $K = 1$, there's nothing in between.

```{code-cell} python
def ais(log_f0, log_fn, sample_fn, betas, n_chains, step, rng):
    """
    Annealed importance sampling. betas holds inverse temperatures rising from 0 (easy f_n) to 1 (target f_0).
    The in-between distributions are f_j = f_0^beta * f_n^(1 - beta), with one random walk Metropolis step at each.
    """
    log_fj = lambda x, beta: beta * log_f0(x) + (1.0 - beta) * log_fn(x)
    x = sample_fn(n_chains, rng)
    logw = np.zeros(n_chains)
    for beta_prev, beta in zip(betas[:-1], betas[1:]):
        logw += log_fj(x, beta) - log_fj(x, beta_prev)       # update the weights
        x_new = x + step * rng.standard_normal(n_chains)     # one MH step targeting f_j
        accept = np.log(rng.uniform(size=n_chains)) <= log_fj(x_new, beta) - log_fj(x, beta)
        x = np.where(accept, x_new, x)
    return x, logw
```

```{code-cell} python
log_f0 = lambda x: np.log(gamma_tilde(x))
log_fn = lambda x: stats.norm.logpdf(x, 0.0, 5.0)            # easy distribution: N(0, 5^2)
sample_fn = lambda n, rng: rng.normal(0.0, 5.0, n)

for K in [1, 10, 100, 1000]:
    runs = []
    for s in range(20):
        x, logw = ais(log_f0, log_fn, sample_fn, np.linspace(0, 1, K + 1), 500, 10.0, np.random.default_rng(s))
        w = np.exp(logw); W = w / w.sum()
        runs.append((np.sum(W * x), w.mean(), 1.0 / np.sum(W**2)))
    m, s = np.mean(runs, axis=0), np.std(runs, axis=0)
    print(f"K={K:>4}: mean={m[0]:5.2f} +/- {s[0]:.2f}, Z={m[1]:.3f} +/- {s[1]:.3f}, ESS={m[2]:4.0f}")
```

These runs use 500 samples each. With nothing in between, the ESS is 23 and the estimate of $Z$ is all over the place. With 1,000 steps, the same starting distribution gives $Z = 3.00$, and the ESS climbs to 469.

:::{note}
The formulas above number the distributions backward, from $n$ down to 0. The code simply raises $\beta$ from 0 to 1, which is the same thing. AIS was proposed by Neal (2001).
:::

That's it for methods that draw independent samples. Next, we'll look at what to do when even these break down.
