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

# 3.3.2 Resampling Methods

**Resampling** takes a set of weighted particles, redraws them in proportion to their weights, and gives you a set where all the weights are equal. Heavy particles get copied several times, and light ones disappear. In the [particle filter](particle-filter.md), this is what kept all the weight from ending up on one particle.

Think of a raffle. Each particle gets tickets in proportion to its weight, and you draw $N$ times. A particle with lots of tickets wins several times, and one with few may not win at all. The trouble is that luck gets involved. Among particles with the same number of tickets, one might win three times while another is eliminated. In this section, we'll see how to take some of the luck out, and how to hold the raffle only when it's needed.

## Does resampling change the estimate?

With weighted particles $\lbrace (W^i, \mathbf{z}^i) \rbrace$, our estimate of an expectation is the weighted average $\sum_i W^i f(\mathbf{z}^i)$. Draw one index $A$ with probabilities $(W^1, \dots, W^N)$. On average, the function value at the particle you drew equals that weighted average.

$$
\mathbb{E}_A\!\left[f(\mathbf{z}^A)\right] = \sum_{i=1}^{N} p(A = i)\, f(\mathbf{z}^i) = \sum_{i=1}^{N} W^i f(\mathbf{z}^i)
$$

**So if you draw $N$ indices and take a plain average, its expected value is the original weighted average. Resampling is unbiased.** But the draw is random, so it does add variance. All the methods below are unbiased. What sets them apart is how much variance they add.

## How do we draw the indices?

Most resampling methods work the same way. Add up the weights one by one to make a staircase, which is the CDF of the weights. Then take a uniform random number $U^{(i)}$ and see which step it lands on. **If $U^{(i)}$ lands on step $a$, then $a$ is the ancestor of the $i$-th new particle.**

$$
\sum_{j=1}^{a-1} W^j \le U^{(i)} < \sum_{j=1}^{a} W^j \quad\Longrightarrow\quad A^i = a
$$

This is the [inverse CDF method](simple-distributions.md) for a discrete distribution. Each step is as tall as its weight, so a heavier particle is more likely to be hit. If the random numbers are sorted, one pass up the staircase is enough, and the whole thing takes $O(N)$ time.

The methods differ only in how they produce the uniform numbers $U^{(1)}, \dots, U^{(N)}$.

```{figure} ../figures/fig3_3_2a_resampling_schemes.png
:alt: The same weight staircase with 5 uniform numbers from each method. Multinomial leaves gaps and clusters, with offspring 0, 3, 0, 2, 0. Stratified puts one number in each band, with offspring 0, 2, 1, 2, 0. Systematic spaces them evenly, with offspring 1, 1, 1, 1, 1
:width: 100%
```

### Multinomial resampling

The simplest way is to draw $N$ independent uniform numbers. It's easy to code, but the variance is high. Even if every weight is $1/N$, the chance that a given particle is never drawn is $(1 - 1/N)^N \approx e^{-1} \approx 0.37$. So 37% of a set of identical particles would vanish just from bad luck. In the left panel, two of the random numbers land almost on top of each other and the top of the axis is left empty. Particle 2 gets drawn three times, and particle 5 is gone.

### Stratified resampling

Split $[0, 1)$ into $N$ bands of length $1/N$, and draw one random number in each.

$$
U^{(i)} \sim \mathrm{U}\!\left(\frac{i-1}{N},\ \frac{i}{N}\right)
$$

Now the numbers are spread over the whole axis, so they can't all pile up in one place.

### Systematic resampling

Draw just one random number, $u \sim \mathrm{U}(0, 1)$, and share it across all the bands.

$$
U^{(i)} = \frac{i - 1 + u}{N}
$$

The numbers are now exactly $1/N$ apart. A particle with weight $W^i$ is drawn either $\lfloor N W^i \rfloor$ times or once more than that, so its number of copies is never off from the expected $N W^i$ by more than 1.

### Comparing the three

Let's code all three, give 100 particles uneven weights, resample 5,000 times, and see how much the average moves around. We'll also count how many particles get lost when all the weights are equal.

```{code-cell} python
import numpy as np

def icdf(weights, u):
    """Find which step of the cumulative weight staircase each sorted uniform number lands on."""
    idx = np.searchsorted(np.cumsum(weights), u)
    return np.clip(idx, 0, len(weights) - 1)

def multinomial(weights, rng):
    n = len(weights)
    return icdf(weights, np.sort(rng.uniform(size=n)))         # N independent random numbers

def stratified(weights, rng):
    n = len(weights)
    return icdf(weights, (np.arange(n) + rng.uniform(size=n)) / n)   # one random number per band

def systematic(weights, rng):
    n = len(weights)
    return icdf(weights, (np.arange(n) + rng.uniform()) / n)   # one random number shared by every band
```

```{code-cell} python
rng = np.random.default_rng(0)
N, n_repeats = 100, 5000
z = rng.standard_normal(N)                      # particle positions
W = rng.exponential(size=N); W /= W.sum()       # uneven weights
print(f"weighted mean before resampling: {np.sum(W * z):.4f}")

W_equal = np.full(N, 1.0 / N)
for name, resample in [("multinomial", multinomial), ("stratified", stratified), ("systematic", systematic)]:
    means = np.array([z[resample(W, rng)].mean() for _ in range(n_repeats)])
    lost = np.mean([N - len(np.unique(resample(W_equal, rng))) for _ in range(n_repeats)]) / N
    print(f"{name:<11}: mean={means.mean():.4f}, std={means.std():.4f}, "
          f"particles lost with equal weights={lost * 100:4.1f}%")
```

All three averages agree with the weighted mean before resampling, 0.034, so they really are unbiased. The standard deviation is 0.10 for multinomial and just under 0.05 for the other two, about half as much. And when the weights are equal, multinomial resampling loses 36.6% of the particles, while stratified and systematic lose none.

:::{note}
In practice, systematic resampling often has the lowest variance and is widely used, while stratified resampling has better theoretical guarantees. Multinomial resampling isn't recommended, because it's been proven to have higher variance than stratified resampling.
:::

## Do we have to resample every time?

Resampling has a price. Copying and dropping particles leads to [path degeneracy](particle-filter.md), where the survivors share fewer and fewer ancestors, and even the best method adds a little variance. But if you never resample, you're back to SIS, and the weights collapse.

**The compromise is to resample only once the weights have become uneven enough, and to measure that with the effective sample size (ESS).** Resampling only when the ESS falls below some threshold, such as $N/2$, is called **adaptive resampling**.

$$
\mathrm{ESS}(W^{1:N}) = \frac{1}{\sum_{n=1}^{N} (W^n)^2}
$$

If $k$ particles share the weight equally and the rest have none, each of the $k$ has weight $1/k$, and the ESS is exactly $k$. So it's always between 1 and $N$, and you can read it as the number of particles that are actually working.

:::{note}
This ESS only looks at how even the weights are. The ESS we used for [MCMC](convergence.md) measures correlation between samples. It has the same name but a different definition.
:::

If we skip resampling at some step, we don't reset the weights. We keep multiplying them by the incremental weights. Let's try this on the model from the last section, and compare it with resampling at every step.

```{code-cell} python
def logsumexp(a):
    m = np.max(a)
    return m + np.log(np.sum(np.exp(a - m)))

def simulate_ssm(T, q=10.0, r=4.0, seed=0):
    rng = np.random.default_rng(seed)
    z, y = np.empty(T), np.empty(T)
    z_prev = rng.normal(0.0, np.sqrt(5.0))
    for t in range(T):
        z[t] = z_prev / 2 + 25 * z_prev / (1 + z_prev**2) + 8 * np.cos(1.2 * (t + 1)) \
               + rng.normal(0.0, np.sqrt(q))
        y[t] = z[t] + rng.normal(0.0, np.sqrt(r))
        z_prev = z[t]
    return z, y

def particle_filter_adaptive(y, n_particles, ess_min, q=10.0, r=4.0, seed=0):
    """
    Bootstrap filter that does systematic resampling only when the ESS falls below ess_min.
    ess_min = n_particles resamples at every step, and 0 never resamples (SIS).
    """
    rng = np.random.default_rng(seed)
    T, N = len(y), n_particles
    z = rng.normal(0.0, np.sqrt(5.0), N)
    logw = np.full(N, -np.log(N))
    means, ess, resampled = np.empty(T), np.empty(T), np.zeros(T, dtype=bool)
    for t in range(T):
        z = z / 2 + 25 * z / (1 + z**2) + 8 * np.cos(1.2 * (t + 1)) + rng.normal(0.0, np.sqrt(q), N)
        logw = logw - 0.5 * (y[t] - z)**2 / r
        logw -= logsumexp(logw)
        W = np.exp(logw)
        means[t], ess[t] = np.sum(W * z), 1.0 / np.sum(W**2)
        if ess[t] < ess_min:                         # resample only when the weights are uneven
            a = systematic(W, rng)
            z, logw = z[a], np.full(N, -np.log(N))
            resampled[t] = True
    return dict(means=means, ess=ess, resampled=resampled)
```

```{code-cell} python
z_true, y = simulate_ssm(T=50, seed=1)
N = 500
for name, ess_min in [("always", N), ("adaptive", N / 2)]:
    runs = [particle_filter_adaptive(y, N, ess_min, seed=s) for s in range(20)]
    rmse = np.mean([np.sqrt(np.mean((o["means"] - z_true)**2)) for o in runs])
    n_res = np.mean([o["resampled"].sum() for o in runs])
    print(f"{name:<8}: resampling steps={n_res:4.1f} of 50, RMSE={rmse:.3f}")
```

With the threshold at $N/2$, the filter resamples at only 32 of the 50 steps, and the error is the same as when it resamples every time. The figure shows the ESS during one run. Resampling happens only at the green dots, where the ESS has dropped below the line.

```{figure} ../figures/fig3_3_2b_adaptive_resampling.png
:alt: Effective sample size over 50 steps with a threshold at half the number of particles. Green dots below the line mark the steps where resampling is triggered
:width: 95%
```

:::{note}
The observations in this example are fairly precise, so the weights become uneven quickly. When observations are less precise, the ESS falls more slowly, and you save even more resampling steps.
:::

That brings us to the end of the chapter. You now have three ways to draw samples: independently, by following a Markov chain, and by carrying a set of particles through time. [Chapter 4](../ch4/index.md) takes up a very different kind of model, one that puts a probability distribution over whole functions.
