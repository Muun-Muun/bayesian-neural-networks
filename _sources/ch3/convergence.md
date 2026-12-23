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

# 3.2.4 MCMC Convergence

**Convergence diagnostics** check two things: whether your MCMC samples really look like they came from the target, and whether you have enough of them. MCMC promises that you'll get to the target distribution if you run it long enough. It doesn't tell you whether you're there yet.

Suppose you visit a city for the first time and want to know how expensive it is. If you only walk around your hotel, you might decide the whole city is expensive, when really it's just that neighborhood. Now suppose several people start out in different neighborhoods, look around on their own, and then compare notes. If they all agree, you can believe the answer. Checking MCMC works the same way.

## How long until the chain reaches the target?

The number of steps a chain needs to forget where it started and get close to its [stationary distribution](../ch2/stationary-distribution.md) is called the **mixing time**. In theory, it depends on how close the second-largest eigenvalue of the transition matrix is to 1. In real problems, we can't compute that.

**The usual cause of slow mixing is that the high-probability regions are connected only by narrow, low-probability passages.** Distributions with several peaks are like this. A chain can stay stuck on one peak for a long time and look perfectly converged. So instead of relying on theory, we look at the samples themselves.

## Trace plots: what should you look for?

The first thing to do is make a **trace plot**, with the value of each sample drawn in order. **Start several chains from widely spread points and plot them together. They should all move over the same range and overlap until you can't tell them apart.** A single chain can't tell you about the places it never visited.

Here's the two-peak distribution from [Section 3.2.1](metropolis-hastings.md), with chains started at $-60$, $-20$, $20$, and $60$, for two different step sizes $\tau$.

```{figure} ../figures/fig3_2_4a_trace_plots.png
:alt: Left, with step size 1, four chains drift slowly in different places and disagree. Right, with step size 30, the four chains overlap completely
:width: 100%
```

With $\tau = 1$, each chain drifts slowly around a different place. With $\tau = 30$, all four sweep quickly over the same range, and you can't tell which is which.

## R-hat: the trace plot as a number

**$\hat R$** (say "R-hat"), also called the potential scale reduction factor, puts a number on it. With $M$ chains of length $N$, compute the variance within the chains, $W$, and the variance between the chain means, $B$.

$$
W = \frac{1}{M}\sum_{m=1}^{M} s_m^2, \qquad B = \frac{N}{M - 1}\sum_{m=1}^{M} (\bar\theta_m - \bar\theta)^2, \qquad \hat R = \sqrt{\frac{\frac{N-1}{N}W + \frac{1}{N}B}{W}}
$$

**If all the chains are exploring the same distribution, their means agree and $\hat R$ is close to 1. If each chain is stuck somewhere different, the variance between them is large and $\hat R$ goes well above 1.** The usual rule of thumb is to accept anything below 1.01.

## Effective sample size: how many samples do you really have?

Each MCMC sample looks like the ones around it, so $N$ of them carry less information than $N$ independent ones. Let the **autocorrelation** $\rho_t$ be the correlation between samples $t$ steps apart. Then the **effective sample size (ESS)** is

$$
N_{\text{eff}} = \frac{N}{1 + 2\sum_{t=1}^{\infty}\rho_t}
$$

**It means that the average of your $N$ correlated samples is as accurate as an average of $N_{\text{eff}}$ independent ones.** This is the number to use in place of $N$ in the standard error $\sigma/\sqrt{N}$ from [Section 3.1](monte-carlo.md). The faster the autocorrelation falls to 0, the larger the ESS.

:::{note}
In [importance sampling](importance-sampling.md) and the [particle filter](particle-filter.md), the ESS measures how even the weights are. It has the same name but a different definition.
:::

Let's turn both diagnostics into functions and try them on the experiment above. We'll throw away the first half of each chain as burn-in.

```{code-cell} python
import numpy as np

def log_target(x, mu=(-20.0, 20.0), w=(0.3, 0.7), sigma=10.0):
    comps = [np.log(wk) - 0.5 * ((x - m) / sigma)**2 for wk, m in zip(w, mu)]
    return np.logaddexp(*comps)

def random_walk_metropolis(log_p, x0, tau, n_steps, seed=0):
    rng = np.random.default_rng(seed)
    samples = np.empty(n_steps)
    x, lp = x0, log_p(x0)
    for s in range(n_steps):
        x_new = x + tau * rng.standard_normal()
        lp_new = log_p(x_new)
        if np.log(rng.uniform()) <= lp_new - lp:
            x, lp = x_new, lp_new
        samples[s] = x
    return samples

def r_hat(chains):
    """chains: (number of chains M, length N). Compares the variance between chains with the variance within them."""
    M, N = chains.shape
    W = chains.var(axis=1, ddof=1).mean()                 # within-chain variance
    B = N * chains.mean(axis=1).var(ddof=1)               # between-chain variance
    var_plus = (N - 1) / N * W + B / N
    return np.sqrt(var_plus / W)

def effective_sample_size(chains):
    """Effective sample size from the autocorrelation averaged over several chains."""
    M, N = chains.shape
    x = chains - chains.mean(axis=1, keepdims=True)
    var = np.mean(x**2)
    tau = 1.0
    for lag in range(1, N // 2):
        rho = np.mean(x[:, :-lag] * x[:, lag:]) / var
        if rho <= 0.05: break
        tau += 2 * rho
    return M * N / tau
```

```{code-cell} python
starts = [-60.0, -20.0, 20.0, 60.0]                       # starting points, spread out on purpose
for tau in [1.0, 8.0, 30.0]:
    chains = np.array([random_walk_metropolis(log_target, x0, tau, 4000, seed=i) for i, x0 in enumerate(starts)])
    chains = chains[:, 2000:]                             # drop the first half as burn-in
    print(f"tau={tau:>4}: chain means={np.round(chains.mean(axis=1), 1)}, R-hat={r_hat(chains):.3f}, "
          f"ESS={effective_sample_size(chains):6.1f} of {chains.size}")
```

With $\tau = 1$, $\hat R$ is 1.93, a clear fail, and 8,000 samples are worth only about 22. With $\tau = 8$, the chain means range from 3 to 14, and $\hat R = 1.03$ just misses the cutoff. The best is $\tau = 30$, with $\hat R = 1.004$ and an ESS of 1,203. In Section 3.2.1, we looked at a single chain of 1,000 steps and decided that $\tau = 8$ was about right. Run several chains and check them properly, and it turns out that bigger steps are better.

:::{note}
An $\hat R$ close to 1 is necessary, but it's not proof. If every chain is stuck on the same peak, $\hat R$ will be 1. That's why you spread out the starting points.
:::

## What if it converges slowly?

| Remedy | What it does |
| --- | --- |
| Drop the burn-in | Throw away the early part that still depends on the starting point. Keep the samples from after the chains have merged in the trace plot |
| Run several chains | A few medium-length chains are easier to check than one long one, and you can run them in parallel |
| Thinning | Save only one sample every few steps. It adds no information, but it saves storage |
| Reparameterize | Change the variables so the distribution has a shape that's easier to sample |

**Reparameterization** matters most in hierarchical models. When a hyperparameter $\sigma$ gets small, the range of the lower-level variables $\theta_j \sim \mathcal{N}(\mu, \sigma^2)$ shrinks sharply, and the distribution takes on the shape of a funnel (known as Neal's funnel). No single step size can explore both the wide part and the narrow part. Write $\theta_j = \mu + \sigma\,\tilde\theta_j$ with $\tilde\theta_j \sim \mathcal{N}(0, 1)$ instead, and the variables you sample are independent under the prior, so the funnel goes away. This is called the **non-centered parameterization**.

Everything so far has aimed at one fixed target. But what if new data keeps coming in and the target won't stay still? For that, we turn to [sequential Monte Carlo](sequential-monte-carlo.md).
