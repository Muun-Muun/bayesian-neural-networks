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

# 3.2.1 Metropolis-Hastings

The **Metropolis-Hastings (MH) algorithm** proposes a new state from the current one, then decides whether to accept it based on how probable the two states are under the target. It's simple, it works for almost any distribution, and the other MCMC methods grow out of it.

## Propose, then accept or reject

**Every step of MH has two parts: propose a move, then decide whether to make it.**

```{figure} ../figures/fig3_2_1a_mh_flow.png
:alt: Flowchart. From the current x, propose x prime, compute the acceptance probability A, and draw u. If u is at most A, move to x prime. Otherwise keep x. Record the state and repeat
:width: 100%
```

From the current state $x$, draw a candidate $x'$ from a **proposal distribution** $q(x' \mid x)$. The proposal is also called a kernel, and you're free to choose it as long as it meets a condition we'll get to below. Next, compute an acceptance probability $A$ and draw a random number $u$ between 0 and 1. **If $u \le A$, move to $x'$. If not, stay at $x$.** One detail matters here: when a move is rejected, you record $x$ again as the next sample.

### When the proposal is symmetric: the Metropolis algorithm

If the proposal is symmetric, so $q(x' \mid x) = q(x \mid x')$, the acceptance probability depends only on the target.

$$
A = \min\left(1, \frac{p^*(x')}{p^*(x)}\right)
$$

```{figure} ../figures/fig3_2_1b_accept_rule.png
:alt: A target density with the current point x. A proposal at a higher point is always accepted, and a proposal at a lower point is accepted with probability equal to the ratio of the densities
:width: 85%
```

If $x'$ is more probable than $x$, the ratio is above 1 and we always move. If $x'$ is less probable, we move with probability $p^*(x')/p^*(x)$. An optimizer only ever climbs. This rule sometimes goes downhill too, and that's what lets it explore the whole distribution.

### When it isn't symmetric: the Hastings correction

An asymmetric proposal may favor some states simply because of how it's built. The **Hastings correction** makes up for that.

$$
A = \min(1, \alpha), \qquad \alpha = \frac{p^*(x')\,q(x \mid x')}{p^*(x)\,q(x' \mid x)}
$$

:::{note}
The $q(x' \mid x)$ on the bottom says how often $x'$ gets proposed. The $q(x \mid x')$ on top says how easy it is to get back to $x$ from there. If it's easy to get back, the chain is more willing to try a place with lower probability.
:::

### You don't need the normalizing constant

Write the target as $p^*(x) = \tilde p(x)/Z$. The same $Z$ appears on the top and bottom of $\alpha$, so it cancels.

$$
\alpha = \frac{\left(\tilde p(x')/Z\right) q(x \mid x')}{\left(\tilde p(x)/Z\right) q(x' \mid x)} = \frac{\tilde p(x')\,q(x \mid x')}{\tilde p(x)\,q(x' \mid x)}
$$

We can almost never compute the normalizing constant $p(\mathcal{D})$ of a posterior. But the likelihood times the prior, $\tilde p(\boldsymbol{\theta}) = p(\mathcal{D} \mid \boldsymbol{\theta})\,p(\boldsymbol{\theta})$, is easy. This is the main reason MH is so useful in Bayesian inference.

### What a proposal has to do

The proposal has to be able to reach every place where the target isn't zero. A simple condition that guarantees it is

$$
x' \in \operatorname{supp}(p^*) \;\Rightarrow\; q(x' \mid x) > 0 \quad \text{for all } x
$$

If there's a region your proposals can never get to, it won't show up in your samples, no matter how long you run the chain.

## Why do the samples follow the target?

Let's write down the transition probabilities of the chain that MH creates. To go from $x$ to a different state $x'$, that state has to be proposed and then accepted. You stay put if you propose the state you're already in, or if you propose another one and it's rejected.

$$
p(x' \mid x) =
\begin{cases}
q(x' \mid x)\,A(x' \mid x) & x' \ne x \\
q(x \mid x) + \sum_{x'' \ne x} q(x'' \mid x)\left(1 - A(x'' \mid x)\right) & x' = x
\end{cases}
$$

We need to show that this chain satisfies [detailed balance](../ch2/stationary-distribution.md). Take two different states $x$ and $x'$, and suppose that $p^*(x)\,q(x' \mid x) > p^*(x')\,q(x \mid x')$. If it's the other way around, just swap the names. Then $\alpha(x' \mid x) < 1$, so $A(x' \mid x) = \alpha(x' \mid x)$. Going the other way, $\alpha(x \mid x') > 1$, so $A(x \mid x') = 1$. Put those in:

$$
\begin{aligned}
p^*(x)\,p(x' \mid x)
&= p^*(x)\,q(x' \mid x)\,\frac{p^*(x')\,q(x \mid x')}{p^*(x)\,q(x' \mid x)} = p^*(x')\,q(x \mid x') \\
&= p^*(x')\,q(x \mid x')\,A(x \mid x') = p^*(x')\,p(x \mid x')
\end{aligned}
$$

**Detailed balance holds, so $p^*$ is a stationary distribution of this chain.** If the chain is also irreducible and aperiodic, it's the only one, and the chain gets there from any starting point.

## How do we choose the proposal?

The algorithm is simple, but **how well it works depends heavily on the proposal.**

### Independence sampler

If the proposal ignores the current state, $q(x' \mid x) = q(x')$, you have an **independence sampler**. It's similar to importance sampling. A proposal that's positive everywhere, such as a Gaussian, is always valid in an unconstrained continuous space. But if $q$ looks very different from $p^*$, most moves get rejected.

### Random walk Metropolis

The most common proposal is a Gaussian centered on where you are now. This is **random walk Metropolis (RWM)**.

$$
q(\mathbf{x}' \mid \mathbf{x}) = \mathcal{N}(\mathbf{x}' \mid \mathbf{x}, \tau^2 \mathbf{I})
$$

It's symmetric, so no Hastings correction is needed. The question is how to set the step size $\tau$. Let's find out with a mixture of two Gaussians: means $-20$ and $20$, weights $0.3$ and $0.7$, and a standard deviation of $10$ for both.

```{code-cell} python
import numpy as np

def log_target(x, mu=(-20.0, 20.0), w=(0.3, 0.7), sigma=10.0):
    """Log density of the target, a mixture of two Gaussians."""
    mu, w = np.array(mu), np.array(w)
    dens = w * np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)
    return np.log(dens.sum() + 1e-300)

def random_walk_metropolis(log_p, x0, tau, n_steps, seed=0):
    """Metropolis algorithm with the proposal N(x, tau^2)."""
    rng = np.random.default_rng(seed)
    samples = np.empty(n_steps)
    x, lp, n_accept = x0, log_p(x0), 0
    for s in range(n_steps):
        x_new = x + tau * rng.standard_normal()      # propose x' ~ N(x, tau^2)
        lp_new = log_p(x_new)
        if np.log(rng.uniform()) <= lp_new - lp:     # accept if u <= p(x')/p(x)
            x, lp = x_new, lp_new
            n_accept += 1
        samples[s] = x                               # after a rejection, record x again
    return samples, n_accept / n_steps
```

We'll start at $x = 20$, take 1,000 steps with step sizes of 1, 8, and 500, and look at the acceptance rate and at how much time the chain spends around the left peak ($x < 0$).

```{code-cell} python
for tau in [1, 8, 500]:
    xs, acc = random_walk_metropolis(log_target, x0=20.0, tau=tau, n_steps=1000, seed=26)
    print(f"tau={tau:>3}: acceptance={acc:.2f}, fraction in left mode={np.mean(xs < 0):.2f}")
```

```{figure} ../figures/fig3_2_1c_mh_3d.png
:alt: Three chains and their histograms. With step size 1 the chain stays near its start. With 8 it moves between both peaks and matches the target. With 500 it gets stuck for long stretches
:width: 100%
```

With $\tau = 1$, almost every proposal is accepted. But the steps are so small that the chain just circles the right-hand peak where it started and never visits the left one. With $\tau = 500$, most proposals land far away where the probability is close to zero, and 96% are rejected. The chain sits at the same value for long stretches, like a staircase, and the histogram comes out jagged. With $\tau = 8$, it goes back and forth between both peaks, and the time it spends on the left matches the actual weight, 0.3.

:::{note}
So a high acceptance rate isn't always a good thing. For a $D$-dimensional Gaussian target, it's known that $\tau^2 = 2.38^2/D$, which gives an acceptance rate of about 0.234, is the most efficient choice as $D$ gets large. It's the balance point between jumping so far that you're rejected and moving so little that you don't get anywhere.
:::

### Combining proposals

If you have several useful proposals, you can mix them. A **mixture proposal** picks among basic proposals $q_k$ with weights $w_k$.

$$
q(\mathbf{x}' \mid \mathbf{x}) = \sum_{k=1}^{K} w_k\, q_k(\mathbf{x}' \mid \mathbf{x}), \qquad \sum_{k} w_k = 1
$$

If each $q_k$ is valid and every $w_k$ is positive, so is the mixture. You can also run proposals one after another, typically with each one changing only some of the variables. Gibbs sampling, in the next section, does exactly that.

:::{note}
There are fancier options too. Data-driven MCMC builds its proposals from the data, and adaptive MCMC changes the step size as it runs. If you adapt, you have to adapt less and less over time, or the chain may no longer converge to the right distribution.
:::

## Where should the chain start?

It has to start at a state with nonzero probability. The peak of the distribution, the MAP estimate, looks like the natural choice. But the gradient there is zero, and that can cause trouble for methods that use it, such as [Hamiltonian Monte Carlo](hamiltonian-monte-carlo.md). **It's better to start a little away from the MAP estimate. And wherever you start, throw away the first part as burn-in.**

The weak point of MH is that you have to choose a proposal yourself, and a poor choice means lots of rejections. [Gibbs sampling](gibbs-sampling.md) avoids that by using conditional distributions as its proposals.
