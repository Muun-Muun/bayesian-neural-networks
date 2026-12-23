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

# 3.2.3 Hamiltonian Monte Carlo

**Hamiltonian Monte Carlo (HMC)** uses the gradient of the log density to propose points that are far from the current one but still likely to be accepted. It's one of the most widely used MCMC methods for continuous distributions in high dimensions.

Picture yourself exploring the inside of a large bowl with your eyes closed. One way is to shuffle a step in some random direction, and step back if you've gone too high. That's [random walk Metropolis](metropolis-hastings.md). Another way is to get on a skateboard and push off hard in some random direction. The slope of the bowl steers you, so you cover a lot of ground without flying out over the edge. That's HMC.

## What does physics have to do with sampling?

Treat the variable we're sampling, $\boldsymbol{\theta}$, as the position of a particle, and the negative log density as its potential energy. Then add a second variable, a momentum $\mathbf{v}$, along with a kinetic energy. The total energy is called the **Hamiltonian**.

$$
\mathcal{H}(\boldsymbol{\theta}, \mathbf{v}) = \mathcal{E}(\boldsymbol{\theta}) + \mathcal{K}(\mathbf{v}), \qquad \mathcal{E}(\boldsymbol{\theta}) = -\log \tilde p(\boldsymbol{\theta}), \qquad \mathcal{K}(\mathbf{v}) = \tfrac{1}{2}\mathbf{v}^\top\boldsymbol{\Sigma}\,\mathbf{v}
$$

Here $\boldsymbol{\Sigma}$ is the inverse of the mass matrix. For now, let it be the identity. High probability means low energy, so the likely regions are valleys. The particle moves according to **Hamilton's equations**.

$$
\frac{d\boldsymbol{\theta}}{dt} = \frac{\partial\mathcal{H}}{\partial\mathbf{v}} = \boldsymbol{\Sigma}\,\mathbf{v}, \qquad \frac{d\mathbf{v}}{dt} = -\frac{\partial\mathcal{H}}{\partial\boldsymbol{\theta}} = -\nabla\mathcal{E}(\boldsymbol{\theta})
$$

**This motion conserves the total energy, preserves volume in the space of positions and momenta, and can be run backward in time.** Now define the joint distribution as $p(\boldsymbol{\theta}, \mathbf{v}) \propto \exp(-\mathcal{H})$. Since the energy never changes, every point on the path has the same joint density. However far you travel, the density doesn't drop. So if you propose the end of the path, it's always accepted.

## Following the path on a computer

We usually can't solve Hamilton's equations exactly, so we move forward in small time steps of size $\eta$. The simplest scheme, Euler's method, lets errors build up, and the energy keeps growing. **The leapfrog integrator updates the momentum by half a step, the position by a full step, and the momentum by another half step. It preserves volume exactly and can be run in reverse.**

$$
\mathbf{v}_{t+1/2} = \mathbf{v}_t - \frac{\eta}{2}\nabla\mathcal{E}(\boldsymbol{\theta}_t), \qquad
\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t + \eta\,\boldsymbol{\Sigma}\,\mathbf{v}_{t+1/2}, \qquad
\mathbf{v}_{t+1} = \mathbf{v}_{t+1/2} - \frac{\eta}{2}\nabla\mathcal{E}(\boldsymbol{\theta}_{t+1})
$$

The energy isn't conserved perfectly, but the errors don't pile up. As long as $\eta$ isn't too large, it just wobbles within a small range.

## The HMC algorithm

One step of HMC has three parts.

1. Draw a fresh momentum, $\mathbf{v} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}^{-1})$.
2. From the current position, take $L$ leapfrog steps to get a proposal $(\boldsymbol{\theta}^\star, \mathbf{v}^\star)$.
3. **Accept it with the probability below, which rejects only as much as the energy error calls for.**

$$
\alpha = \min\Big(1,\ \exp\big[\mathcal{H}(\boldsymbol{\theta}, \mathbf{v}) - \mathcal{H}(\boldsymbol{\theta}^\star, \mathbf{v}^\star)\big]\Big)
$$

If the integration were exact, the energy would stay the same and the acceptance probability would be 1. Why draw a new momentum every time? To change the energy level. Without that, the particle would stay on one energy contour forever.

```{code-cell} python
import numpy as np

def leapfrog(x, v, grad_E, eps, n_leapfrog):
    """Leapfrog integration: half a momentum step, a full position step, half a momentum step, repeated."""
    v = v - 0.5 * eps * grad_E(x)
    for i in range(n_leapfrog):
        x = x + eps * v
        if i < n_leapfrog - 1:
            v = v - eps * grad_E(x)
    v = v - 0.5 * eps * grad_E(x)
    return x, v

def hmc(E, grad_E, x0, eps, n_leapfrog, n_samples, seed=0):
    """Hamiltonian Monte Carlo. E(x) = -log p(x) is the potential energy."""
    rng = np.random.default_rng(seed)
    x = np.array(x0, dtype=float)
    samples, n_accept = np.empty((n_samples, len(x))), 0
    for t in range(n_samples):
        v = rng.standard_normal(len(x))                    # 1) draw a new momentum
        H_old = E(x) + 0.5 * v @ v
        x_new, v_new = leapfrog(x, v, grad_E, eps, n_leapfrog)   # 2) follow the path
        H_new = E(x_new) + 0.5 * v_new @ v_new
        if np.log(rng.uniform()) <= H_old - H_new:         # 3) reject only as much as the energy error requires
            x, n_accept = x_new, n_accept + 1
        samples[t] = x
    return samples, n_accept / n_samples

def rwm(E, x0, tau, n_samples, seed=0):
    rng = np.random.default_rng(seed)
    x = np.array(x0, dtype=float)
    samples, n_accept = np.empty((n_samples, len(x))), 0
    for t in range(n_samples):
        x_new = x + tau * rng.standard_normal(len(x))
        if np.log(rng.uniform()) <= E(x) - E(x_new):
            x, n_accept = x_new, n_accept + 1
        samples[t] = x
    return samples, n_accept / n_samples

def ess(x, max_lag=2000):
    """Effective sample size, summing the autocorrelation for as long as it stays positive."""
    x = x - x.mean(); n = len(x); var = x @ x / n
    tau = 1.0
    for lag in range(1, max_lag):
        r = (x[:-lag] @ x[lag:]) / (n * var)
        if r <= 0: break
        tau += 2 * r
    return n / tau
```

Let's compare it with random walk Metropolis on a 20-dimensional Gaussian where every pair of variables has a correlation of 0.9. One HMC step computes the gradient about 20 times, so to keep it fair, we'll run the random walk 20 times longer. We'll judge mixing by the sum of all the variables, which is the direction that mixes most slowly.

```{code-cell} python
D, rho = 20, 0.9                                           # 20 dimensions, correlation 0.9 between every pair
Sigma = rho * np.ones((D, D)) + (1 - rho) * np.eye(D)
P = np.linalg.inv(Sigma)
E = lambda x: 0.5 * x @ P @ x
grad_E = lambda x: P @ x
x0 = np.zeros(D)

hmc_xs, hmc_acc = hmc(E, grad_E, x0, eps=0.25, n_leapfrog=20, n_samples=5000)
rwm_xs, rwm_acc = rwm(E, x0, tau=0.17, n_samples=100_000)   # 20 times longer, to match the amount of computation
for name, xs, acc, cost in [("HMC", hmc_xs, hmc_acc, 5000 * 20), ("RWM", rwm_xs, rwm_acc, 100_000)]:
    s = xs.sum(axis=1)                                     # the direction that mixes most slowly
    print(f"{name}: acceptance={acc:.2f}, var of sum={s.var():6.1f} (exact {D + D * (D - 1) * rho:.1f}), "
          f"ESS={ess(s):7.1f} for {cost:,} evaluations")
```

For the same amount of computation, HMC gets an effective sample size of 1,709, and the random walk gets 32. That's more than 50 times better. The random walk has to keep its steps small enough for the narrow directions, so it barely moves along the long one. HMC's paths bend to follow the ridge and go a long way at once. Here's how the two move in two dimensions.

```{figure} ../figures/fig3_2_3a_hmc_vs_rwm.png
:alt: Left, 40 random walk steps stay in one corner of a long, narrow target. Right, 4 HMC trajectories of 25 leapfrog steps travel from one end of the target to the other
:width: 90%
```

## Tuning HMC

There are three things to set.

| Setting | Too small | Too large | What people usually do |
| --- | --- | --- | --- |
| Step size $\eta$ | It takes more computation to go the same distance | The integration error grows, and so do the rejections | Tune it automatically during burn-in, for an acceptance rate around 0.65 to 0.8 |
| Number of steps $L$ | Creeps along like a random walk | The path turns back, and computation is wasted | NUTS |
| Mass matrix $\boldsymbol{\Sigma}^{-1}$ | | | Estimate it from the covariance of the burn-in samples |

**The No-U-Turn Sampler (NUTS) sets the number of steps for you, by stopping when the path starts to turn back toward where it began.** It's the default sampler in probabilistic programming tools such as Stan, PyMC, and NumPyro. And if you match $\boldsymbol{\Sigma}$ to the covariance of the posterior, it has the effect of making a long, narrow distribution round, so the sampler moves equally well in every direction.

:::{note}
HMC with just one leapfrog step is called Langevin Monte Carlo, or MALA. Each move is a step along the gradient plus some Gaussian noise, so it looks a lot like gradient descent with noise added. Swap in minibatch gradients, and you have the starting point for SGLD, which we'll use on neural networks in [Chapter 7](../ch7/hmc-and-sgld.md).
:::

:::{note}
Because it needs gradients, HMC only works for continuous variables. If a variable is restricted, like a variance that has to be positive, take its logarithm to remove the restriction and sample that instead. Just remember to multiply the density by the Jacobian of the transformation.
:::

Once a sampler has run, how do you know you can trust what it gave you? [That's next](convergence.md).
