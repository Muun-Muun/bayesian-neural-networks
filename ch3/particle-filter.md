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

# 3.3.1 The Particle Filter

A **particle filter** represents the posterior of a state-space model, $p(\mathbf{z}_t \mid \mathbf{y}_{1:t})$, with a set of weighted samples, and updates that set each time an observation arrives. It's importance sampling, extended through time one step after another, with resampling along the way to clear out the particles that aren't helping.

Back to the GPS example from [Section 3.3](sequential-monte-carlo.md). A particle is one guess: "I'm here right now." A particle filter keeps hundreds of guesses going at once. The ones that agree with the readings survive, and the ones that don't are dropped.

:::{note}
State-space models and filtering get a chapter of their own, [Chapter 8](../ch8/index.md). If the model is linear and Gaussian, you don't need particles at all, because the Kalman filter gives you the exact answer.
:::

## Starting from importance sampling

If we can't sample from the target $\pi_t$ directly, we draw samples $\mathbf{z}^i_{1:t}$ from an easier **proposal distribution** $q_t$ and weight them by the ratio of the two. Normalize the weights, and you have [self-normalized importance sampling](importance-sampling.md).

$$
\tilde w^i_t = \frac{\tilde\gamma_t(\mathbf{z}^i_{1:t})}{q_t(\mathbf{z}^i_{1:t})}, \qquad W^i_t = \frac{\tilde w^i_t}{\sum_{j} \tilde w^j_t}, \qquad \pi_t(\mathbf{z}_{1:t}) \approx \sum_{i=1}^{N_s} W^i_t\, \delta(\mathbf{z}_{1:t} - \mathbf{z}^i_{1:t})
$$

Here $\tilde w^i_t$ are the unnormalized weights, and $W^i_t$ are the same weights scaled to add up to 1. **So the target is represented by $N_s$ particles with weights $W^i_t$, and any expectation is a weighted average, $\sum_i W^i_t\, \phi(\mathbf{z}^i_{1:t})$.**

The trouble is that $\mathbf{z}_{1:t}$ gets longer as time goes on. The higher the dimension, the harder it is to find a proposal that covers the high-probability region. If we did importance sampling from scratch at every time step, nearly all the samples would end up with useless weights.

## Sequential importance sampling: adding one step at a time

What if we keep the path so far, $\mathbf{z}^i_{1:t-1}$, and only add the new state $\mathbf{z}^i_t$? That's **sequential importance sampling (SIS)**. We choose the proposal to be the previous proposal times a one-step conditional.

$$
q_t(\mathbf{z}_{1:t}) = q_{t-1}(\mathbf{z}_{1:t-1})\, q_t(\mathbf{z}_t \mid \mathbf{z}_{1:t-1})
$$

Then the weights can be updated step by step too. **The new weight is the old weight times an incremental weight $\alpha_t$, so there's no need to go back over the whole path.**

$$
\tilde w_t(\mathbf{z}_{1:t}) = \tilde w_{t-1}(\mathbf{z}_{1:t-1})\,\alpha_t(\mathbf{z}_{1:t}), \qquad
\alpha_t(\mathbf{z}_{1:t}) = \frac{\tilde\gamma_t(\mathbf{z}_{1:t})}{\tilde\gamma_{t-1}(\mathbf{z}_{1:t-1})\, q_t(\mathbf{z}_t \mid \mathbf{z}_{1:t-1})}
$$

In a state-space model, $\tilde\gamma_t = p(\mathbf{y}_t \mid \mathbf{z}_t)\,p(\mathbf{z}_t \mid \mathbf{z}_{t-1})\,\tilde\gamma_{t-1}$, so this gets simpler.

$$
\alpha_t = \frac{p(\mathbf{y}_t \mid \mathbf{z}_t)\, p(\mathbf{z}_t \mid \mathbf{z}_{t-1})}{q_t(\mathbf{z}_t \mid \mathbf{z}_{1:t-1})}
$$

:::{note}
Multiply enough weights together and the numbers underflow to zero. In code, we add log weights instead and normalize them with log-sum-exp.
:::

### Weight degeneracy

SIS has a serious weakness. As time goes on, one particle ends up with almost all the weight, and the others drop to nearly zero. This is called **weight degeneracy**.

It happens because each particle has to explain every observation so far, all on its own. A weight is a long product of likelihoods, so the gaps between particles grow exponentially with time. After normalizing, only the best path has a weight near 1. On the left below is SIS with 5 particles. In just a few steps, one of them has it all.

```{figure} ../figures/fig3_3_1a_sis_vs_sisr.png
:alt: Bubble size shows the weight of 5 particles over 7 steps. Left, with SIS, one particle takes over. Right, with resampling at every step, the weight stays spread across several particles
:width: 95%
```

## Resampling: keeping the weight spread out

**Don't keep carrying particles with tiny weights. At every step, redraw the particles in proportion to their weights, and extend only the ones that survive.** This is **resampling**, and SIS with resampling is called **SISR**.

Here's one step of SISR.

1. Draw $N_s$ ancestor indices $a^i_{t-1}$ in proportion to the previous weights $W^{1:N_s}_{t-1}$, and replace the particles with $\mathbf{z}^{a^i}_{1:t-1}$. Set every weight back to $1/N_s$.
2. Extend each particle by one step, $\mathbf{z}^i_t \sim q_t(\mathbf{z}_t \mid \mathbf{z}^i_{1:t-1})$.
3. Compute the incremental weights $\tilde w^i_t = \alpha^i_t$ and normalize them.

The right side of the figure shows SISR. The gray lines connect each particle to the ancestor it was copied from, and the weight is now shared among several particles. Heavy particles get copied more than once and light ones disappear, so the particles keep gathering where the probability is high.

:::{note}
Resampling doesn't change the answer on average. If you draw indices in proportion to $W^i$, the expected value of the average over the resampled particles equals the original weighted average $\sum_i W^i f(\mathbf{z}^i)$. It does add some noise, though, so how you draw them matters. That's the topic of the [next section](resampling.md).
:::

### The bootstrap filter

The simplest SISR uses the model's own dynamics $p(\mathbf{z}_t \mid \mathbf{z}_{t-1})$ as the proposal. That's the **bootstrap filter**. The dynamics cancel in the incremental weight, and only the likelihood of the observation is left.

$$
\alpha_t = \frac{p(\mathbf{y}_t \mid \mathbf{z}_t)\, p(\mathbf{z}_t \mid \mathbf{z}_{t-1})}{p(\mathbf{z}_t \mid \mathbf{z}_{t-1})} = p(\mathbf{y}_t \mid \mathbf{z}_t)
$$

This is exactly the predict, weight, resample cycle from Section 3.3. All it asks is that you can simulate the dynamics, so it works even for models such as differential equations, where it's hard to write down a transition probability.

Let's try it on a one-dimensional nonlinear state-space model. The state $z_t$ moves according to a nonlinear function, and the observation $y_t$ is the state plus noise.

$$
z_t = \frac{z_{t-1}}{2} + \frac{25\, z_{t-1}}{1 + z_{t-1}^2} + 8\cos(1.2\,t) + v_t, \qquad y_t = z_t + w_t, \qquad v_t \sim \mathcal{N}(0, 10),\ w_t \sim \mathcal{N}(0, 4)
$$

The dynamics are nonlinear, so a Kalman filter wouldn't be exact here. Below are one function that generates data from the model and one that runs the filter. The `resample` argument switches between SISR and SIS.

```{code-cell} python
import numpy as np

def logsumexp(a):
    m = np.max(a)
    return m + np.log(np.sum(np.exp(a - m)))

def simulate_ssm(T, q=10.0, r=4.0, seed=0):
    """Generate hidden states z and observations y from a nonlinear state-space model."""
    rng = np.random.default_rng(seed)
    z, y = np.empty(T), np.empty(T)
    z_prev = rng.normal(0.0, np.sqrt(5.0))
    for t in range(T):
        z[t] = z_prev / 2 + 25 * z_prev / (1 + z_prev**2) + 8 * np.cos(1.2 * (t + 1)) \
               + rng.normal(0.0, np.sqrt(q))
        y[t] = z[t] + rng.normal(0.0, np.sqrt(r))
        z_prev = z[t]
    return z, y

def particle_filter(y, n_particles, q=10.0, r=4.0, resample=True, seed=0):
    """
    Bootstrap particle filter (resample=True) or SIS (resample=False).
    The proposal is the dynamics p(z_t | z_{t-1}), and the incremental weight is the likelihood p(y_t | z_t).
    """
    rng = np.random.default_rng(seed)
    T, N = len(y), n_particles
    z = rng.normal(0.0, np.sqrt(5.0), N)                 # z_0 ~ p(z_0)
    logw = np.full(N, -np.log(N))                        # normalized log weights
    means, ess, log_Z = np.empty(T), np.empty(T), 0.0
    for t in range(T):
        if resample:                                     # draw ancestors in proportion to the weights
            a = rng.choice(N, size=N, p=np.exp(logw))
            z, logw = z[a], np.full(N, -np.log(N))
        # 1) predict: move one step with the dynamics
        z = z / 2 + 25 * z / (1 + z**2) + 8 * np.cos(1.2 * (t + 1)) + rng.normal(0.0, np.sqrt(q), N)
        # 2) weight: multiply by the likelihood (add, in logs)
        loglik = -0.5 * np.log(2 * np.pi * r) - 0.5 * (y[t] - z)**2 / r
        logw_un = logw + loglik
        log_Z += logsumexp(logw_un)                      # accumulate the estimate of log p(y_t | y_{1:t-1})
        logw = logw_un - logsumexp(logw_un)
        W = np.exp(logw)
        means[t], ess[t] = np.sum(W * z), 1.0 / np.sum(W**2)
    return dict(means=means, ess=ess, log_Z=log_Z)
```

We'll run SIS and SISR with 500 particles and compare two numbers: the error of the posterior mean (RMSE), and the **effective sample size (ESS)**, $1/\sum_i (W^i_t)^2$. The ESS is close to the number of particles $N_s$ when the weights are even, and close to 1 when one particle has all the weight.

```{code-cell} python
z, y = simulate_ssm(T=50, seed=1)
for name, rs in [("SIS ", False), ("SISR", True)]:
    out = particle_filter(y, n_particles=500, resample=rs, seed=0)
    rmse = np.sqrt(np.mean((out["means"] - z)**2))
    print(f"{name}: RMSE={rmse:5.2f}, ESS at t=1,10,50 = "
          f"{out['ess'][0]:6.1f}, {out['ess'][9]:6.1f}, {out['ess'][-1]:6.1f}")
```

With SIS, the ESS is down to 2.6 after only 10 steps. Out of 500 particles, just two or three are doing any work. With SISR, it's still above 300 after 50 steps, and the error is 1.52, smaller than the standard deviation of the observation noise, which is 2. In the figure, the light green dots are the particles at each time step, and the dashed line is their weighted average.

```{figure} ../figures/fig3_3_1b_bootstrap_result.png
:alt: The particle filter mean closely follows the true state over 50 steps, with the particles spread around it
:width: 100%
```

### Path degeneracy

Resampling keeps the weights from collapsing, but it causes a different problem. Every time we resample, some particles are copied and some disappear. Trace the survivors back through their ancestors, and you soon find only a few. This is **path degeneracy**.

Here we ran 10 particles for 20 steps and drew in green only the ancestors of the particles still alive at the end. Go back past step 17, and every path merges into a single particle. How far back you have to go for that to happen is called the **coalescence time**.

```{figure} ../figures/fig3_3_1c_path_degeneracy.png
:alt: Ancestor paths of 10 particles over 20 steps. All the surviving paths merge into one common ancestor at step 17
:width: 95%
```

This does no harm if you only want the distribution at the current time, $p(\mathbf{z}_t \mid \mathbf{y}_{1:t})$. But if you want the whole path, $p(\mathbf{z}_{1:t} \mid \mathbf{y}_{1:t})$, the distant past is represented by just one particle. One way to reduce the problem is to resample only when you need to, and we'll do that in the [next section](resampling.md).

## The probability of all the data

Along with the posterior, a particle filter estimates the probability of all the observations, the marginal likelihood $Z_T = p(\mathbf{y}_{1:T})$. **At each step, the average unnormalized weight $\hat Z_t$ estimates $p(\mathbf{y}_t \mid \mathbf{y}_{1:t-1})$. Multiply them all together and you have an estimate of the marginal likelihood.**

$$
\hat Z_T = \prod_{t=1}^{T} \hat Z_t, \qquad \hat Z_t = \frac{1}{N_s}\sum_{i=1}^{N_s} \tilde w^i_t
$$

That's what `log_Z` holds in the code, as a logarithm. You'd use it to estimate the parameters of a model or to [compare two models](../ch1/model-selection.md). Let's run the filter 20 times each for a few different numbers of particles.

```{code-cell} python
for N in [50, 500, 5000]:
    logZ = [particle_filter(y, n_particles=N, seed=s)["log_Z"] for s in range(20)]
    print(f"N={N:>5}: log Z = {np.mean(logZ):7.2f} +/- {np.std(logZ):.2f}")
```

The more particles we use, the less the estimates vary. Why is the average of the log lower when there are few particles? The estimate $\hat Z_T$ itself is unbiased, but taking the logarithm pulls the average down.

:::{note}
The example is based on the nonlinear benchmark in Gordon, Salmond, and Smith (1993), the paper that introduced the bootstrap filter. We simplified the observation equation to $y_t = z_t + w_t$.
:::

Resampling is what made this work, but it added some noise of its own. Next, we'll see [how to resample with less noise](resampling.md), and how to do it less often.
