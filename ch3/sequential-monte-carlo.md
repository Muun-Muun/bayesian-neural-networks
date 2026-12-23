# 3.3 Sequential Monte Carlo

**Sequential Monte Carlo (SMC)** draws samples from a series of related distributions, one after another. You create one set of samples, and each time the distribution changes a little, you adjust that set until it fits the new one.

Think of the map on your phone showing where you are. GPS readings are noisy, so if the app believed each one as it came in, your dot would jump all over the place. Instead, it combines two things. One is a prediction: "you were here a second ago, and you're walking at about this speed, so you should be around here now." The other is the new reading. Every time a reading arrives, the belief about where you are, which is a posterior, shifts a little.

## Why not just use MCMC?

[MCMC](mcmc.md) samples from one fixed target. When a new observation arrives, the target changes, and you'd have to run the chain again for the new one. If readings come in every second and you have to start over from burn-in each time, you'll never keep up.

And it's wasteful, because the distribution a moment ago and the distribution now are usually very similar. **SMC keeps the samples from the last distribution. It reweights them for the new observation and moves them, and they become samples from the next one.** So you can update your answer as soon as an observation comes in.

## What does SMC sample from?

**The goal is to get samples from a series of related distributions $\pi_t$, for $t = 1, \dots, T$, one after another.** If $\tilde\gamma_t$ is the unnormalized target, then

$$
\pi_t(\mathbf{z}_{1:t}) = \frac{1}{Z_t}\,\tilde\gamma_t(\mathbf{z}_{1:t}), \qquad Z_t = \int \tilde\gamma_t(\mathbf{z}_{1:t})\, d\mathbf{z}_{1:t}
$$

As with MCMC, you don't need to know the normalizing constant $Z_t$. It's enough to be able to compute $\tilde\gamma_t$. In SMC, each sample is called a **particle**. There's nothing special about that. It's just another word for a sample.

### Particle filtering

The best-known use is estimating the hidden state in a state-space model. A hidden state $\mathbf{z}_t$ moves as a [Markov chain](../ch2/markov-chain.md), and at each time step we get a noisy observation $\mathbf{y}_t$. The target is

$$
\tilde\gamma_t(\mathbf{z}_{1:t}) = p(\mathbf{z}_{1:t}, \mathbf{y}_{1:t}) = p(\mathbf{z}_1)\,p(\mathbf{y}_1 \mid \mathbf{z}_1)\prod_{s=2}^{t} p(\mathbf{z}_s \mid \mathbf{z}_{s-1})\,p(\mathbf{y}_s \mid \mathbf{z}_s)
$$

With GPS, $\mathbf{z}_t$ is where you really are and $\mathbf{y}_t$ is the reading. We care about the distribution at every time step, $\pi_t(\mathbf{z}_t) = p(\mathbf{z}_t \mid \mathbf{y}_{1:t})$. Computing it with SMC is called particle filtering.

### SMC samplers

You can use SMC even when nothing is changing over time. Say all you want is a single posterior $p(\mathbf{z} \mid \mathcal{D})$. You can make up a series of in-between distributions that starts somewhere easy and ends at the target, then follow them one by one. Now only the last distribution, $\pi_T$, matters. The rest are there to make the job easier. It's the same idea as [annealed importance sampling](importance-sampling.md), and it can handle the kind of two-peak distribution where MH got stuck on one side.

## Predict, weight, resample

One step of a particle filter has three parts. **Move the particles forward according to the dynamics (predict). Give a large weight to the ones that fit the new observation (weight). Then copy the heavy ones and drop the light ones (resample).**

```{figure} ../figures/fig3_3a_pf_cycle.png
:alt: Rows of particles. They spread out in the predict step, get sizes proportional to the likelihood in the weight step, and are copied or dropped in the resample step, ending up clustered under the likelihood
:width: 90%
```

In the predict step, the particles spread out. In the weight step, the observation sorts out which ones matter. After resampling, the particles gather where they agree with the observation, and that's where the next time step begins. Repeat this at every step, and the set of particles keeps following the posterior.

:::{note}
You don't have to use the dynamics for the predict step. A proposal that looks at the new observation first can waste fewer particles. The figure shows the simplest version, which does use the dynamics, and it's called the bootstrap filter.
:::

## The methods in this section

| Method | Idea | What it solves | Watch out for |
| --- | --- | --- | --- |
| [Particle filter](particle-filter.md) | Extend importance sampling one step at a time, and even out the particles by resampling | Updating the posterior as each observation arrives | Weights piling up on one particle, and paths losing their variety |
| [Resampling methods](resampling.md) | Choose how particles get copied and dropped | Reducing the extra noise that resampling adds | Resampling too often costs you variety |

Let's start with the particle filter.
