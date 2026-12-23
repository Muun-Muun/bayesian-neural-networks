# 3.2 Markov Chain Monte Carlo

**Markov chain Monte Carlo (MCMC)** builds a Markov chain whose stationary distribution is the distribution you want, then follows the chain and uses the places it visits as samples. It works even for high-dimensional distributions where independent samples are out of reach, and that's made it one of the most widely used sampling methods in Bayesian statistics and machine learning.

## Where plain Monte Carlo breaks down

The rejection and importance sampling of [Section 3.1](monte-carlo.md) both draw independent samples from an easy proposal, then throw some away or weight them to match the target. That's fine in low dimensions. But **if the target is packed into a tiny part of the space, most of the proposals are useless.**

```{figure} ../figures/fig3_2a_mc_vs_mcmc.png
:alt: Left, independent draws over a square box, where only 5 percent land in a thin diagonal target. Right, an MCMC path that starts at one end of the target and moves along it in small steps
:width: 100%
```

On the left is rejection sampling with points drawn evenly from the whole box. The target is long and thin, so out of 400 proposals, only 5% are kept.

**It gets much worse as the dimension goes up.** Try to sample from a standard Gaussian $\mathcal{N}(\mathbf{0}, \mathbf{I})$ by rejection, using a proposal $\mathcal{N}(\mathbf{0}, 1.1^2\mathbf{I})$ that's only 1.1 times as wide. The acceptance probability is $1.1^{-D}$. Even though the proposal is nearly identical to the target, that's about $7 \times 10^{-5}$ for $D = 100$ and about $4 \times 10^{-42}$ for $D = 1000$. You'd effectively never get a sample.

## What does MCMC do differently?

Look at the right side of the figure. **MCMC doesn't draw each sample from scratch. It moves a little from the last one to get the next one.** Once it's in a region of high probability, it stays around there, so it doesn't waste its proposals.

The rule for moving can't be just anything. The key is what we learned about the [stationary distribution](../ch2/stationary-distribution.md). **If we design the transition rule so that the stationary distribution is our target $p^*(\mathbf{x})$, then over a long run, the time the chain spends in each state is proportional to $p^*(\mathbf{x})$.** So we can use the states it passes through, $\mathbf{x}^{1}, \mathbf{x}^{2}, \dots, \mathbf{x}^{S}$, as samples from the target, and approximate expectations with an average.

$$
\mathbb{E}_{p^*}\left[f(\mathbf{x})\right] \approx \frac{1}{S}\sum_{s=1}^{S} f(\mathbf{x}^{s})
$$

What's the easiest way to build a rule $T$ with the right stationary distribution? Make it satisfy detailed balance, $p^*(\mathbf{x})\,T(\mathbf{x}' \mid \mathbf{x}) = p^*(\mathbf{x}')\,T(\mathbf{x} \mid \mathbf{x}')$. That's exactly how the Metropolis-Hastings algorithm in the next section works.

:::{note}
In Bayesian inference, the target is usually a posterior, $p(\boldsymbol{\theta} \mid \mathcal{D}) \propto p(\mathcal{D} \mid \boldsymbol{\theta})\,p(\boldsymbol{\theta})$. MCMC doesn't need the normalizing constant, so being able to compute the likelihood times the prior is enough.
:::

## Burn-in and correlated samples

```{figure} ../figures/fig3_2b_burn_in.png
:alt: A chain that starts at x = 90 and takes about 100 steps to reach the target region, marked as burn-in. On the right, a histogram of the remaining samples matches the two-peak target
:width: 100%
```

This chain starts at $x = 90$. For the first hundred steps or so, it passes through values the target almost never produces. Samples from before the chain gets close to its stationary distribution don't represent the target, so we throw them away. That stretch is called the **burn-in**, and the time it takes to get close to the stationary distribution is called the **mixing time**. After the burn-in, the histogram on the right matches the target well.

There's one more thing to watch for: MCMC samples aren't independent. Each one comes from near the one before, so neighbors look alike, and 1,000 of these samples don't tell you as much as 1,000 independent ones would. How many independent samples are they worth? That's called the effective sample size, and we'll compute it in [Section 3.2.4](convergence.md).

:::{note}
MCMC came out of Los Alamos, from physicists who had worked on the atomic bomb. It was first published in 1953, in a chemistry journal. Statisticians didn't pick it up widely until around 1990.
:::

## The methods in this section

| Method | Idea | What it needs | Strength | Weakness |
| --- | --- | --- | --- | --- |
| [Metropolis-Hastings](metropolis-hastings.md) | Propose a move, then accept it with some probability | The unnormalized $\tilde p(\mathbf{x})$ and a proposal | The most general, and easy to code | Sensitive to the step size, and slow in high dimensions |
| [Gibbs sampling](gibbs-sampling.md) | Draw one variable at a time from its conditional | The conditionals $p(x_i \mid \mathbf{x}_{-i})$ | Never rejects, and nothing to tune | Slow when the variables are strongly correlated |
| [Hamiltonian Monte Carlo](hamiltonian-monte-carlo.md) | Use the gradient to propose moves that go far | $\nabla \log \tilde p(\mathbf{x})$ | Travels far and efficiently, even in high dimensions | You have to tune the step size and the number of steps |

[Section 3.2.4](convergence.md) isn't about another sampler. It's about how to tell whether you can trust the samples you got.

We'll start with the most basic of them all, Metropolis-Hastings.
