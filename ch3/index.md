# 3. Sampling-Based Inference

Almost everything we want from a Bayesian neural network is an average over the posterior. The prediction for a new input is one. So is any measure of how far to trust that prediction. They all come down to an integral like this.

$$
\mathbb{E}_{p(\boldsymbol{\theta} \mid \mathcal{D})}\left[f(\boldsymbol{\theta})\right] = \int f(\boldsymbol{\theta})\, p(\boldsymbol{\theta} \mid \mathcal{D})\, d\boldsymbol{\theta}
$$

We can almost never solve it exactly. If a network has tens of thousands of weights, the integral runs over a space with tens of thousands of dimensions, and we don't even know the posterior's normalizing constant.

Sampling methods skip the integral. They draw samples from the distribution and take an average instead. With $S$ samples $\boldsymbol{\theta}^{s}$, the expectation is roughly $\frac{1}{S}\sum_{s} f(\boldsymbol{\theta}^{s})$, and the more samples you have, the closer you get. That leaves just one question: how do you draw samples from the distribution you want?

This chapter gives three answers. Monte Carlo (MC) methods draw independent samples. Markov chain Monte Carlo (MCMC) lets a Markov chain wander around and records where it goes. Sequential Monte Carlo (SMC) follows a distribution that keeps changing over time.

```{tableofcontents}
```
