# 2. Markov Chains

The weather, a stock price, the words in a sentence, the path of a spacecraft: all of these change over time, and data like that is called a **sequence**. To reason about a sequence with probability, we need its joint distribution $p(x_1, x_2, \dots, x_T)$. But the number of possible sequences grows exponentially with the length $T$, so even a fairly short one is too much to handle directly.

A Markov chain solves this with a single assumption: the next state depends only on the current one. It sounds almost too simple, yet a huge number of methods are built on it, including hidden Markov models (HMMs), the Kalman filter, the Markov decision processes (MDPs) of reinforcement learning, and Markov chain Monte Carlo (MCMC). MCMC is also how we'll sample from the posterior of a Bayesian neural network, which is why this chapter comes so early in the book.

We'll start with the Markov property, use it to build a Markov chain, pack the whole chain into one matrix, and then see where it ends up if you let it run for a long time.

```{tableofcontents}
```
