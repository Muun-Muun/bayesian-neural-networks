# 1. Bayesian Statistics

Bayesian statistics uses probability to describe what we don't know, and updates that probability whenever new data comes in. You write down what you believe at the start as a prior. You measure how well the data fits each possibility with a likelihood. Multiply the two, rescale, and you get your updated belief, the posterior.

When an ordinary neural network finishes training, each weight is left with a single number. Nothing tells you how reliable that number is, or how different it might have been with slightly different data. A Bayesian neural network keeps a whole posterior over the weights and uses all of it to make predictions. In a way, this entire book answers one question: how do we find the posterior of a network's weights, and what do we do with it once we have it? This chapter gives us the vocabulary.

The posterior is easy to write down and usually hard to compute. The [Markov chains](../ch2/index.md) of Chapter 2 and the sampling methods of [Chapter 3](../ch3/index.md) are both tools for getting around that.

```{tableofcontents}
```
