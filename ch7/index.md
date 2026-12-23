# 7. Bayesian Neural Networks

When you finish training a neural network, you're left with one value for each weight. Predictions made with those weights sound just as confident in places the network has never seen as in places full of data. For problems where a mistake is costly, such as medical diagnosis or self-driving cars, "how far can I trust this?" matters as much as the prediction itself. One set of weights can't answer that.

A **Bayesian neural network (BNN)** doesn't settle on a single value for each weight. It treats the weights as a probability distribution. If many different weights explain the data well, it collects the predictions of all of them, averages them, and reads the disagreement between them as uncertainty. The trouble is that a network has thousands to hundreds of millions of weights, so there's no way to compute the posterior exactly. That's why we need everything from the earlier chapters. [MCMC](../ch3/index.md) and [variational inference](../ch5/index.md) come back, now on a big model, and [Gaussian processes](../ch4/index.md) turn out to be the key to understanding the prior of a wide network.

All but the last experiment in this chapter use one small regression problem. We'll fit the same network to one-dimensional data with a gap in the middle, and compare how much uncertainty each method adds inside the gap. The code is written in PyTorch. Some of it takes many minutes to run, so on these pages we show the output from a run we did earlier, instead of running it each time the book is built. If you run it yourself, your numbers may differ slightly, because the last digits depend on your computer and your version of PyTorch.

In this chapter, we'll define a Bayesian neural network and choose a prior for its weights. Then we'll approximate the posterior in five ways: the Laplace approximation, variational inference, MC dropout, deep ensembles, and MCMC. We'll finish with how to check whether the uncertainty is any good.

```{tableofcontents}
```
