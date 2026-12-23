# 4. Gaussian Processes

A neural network is a function $f(\mathbf{x}; \boldsymbol{\theta})$, and the number of parameters in $\boldsymbol{\theta}$ stays whatever you set at the start, no matter how much data you have. With too little data, it can easily overfit. With a huge amount, it may not be flexible enough to use all of it. A model that grows more flexible on its own as the data grows is called **nonparametric**.

A **Gaussian process (GP)** is the Bayesian version of that idea. Instead of putting a prior on weights, **you put a prior directly on functions**. Then you see some data and use [Bayes' rule](../ch1/bayes-rule.md) to get a posterior over functions. For regression, that posterior has an exact formula. You get predictions and their uncertainty together, without any of the approximation troubles from Chapter 1.

Gaussian processes are useful in their own right. They're a standard tool wherever data is expensive and uncertainty matters, such as Bayesian optimization, experimental design, and stand-in models for engineering simulations. They're also a good reference point for Bayesian neural networks, because an infinitely wide neural network turns out to *be* a Gaussian process.

We'll start with what a GP is and how kernels shape it, use it for regression, learn the kernel from data, and finish with the link to neural networks.

```{tableofcontents}
```
