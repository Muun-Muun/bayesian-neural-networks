# 5. Variational Inference

[Chapter 1](../ch1/why-approximate.md) said we can almost never compute a posterior exactly, and [Chapter 3](../ch3/index.md) dealt with that by sampling. Run [MCMC](../ch3/mcmc.md) long enough and it gets you as close to the exact answer as you like. But with millions of parameters or millions of data points, it's just too slow. Every step has to look at all the data, and it's hard to tell when you're done.

**Variational inference (VI)** goes at the same problem from another direction. Instead of drawing samples, it searches a set of simple distributions for the one most like the posterior. In other words, it turns inference into **optimization**. That's something deep learning is already very good at, so minibatches, automatic differentiation, and GPUs all work right away. There's a catch, though. If the simple distributions can't take the shape of the real posterior, some error remains, and running longer won't get rid of it.

The most widely used ways to train Bayesian neural networks are built on variational inference. In this chapter, we'll set up the objective, choose what to approximate with, and optimize it in two ways: one coordinate at a time, and with gradients. Then we'll scale it up to large datasets, and compare it with a close neighbor, the Laplace approximation.

```{tableofcontents}
```
