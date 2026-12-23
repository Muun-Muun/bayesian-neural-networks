# 6. Bayesian Optimization

Training a neural network once to try a learning rate can take hours. Crash-testing a new car design can take a full day of simulation. Problems like these have something in common: you want to find good settings, but you can only afford to try a few dozen of them. You can't get a gradient either. All you can do is put in an input, wait, and see what comes out.

**Bayesian optimization** is a way to find good settings in as few tries as possible. It fits a [Gaussian process](../ch4/what-is-a-gp.md) to the results so far. That gives you a prediction for the points you haven't tried, along with how unsure the prediction is. Using both, you work out which point would be most worth trying next, and you try that one. The one idea behind it all is to spend cheap computation to save expensive experiments.

In this chapter, we'll look at the loop and its two parts. One is the surrogate model, which stands in for the expensive function. The other is the acquisition function, which decides where to go next. We'll cover expected improvement, the upper confidence bound, and Thompson sampling, compare them on the same problems, and finish by tuning the hyperparameters of a real model.

```{tableofcontents}
```
