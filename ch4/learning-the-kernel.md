# 4.4 Learning the Kernel

**Kernel learning** means using data to set the kernel's hyperparameters, such as the length scale and the noise variance, or even the form of the kernel itself. How well a Gaussian process works depends mostly on whether the kernel suits the data.

Take the same data. With a length scale of 0.1, you get a jagged function that chases the noise. With 10, you get something close to a straight line. The [prediction formulas](predictions.md) only work once the hyperparameters are fixed, so in practice, you have to settle those first. Luckily, a Gaussian process comes with a good way to judge them: the [marginal likelihood](marginal-likelihood.md).

## Two ways to set hyperparameters

**Empirical Bayes picks the one value of $\boldsymbol{\theta}$ that maximizes the marginal likelihood. Full Bayes puts a prior on $\boldsymbol{\theta}$ too, and averages the predictions over its posterior.**

$$
\hat{\boldsymbol{\theta}} = \arg\max_{\boldsymbol{\theta}}\ \log p(\mathbf{y} \mid X, \boldsymbol{\theta}), \qquad
p(f_\ast \mid \mathcal{D}) = \int p(f_\ast \mid \mathcal{D}, \boldsymbol{\theta})\,p(\boldsymbol{\theta} \mid \mathcal{D})\,d\boldsymbol{\theta}
$$

The first is fast and works well most of the time. The second also carries the uncertainty about the hyperparameters into the predictions. You'll see the difference when there isn't much data and the marginal likelihood has more than one peak. We'll look at a case like that in the [next section](hyperparameters.md).

:::{note}
The more flexible a kernel gets, the less you can count on the marginal likelihood to prevent overfitting. It's safe for setting a few hyperparameters. But if you use it to train thousands of parameters, such as the weights of a neural network inside a kernel, you can end up fitting the data too closely.
:::
