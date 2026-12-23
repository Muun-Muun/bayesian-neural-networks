# 4.2 Kernels

A **kernel** is a function $K(\mathbf{x}, \mathbf{x}')$ that puts a number on how similar two inputs are. In a Gaussian process, that number is the covariance between the two function values. So when you choose a kernel, you're deciding what kind of function seems plausible to you.

Are two photos similar? It depends on what you're comparing: the colors, the place, or the people in them. Kernels work the same way. Depending on what you count as similar, you can end up with a prior over smooth functions, rough functions, repeating functions, or functions with a trend.

## Can any function be a kernel?

**No. The kernel matrix $\mathbf{K}_{X,X}$ has to be positive definite no matter which inputs you pick. A function that meets this condition is called a Mercer kernel, or a positive definite kernel.** Written out, this has to hold for every set of points and all real numbers $c_i$.

$$
\sum_{i=1}^{N} \sum_{j=1}^{N} K(\mathbf{x}_i, \mathbf{x}_j)\, c_i c_j \ge 0
$$

The reason is simple. The left side is the variance of $\sum_i c_i f(\mathbf{x}_i)$, and a variance can't be negative. If you use a function that breaks this rule, the covariance matrix isn't a covariance matrix anymore, and you can't draw samples or compute a posterior.

## Stationary and nonstationary kernels

**A stationary kernel depends only on the difference between the two inputs, $\mathbf{r} = \mathbf{x} - \mathbf{x}'$. A nonstationary kernel changes depending on where the inputs are.** With a stationary kernel, you're assuming the function behaves the same way everywhere. If the kernel depends only on the distance $\lVert \mathbf{r} \rVert$, it's called isotropic.

| Section | Kernels | Main question |
| --- | --- | --- |
| [4.2.1 Stationary Kernels](stationary-kernels.md) | RBF, ARD, Matérn, periodic, rational quadratic | How smooth is the function, and how fast does it change in each direction? |
| [4.2.2 Combining Kernels](combining-kernels.md) | Polynomial, Gibbs, structured inputs, sums and products | How do you get a trend and a cycle into one kernel? |

:::{note}
Support vector machines (SVMs) and kernel ridge regression use the same kernels. There, a kernel is read as an inner product in a feature space. In a Gaussian process, it's the covariance of the function values. We'll see in [Section 4.3.2](weight-space.md) that these are two ways of saying the same thing.
:::

We'll start with the stationary ones, since they're the most widely used.
