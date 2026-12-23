---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 4.5 Gaussian Processes and Neural Networks

Take a neural network, give its weights a random prior, and make it wider and wider. In the limit, the functions it represents follow a **Gaussian process**. And it doesn't stop there. In the same limit, even training the network can be described with a single kernel.

One coin flip gives you heads or tails. Flip a thousand coins and count the heads, and the count follows something close to a bell curve. That's the central limit theorem: add up lots of independent things, and you get a Gaussian, even if none of them was Gaussian to begin with. One hidden neuron is a simple function. But a network adds up thousands of them, so its output becomes Gaussian for the same reason.

## NN-GP: what does an infinitely wide network become?

Take a network with one hidden layer of width $H$. Its output is a weighted sum of the hidden neurons.

$$
f(\mathbf{x}) = b + \frac{1}{\sqrt{H}}\sum_{j=1}^{H} v_j\, \varphi(\mathbf{u}_j^\top\mathbf{x} + a_j)
$$

If all the weights are drawn from independent Gaussians, the terms $v_j\varphi(\cdot)$ are independent and identically distributed. **As $H \to \infty$, the central limit theorem makes the outputs jointly Gaussian at any set of inputs. So an infinitely wide network is a Gaussian process.** It's called the **neural network Gaussian process (NN-GP)**, and its kernel is the covariance of a single hidden neuron.

$$
K(\mathbf{x}, \mathbf{x}') = \sigma_b^2 + \sigma_v^2\,\mathbb{E}_{\mathbf{u}, a}\big[\varphi(\mathbf{u}^\top\mathbf{x} + a)\,\varphi(\mathbf{u}^\top\mathbf{x}' + a)\big]
$$

The factor $1/\sqrt{H}$ keeps the variance of the output constant as the network gets wider. If the activation is a ReLU and we attach the bias to the input as $\tilde{\mathbf{x}} = (\mathbf{x}, 1)$, this expectation has a closed form, called the **arc-cosine kernel**.

$$
K(\mathbf{x}, \mathbf{x}') = \frac{\lVert\tilde{\mathbf{x}}\rVert\,\lVert\tilde{\mathbf{x}}'\rVert}{2\pi}\big(\sin\theta + (\pi - \theta)\cos\theta\big), \qquad \theta = \angle(\tilde{\mathbf{x}}, \tilde{\mathbf{x}}')
$$

For a deeper network, you compute each layer's kernel from the one before it.

```{code-cell} python
import numpy as np

def random_relu_net(H, rng):
    """One hidden layer of width H. The output is scaled by 1/sqrt(H) so its size stays the same as H grows."""
    return rng.standard_normal(H), rng.standard_normal(H), rng.standard_normal(H)   # w, b, v

def net_output(x, net):
    w, b, v = net
    return np.maximum(np.outer(x, w) + b, 0) @ v / np.sqrt(len(v))

def arccos_kernel(x1, x2):
    """NN-GP kernel of an infinitely wide ReLU network (input u = (x, 1))."""
    u1, u2 = np.array([x1, 1.0]), np.array([x2, 1.0])
    n1, n2 = np.linalg.norm(u1), np.linalg.norm(u2)
    theta = np.arccos(np.clip(u1 @ u2 / (n1 * n2), -1, 1))
    return n1 * n2 / (2 * np.pi) * (np.sin(theta) + (np.pi - theta) * np.cos(theta))

def empirical_ntk(x1, x2, net):
    """Neural tangent kernel: inner product of the gradients of the output (with respect to the weights) at two inputs."""
    w, b, v = net; H = len(v)
    def grad(x):
        pre = w * x + b; act = (pre > 0).astype(float)
        return np.concatenate([v * act * x, v * act, np.maximum(pre, 0)]) / np.sqrt(H)
    return grad(x1) @ grad(x2)

def excess_kurtosis(z):
    z = (z - z.mean()) / z.std()
    return np.mean(z**4) - 3.0
```

Let's draw 20,000 random ReLU networks for each of four widths: 1, 10, 100, and 1,000. To see how close the output at $x = 1$ is to a Gaussian, we'll use the excess kurtosis, which is 0 for a Gaussian. We'll also compare the covariance of the outputs at $x = 1$ and $x = -0.5$ with the NN-GP kernel.

```{code-cell} python
rng = np.random.default_rng(0)
x = np.array([1.0, -0.5])
for H in [1, 10, 100, 1000]:
    outs = np.array([net_output(x, random_relu_net(H, rng)) for _ in range(20000)])
    cov = np.cov(outs.T)[0, 1]
    print(f"width {H:4d}: excess kurtosis of f(1) = {excess_kurtosis(outs[:, 0]):6.2f}, "
          f"Cov[f(1), f(-0.5)] = {cov:.3f}")
print(f"NN-GP kernel K(1, -0.5) = {arccos_kernel(1.0, -0.5):.3f}")
```

**At width 1, the excess kurtosis is 15.9, nowhere near a Gaussian. At width 1,000, it's 0.04, and the output is almost exactly Gaussian.** The covariance stays close to the arc-cosine kernel's value of 0.389 at every width. That makes sense, because it's an average of the covariances of single neurons, and averaging more of them doesn't change it. What changes with width is the shape of the distribution.

```{figure} ../figures/fig4_5a_nngp_ntk.png
:alt: Left, the output of random ReLU networks. At width 1 there is a sharp spike at 0, and at width 1000 the histogram is a bell curve. Right, the spread of the neural tangent kernel across random initializations falls as one over the square root of the width
:width: 100%
```

## The neural tangent kernel: does a kernel explain training too?

The NN-GP describes a random network before any training. What about one trained with gradient descent? If you train the parameters $\boldsymbol{\theta}$ with a very small learning rate, the output changes like this.

$$
\frac{d f(\mathbf{x})}{dt} = -\sum_{n} \Theta(\mathbf{x}, \mathbf{x}_n)\,\frac{\partial\mathcal{L}}{\partial f(\mathbf{x}_n)}, \qquad \Theta(\mathbf{x}, \mathbf{x}') = \nabla_{\boldsymbol{\theta}}f(\mathbf{x})^\top\nabla_{\boldsymbol{\theta}}f(\mathbf{x}')
$$

$\Theta$ is called the **neural tangent kernel (NTK)**. It tells you how much the output at one input moves when you adjust the weights for another. **In an infinitely wide network, the NTK is the same for every random initialization, and it doesn't change during training. The trained network then behaves just like kernel regression with the NTK as its kernel.**

```{code-cell} python
for H in [10, 100, 1000, 10000]:
    ntk = [empirical_ntk(1.0, -0.5, random_relu_net(H, rng)) for _ in range(200)]
    print(f"width {H:5d}: NTK(1, -0.5) = {np.mean(ntk):.3f} +- {np.std(ntk):.3f} (over random initializations)")
```

We computed the NTK for the same two inputs over 200 random initializations. **At width 10, it varies by $\pm 0.38$ from one initialization to the next. At width 10,000, it varies by only $\pm 0.013$, so it's settled on nearly a single value.** Each time the width goes up by a factor of 100, the variation falls by a factor of about 10, in line with $1/\sqrt{H}$.

:::{note}
NTK theory describes a limit in which the weights barely move from where they started. Real networks change their features as they train, which is called **feature learning**, and in this limit that disappears. It's one reason that finite networks usually do better in practice than regression with the NTK.
:::

## Can you stack Gaussian processes too?

**A deep Gaussian process (deep GP) feeds the output of one Gaussian process into the next, layer after layer.**

$$
f(\mathbf{x}) = f_L\big(f_{L-1}(\cdots f_1(\mathbf{x}))\big), \qquad f_\ell \sim \mathcal{GP}(0, K_\ell)
$$

Every layer is random, so the whole thing is no longer a Gaussian process. That lets it represent functions a single GP struggles with, such as ones with sudden steps or with different behavior in different places. The price is that you can't compute the posterior exactly. You have to approximate it, with [variational inference](../ch5/index.md) or [HMC](../ch3/hamiltonian-monte-carlo.md).

We'll come back to GPs and neural networks in [Chapter 7](../ch7/weight-priors.md). First, though, we need a way to approximate posteriors that's fast enough for large models, and that's the subject of [Chapter 5](../ch5/index.md).
