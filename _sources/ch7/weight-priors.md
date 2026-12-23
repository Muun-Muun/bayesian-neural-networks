# 7.2 Choosing a Prior for the Weights

The **prior** of a Bayesian neural network says what values you expect the weights to have before you see any data.

For a coin, you can state your belief directly: "the chance of heads is probably around 0.5." But who has a hunch about the 17th weight in the 3rd layer? Nobody. So we don't judge a neural network prior by its weights. We judge it by the **functions** those weights produce. It's like choosing a guitar. You don't inspect the tension of each string. You play it and listen.

## The usual choice: a Gaussian

The most common prior is a Gaussian with mean 0, independent for each weight.

$$
p(\boldsymbol{\theta}) = \prod_{l} \mathcal{N}\bigl(\mathbf{W}_l \mid \mathbf{0}, \, \alpha_l^2 \mathbf{I}\bigr) \, \mathcal{N}\bigl(\mathbf{b}_l \mid \mathbf{0}, \, \beta_l^2 \mathbf{I}\bigr)
$$

**The log of this prior is $-\lVert \mathbf{W}_l \rVert^2 / (2\alpha_l^2)$ plus a constant, so MAP estimation with a Gaussian prior is the same as training with weight decay.** The decay coefficient corresponds to $1/\alpha_l^2$. If you've ever used weight decay, you've already used a Gaussian prior.

## How wide should it be?

A unit takes the $H$ outputs of the previous layer, multiplies them by weights, and adds them up. If each weight has variance $\alpha^2$, the variance of the sum is proportional to $H\alpha^2$, so the wider the layer, the larger the output. **Divide the standard deviation by the square root of the number of inputs (the fan-in), $\alpha_l = \sigma_w / \sqrt{H_{l-1}}$, and the function stays the same size however wide the layers are.** He and Xavier initialization work on the same principle. The function `prior_stds` in Section 7.1 follows this rule.

The most direct way to check a prior is to draw weights from it and look at the functions they make. This is called a **prior predictive check**.

```python
def sample_prior_functions(sigma_w, n_samples=5, hidden=50, seed=0, scale_by_fan_in=True):
    """Draw weights from the prior and turn them into functions."""
    torch.manual_seed(seed)
    net = make_mlp(hidden)
    fs = []
    for _ in range(n_samples):
        with torch.no_grad():
            for p in net.parameters():
                if p.ndim == 2:
                    std = sigma_w / np.sqrt(p.shape[1]) if scale_by_fan_in else sigma_w
                else:
                    std = SIGMA_B
                p.copy_(std * torch.randn_like(p))
            fs.append(net(XS)[:, 0].clone())
    return torch.stack(fs)
```

First, let's see what happens without the scaling. `XS[120]` is $x=0$.

```python
for H in [10, 100, 1000]:
    a = sample_prior_functions(2.0, 2000, hidden=H, scale_by_fan_in=False)
    b = sample_prior_functions(2.0, 2000, hidden=H, scale_by_fan_in=True)
    print(f"H = {H:4d}: std of f(0) without scaling = {a[:, 120].std():6.2f}, with scaling = {b[:, 120].std():.2f}")
```

```text
H =   10: std of f(0) without scaling =   5.75, with scaling = 1.80
H =  100: std of f(0) without scaling =  19.26, with scaling = 1.80
H = 1000: std of f(0) without scaling =  62.01, with scaling = 1.80
```

Without it, every time you use 10 times as many units, the standard deviation of the function value grows about 3.2 times, which is $\sqrt{10}$. So the same prior, "$\sigma_w = 2$", means completely different things depending on the width of the network. With the scaling, it's 1.80 at every width.

## What does $\sigma_w$ do to the functions?

Now let's keep the scaling and change $\sigma_w$.

```python
for sw in [0.5, 2.0, 6.0]:
    fs = sample_prior_functions(sw, n_samples=2000)
    print(f"sigma_w = {sw}: std of f(0) = {fs[:, 120].std():.2f}, mean |f(1) - f(0)| = {(fs[:, 140] - fs[:, 120]).abs().mean():.2f}")
```

```text
sigma_w = 0.5: std of f(0) = 1.04, mean |f(1) - f(0)| = 0.04
sigma_w = 2.0: std of f(0) = 1.78, mean |f(1) - f(0)| = 1.17
sigma_w = 6.0: std of f(0) = 5.40, mean |f(1) - f(0)| = 5.61
```

```{figure} ../figures/fig7_2a_prior_functions.png
:alt: Functions drawn from the prior for three values of sigma_w. At 0.5 they are almost flat, at 2 they vary gently, and at 6 they are large and wiggly
:width: 100%
```

**$\sigma_w$ sets how large the functions are and how quickly they change.** At $\sigma_w = 0.5$, going from $x = 0$ to $x = 1$ changes the function by just 0.04 on average, so you get almost nothing but flat lines. That's a strong belief that the function is flat, and even if the data is wavy, the posterior has a hard time following it. At $\sigma_w = 6$, the function changes by 5.61 over the same distance. Our data rises and falls gently between about $-2$ and $2$, so for this chapter we picked $\sigma_w = 2$, which gives functions of about that size.

:::{note}
In the figure, the functions go flat toward both ends because tanh saturates for large inputs. A prior isn't determined by the distribution of the weights alone. The architecture, such as the activation function and the number of layers, is part of it too. With ReLU, the same Gaussian prior gives functions that head off in straight lines at both ends.
:::

## What if the layers get very wide?

Take a scaled Gaussian prior and let the hidden layers get infinitely wide. The output is then a sum of $H$ independent terms times $1/\sqrt{H}$, so the central limit theorem applies. **The prior of an infinitely wide network is a Gaussian process.** This is the NN-GP we met in [Section 4.5](../ch4/gps-and-neural-networks.md). It's also why the standard deviation of $f(0)$ was 1.80 in our experiment whether the width was 10 or 1,000. Thanks to the scaling, the distribution over functions settles down as the network gets wider.

The connection is useful both ways. You can use the kernel to understand which functions a network's prior prefers. And you can use a finite network on datasets that would be too large for a Gaussian process.

:::{note}
There are other priors besides Gaussians. Some, such as the Laplace and horseshoe priors, pile up probability near 0. They push weights you don't need to 0, which is useful for compressing a network. You can also put a prior directly on the function instead of the weights.
:::

:::{note}
The link between infinitely wide networks and Gaussian processes was first shown in R. M. Neal, *Bayesian Learning for Neural Networks* (Springer, 1996).
:::

We have a prior and a likelihood, so what's left is the posterior. Let's [compare the ways to approximate it](approximating-the-posterior.md).
