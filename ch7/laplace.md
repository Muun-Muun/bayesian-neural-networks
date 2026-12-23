# 7.3.1 The Laplace Approximation

The **Laplace approximation** replaces the posterior with a single Gaussian centered on the MAP estimate.

Imagine standing on a summit in thick fog. You can't see the rest of the mountain, but you can feel how steeply the ground drops in each direction. Where it's steep, even a small change in the weights ruins the fit, so the variance is small. Where it's gentle, the variance is large. The biggest advantage is that you can add it to a network that's already trained. We met the general idea in [Section 5.6](../ch5/laplace-approximation.md), and here we'll make it work for a neural network. We'll write the MAP estimate as $\hat{\boldsymbol{\theta}}$.

## Where does the Gaussian come from?

Expand the log posterior around $\hat{\boldsymbol{\theta}}$ to second order. Since $\hat{\boldsymbol{\theta}}$ is a maximum, the first-order term is gone.

$$
\log p(\boldsymbol{\theta} \mid \mathcal{D}) \approx \log p(\hat{\boldsymbol{\theta}} \mid \mathcal{D}) - \frac{1}{2} (\boldsymbol{\theta} - \hat{\boldsymbol{\theta}})^\top \mathbf{H} \, (\boldsymbol{\theta} - \hat{\boldsymbol{\theta}}), \qquad \mathbf{H} = -\nabla^2_{\boldsymbol{\theta}} \log p(\boldsymbol{\theta} \mid \mathcal{D}) \Big|_{\hat{\boldsymbol{\theta}}}
$$

**A distribution with a quadratic log density is a Gaussian, so we approximate the posterior by $\mathcal{N}(\boldsymbol{\theta} \mid \hat{\boldsymbol{\theta}}, \mathbf{H}^{-1})$.** The mean is the MAP estimate, and the covariance is the inverse of the Hessian.

## How do you get the Hessian?

Using the exact Hessian of a neural network isn't practical. Its size is the square of the number of parameters, and there's no guarantee it's positive definite. So people use the **generalized Gauss-Newton (GGN)** matrix instead. For regression with a Gaussian likelihood, you can write it with the Jacobian $\mathbf{J}$ of the network's output, with one row per data point and one column per parameter.

$$
\mathbf{H} \approx \frac{1}{\sigma_y^2} \mathbf{J}^\top \mathbf{J} + \boldsymbol{\Lambda}_0
$$

Here $\boldsymbol{\Lambda}_0$ is a diagonal matrix with the prior precisions, one over each prior variance. **The GGN is the exact Hessian you'd get if the network were linear in its weights around $\hat{\boldsymbol{\theta}}$, and it's always positive semidefinite.** If you use the linearized model $f(\mathbf{x}; \boldsymbol{\theta}) \approx f(\mathbf{x}; \hat{\boldsymbol{\theta}}) + \mathbf{J}(\mathbf{x})(\boldsymbol{\theta} - \hat{\boldsymbol{\theta}})$ for the predictions as well, the predictive distribution has a closed form.

$$
p(y_* \mid \mathbf{x}_*, \mathcal{D}) \approx \mathcal{N}\Bigl( y_* \;\Big|\; f(\mathbf{x}_*; \hat{\boldsymbol{\theta}}), \;\; \mathbf{J}(\mathbf{x}_*) \, \mathbf{H}^{-1} \mathbf{J}(\mathbf{x}_*)^\top + \sigma_y^2 \Bigr)
$$

The predictive mean is exactly the MAP prediction, and only the variance is new. It looks just like Bayesian linear regression with $\mathbf{J}(\mathbf{x})$ as the features.

```python
from torch.func import functional_call, jacrev

def network_jacobian(net, x_in):
    """Jacobian J of the output with respect to the parameters (rows: data, columns: parameters)."""
    params = {n: p.detach() for n, p in net.named_parameters()}
    def f(p):
        return functional_call(net, p, (x_in,))[:, 0]
    jac = jacrev(f)(params)
    return torch.cat([jac[n].reshape(x_in.shape[0], -1) for n in params], dim=1)


def laplace_ggn(net, x, x_new):
    """Laplace approximation over all the weights (GGN), with the predictive variance of the linearized model."""
    prior_prec = torch.cat([torch.full((p.numel(),), 1 / s ** 2) for p, s in zip(net.parameters(), prior_stds(net))])
    J = network_jacobian(net, x)
    H = J.T @ J / SIGMA_Y ** 2 + torch.diag(prior_prec)      # GGN + prior precision
    J_new = network_jacobian(net, x_new)
    var_f = (J_new @ torch.linalg.solve(H, J_new.T)).diagonal()
    return var_f
```

## Can you make it cheaper?

Our network has 2,701 parameters, so we can handle a $2701 \times 2701$ matrix directly. With millions of parameters, there's no way. One option is to approximate the Hessian by a diagonal matrix, or by a Kronecker product for each layer (KFAC). Another is to be Bayesian about only some of the weights. **The most common shortcut is to apply the Laplace approximation to the last layer only, and keep the earlier layers fixed at the MAP estimate.** If you treat the output of the earlier layers, $\boldsymbol{\phi}(\mathbf{x})$, as fixed features, the last layer is a linear model. So what you have is Bayesian linear regression with features $\boldsymbol{\phi}$.

```python
def laplace_last_layer(net, x, x_new):
    """Laplace approximation that treats only the last layer's weights as Bayesian."""
    feats = lambda z: torch.cat([net[:-1](z), torch.ones(len(z), 1)], dim=1).detach()   # features + bias
    Phi, Phi_new = feats(x), feats(x_new)
    stds = prior_stds(net)
    prior_prec = torch.cat([torch.full((Phi.shape[1] - 1,), 1 / stds[-2] ** 2), torch.tensor([1 / stds[-1] ** 2])])
    H = Phi.T @ Phi / SIGMA_Y ** 2 + torch.diag(prior_prec)
    return (Phi_new @ torch.linalg.solve(H, Phi_new.T)).diagonal()
```

Let's apply both to the MAP network `net` we trained in Section 7.1.

```python
with torch.no_grad():
    mean = net(XS)[:, 0]
var_full = laplace_ggn(net, x, XS)
var_last = laplace_last_layer(net, x, XS)

report("Laplace (full GGN)", mean, torch.sqrt(var_full + SIGMA_Y ** 2))
report("Laplace (last layer)", mean, torch.sqrt(var_last + SIGMA_Y ** 2))
```

```text
Laplace (full GGN)     x=+0: +0.04 +- 0.64  x=+2: +0.23 +- 0.16  x=+5: +3.39 +- 1.10
Laplace (last layer)   x=+0: +0.04 +- 0.15  x=+2: +0.23 +- 0.15  x=+5: +3.39 +- 0.20
```

```{figure} ../figures/fig7_3_1a_laplace.png
:alt: Left, the full Laplace approximation widens in the gap and spreads very wide outside. Right, the last-layer version stays narrow everywhere. Dashed lines show HMC
:width: 95%
```

The dashed lines are HMC's mean plus or minus two standard deviations. The full Laplace approximation gets wider in the gap, with a standard deviation of 0.64, so it's moving in the direction of HMC (1.01). Outside, it's 1.10, even wider than HMC (0.55). In a linearized model, the variance keeps growing as $x$ moves away. In the real network, tanh saturates and the function goes flat.

The last-layer version has 0.15 in the gap, so its uncertainty didn't grow at all. Why? In this network, the uncertainty in the gap is about where the function bends, and that's decided by the earlier layers. Freeze them, and all those possibilities disappear. The last-layer approximation is popular because it's cheap, but it can't catch a case like this one, where the features themselves are uncertain.

:::{note}
The Laplace approximation has two built-in limits. It's a single Gaussian, so it can only represent one peak. And it only uses the curvature at the very top, so it misses it if the peak is lopsided or has long tails. In the figure, the center of HMC's band runs in a different place from the MAP prediction. The mean of the Laplace approximation can't leave the MAP prediction, by definition.
:::

:::{note}
Further reading: D. J. C. MacKay, "A Practical Bayesian Framework for Backpropagation Networks," *Neural Computation* 4(3), 1992. A. Immer, M. Korzepa, and M. Bauer, "Improving Predictions of Bayesian Neural Nets via Local Linearization," AISTATS 2021. E. Daxberger et al., "Laplace Redux – Effortless Bayesian Deep Learning," NeurIPS 2021.
:::

The Laplace approximation fits a Gaussian after training is over. What if you learned the mean and the variance *during* training? That's [Bayes by Backprop](bayes-by-backprop.md).
