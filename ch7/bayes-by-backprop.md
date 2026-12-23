# 7.3.2 Bayes by Backprop

**Bayes by Backprop** is a form of variational inference that gives every weight a mean and a standard deviation, and learns them with backpropagation.

An ordinary network learns one number for each weight, like a thermometer with a single reading. This method learns two: "around this value, give or take this much." It takes the ELBO and the reparameterization trick from [Chapter 5](../ch5/index.md) and applies them directly to a neural network.

## What do we optimize?

For the variational distribution, we use an independent Gaussian for each weight, that is, a **mean-field** Gaussian.

$$
q_{\boldsymbol{\psi}}(\boldsymbol{\theta}) = \prod_{i} \mathcal{N}(\theta_i \mid \mu_i, \sigma_i^2), \qquad \boldsymbol{\psi} = \lbrace \mu_i, \sigma_i \rbrace
$$

**Training means maximizing the evidence lower bound (ELBO). Flip the sign, and it's this loss that we minimize.**

$$
\mathcal{L}(\boldsymbol{\psi}) = \underbrace{\mathbb{E}_{q_{\boldsymbol{\psi}}(\boldsymbol{\theta})} \bigl[ -\log p(\mathcal{D} \mid \boldsymbol{\theta}) \bigr]}_{\text{fit the data}} + \underbrace{D_{\mathrm{KL}}\bigl( q_{\boldsymbol{\psi}}(\boldsymbol{\theta}) \,\Vert\, p(\boldsymbol{\theta}) \bigr)}_{\text{stay close to the prior}}
$$

The first term is the usual loss, computed with weights drawn from $q$. The second takes the place of weight decay. If the prior and $q$ are both Gaussian, the KL divergence has a closed form for each weight.

$$
D_{\mathrm{KL}}\bigl( \mathcal{N}(\mu, \sigma^2) \,\Vert\, \mathcal{N}(0, \sigma_0^2) \bigr) = \log \frac{\sigma_0}{\sigma} + \frac{\sigma^2 + \mu^2}{2 \sigma_0^2} - \frac{1}{2}
$$

## How do you get the gradients?

The first term is an expectation over $q$, so to get gradients for $\mu$ and $\sigma$, you have to be able to differentiate through the sampling. **Write each weight as $\theta_i = \mu_i + \sigma_i \epsilon_i$ with $\epsilon_i \sim \mathcal{N}(0, 1)$. All the randomness is now in $\epsilon$, and you can differentiate the loss with respect to $\mu_i$ and $\sigma_i$.** That's the [reparameterization trick](../ch5/reparameterization.md). The standard deviation has to be positive, so we set $\sigma_i = \log(1 + e^{\rho_i})$, the softplus function, and learn $\rho_i$.

```python
import torch.nn.functional as F

class BayesLinear(nn.Module):
    """Mean-field Gaussian linear layer with a mean and a standard deviation for every weight."""
    def __init__(self, n_in, n_out, sigma_w=SIGMA_W, sigma_b=SIGMA_B, init_std=0.05):
        super().__init__()
        self.prior_w, self.prior_b = sigma_w / np.sqrt(n_in), sigma_b
        self.w_mu = nn.Parameter(torch.randn(n_out, n_in) / np.sqrt(n_in))
        self.b_mu = nn.Parameter(torch.zeros(n_out))
        rho0 = float(np.log(np.expm1(init_std)))            # softplus(rho0) = init_std
        self.w_rho = nn.Parameter(torch.full((n_out, n_in), rho0))
        self.b_rho = nn.Parameter(torch.full((n_out,), rho0))

    def forward(self, h):
        w_std, b_std = F.softplus(self.w_rho), F.softplus(self.b_rho)
        w = self.w_mu + w_std * torch.randn_like(w_std)     # reparameterization
        b = self.b_mu + b_std * torch.randn_like(b_std)
        return h @ w.T + b

    def kl(self):
        def kl_gauss(mu, std, prior_std):
            return (torch.log(prior_std / std) + (std ** 2 + mu ** 2) / (2 * prior_std ** 2) - 0.5).sum()
        return (kl_gauss(self.w_mu, F.softplus(self.w_rho), torch.tensor(self.prior_w))
                + kl_gauss(self.b_mu, F.softplus(self.b_rho), torch.tensor(self.prior_b)))


def make_bnn(hidden=50, init_std=0.05, seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(
        BayesLinear(1, hidden, init_std=init_std), nn.Tanh(),
        BayesLinear(hidden, hidden, init_std=init_std), nn.Tanh(),
        BayesLinear(hidden, 1, init_std=init_std),
    )


def train_bbb(net, x, y, steps=20000, lr=1e-2, n_mc=5, kl_weight=1.0):
    """Minimize the negative ELBO = expected negative log likelihood + kl_weight * KL."""
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    history = []
    for t in range(steps):
        opt.zero_grad()
        nll = sum(((net(x) - y) ** 2).sum() / (2 * SIGMA_Y ** 2) for _ in range(n_mc)) / n_mc
        kl = sum(m.kl() for m in net if isinstance(m, BayesLinear))
        loss = nll + kl_weight * kl
        loss.backward()
        opt.step(); sched.step()
        history.append((float(nll.detach()), float(kl.detach())))
    return history


def predict_bbb(net, x_new, n_samples=500):
    """Draw weights from q many times to get the mean and standard deviation of the prediction."""
    with torch.no_grad():
        fs = torch.stack([net(x_new)[:, 0] for _ in range(n_samples)])
    return fs.mean(0), torch.sqrt(fs.var(0) + SIGMA_Y ** 2)
```

`kl_weight` is a number that multiplies the KL term. When it's 1, you have the original ELBO. The results will show you why we made it adjustable.

## What happens with the original ELBO?

First, let's train with a KL weight of 1, exactly as in the formula.

```python
net_full = make_bnn(init_std=0.01)
hist = train_bbb(net_full, x, y, lr=3e-3, kl_weight=1.0)
print(f"expected NLL = {np.mean([h[0] for h in hist[-200:]]):.1f}, KL = {hist[-1][1]:.1f}")
report("Bayes by Backprop", *predict_bbb(net_full, XS))
```

```text
expected NLL = 210.7, KL = 121.1
Bayes by Backprop      x=+0: -0.08 +- 0.52  x=+2: +0.62 +- 0.23  x=+5: +0.61 +- 0.23
```

**With the original ELBO, the mean-field Gaussian failed to fit the data.** If it had fit the 40 points down to the noise level, the expected negative log likelihood should be around 20. We got 210.7. In the left panel of the figure below, the prediction doesn't follow the waves in the data. It's stuck in the shape of a step, and the predictions at $x=2$ and $x=5$ are almost the same, 0.62 and 0.61. Changing the initial standard deviation to 0.05 and the learning rate to $10^{-2}$ didn't help (the negative log likelihood was 209.1).

It comes down to the size of the two terms. The KL term adds up how far each of the 2,701 weights has moved from the prior. The data term is a sum over just 40 data points. To fit the data, the network has to move the means of many weights and shrink their standard deviations. If that costs more in KL than it gains in fit, the optimizer would rather leave the weights at the prior. And that's what happened: after training, 95% of the weights still had a standard deviation of at least 90% of the prior's. The independence assumption makes it worse, because it can't express directions in which the weights move together.

## Lowering the weight of the KL term

The most common fix in practice is to multiply the KL term by a number less than 1.

```python
net_bbb = make_bnn(init_std=0.05)
hist = train_bbb(net_bbb, x, y, lr=1e-2, kl_weight=0.1)
print(f"expected NLL = {np.mean([h[0] for h in hist[-200:]]):.1f}, KL = {hist[-1][1]:.1f}")
report("Bayes by Backprop", *predict_bbb(net_bbb, XS))
```

```text
expected NLL = 36.0, KL = 650.5
Bayes by Backprop      x=+0: +0.07 +- 0.67  x=+2: +0.30 +- 0.18  x=+5: +1.38 +- 0.16
```

```{figure} ../figures/fig7_3_2a_bbb.png
:alt: Left, with the full ELBO the prediction is a step that misses the data. Right, with a KL weight of 0.1 it follows the data and widens in the gap, but stays narrow outside
:width: 95%
```

With a KL weight of 0.1, the negative log likelihood drops to 36.0, so the network is starting to fit the data. In the gap, the standard deviation is 0.67, about two thirds of HMC's 1.01. Outside, at $x=5$, it's just 0.16, so the uncertainty hardly grew there. Even now, 86% of the weights still have a standard deviation close to the prior's.

:::{note}
With a lower KL weight, the objective is no longer the ELBO of the original posterior. You're approximating a posterior whose likelihood is raised to the power $1/0.1 = 10$, as if you'd seen every data point 10 times. Posteriors like this are called **cold posteriors**, and why they work better is still being debated.
:::

Mean-field variational inference doubles the number of parameters, and its gradients are noisy, so it can be tricky to train on large networks. There are improvements. Local reparameterization adds the noise to the output of a layer instead of the weights, which lowers the variance of the gradients. Matrix Gaussian distributions allow correlations between the rows and columns of a weight matrix. But as long as you assume independence, its limits stay with you.

:::{note}
Further reading: C. Blundell, J. Cornebise, K. Kavukcuoglu, and D. Wierstra, "Weight Uncertainty in Neural Networks," ICML 2015. A. Graves, "Practical Variational Inference for Neural Networks," NIPS 2011.
:::

Is there a way to get something similar without a separate distribution for every weight? There is, and you may already be using it. It's [dropout](mc-dropout.md).
