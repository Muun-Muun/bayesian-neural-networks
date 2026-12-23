# 7.3.3 MC Dropout

**Monte Carlo dropout (MC dropout)** leaves dropout on when you make predictions. You predict many times, and use the spread of the predictions as the uncertainty.

Picture a team that has to answer a question. Each time you ask, a few random people leave the room, and you hear what the rest have to say. If the answer is the same whoever's missing, it's probably solid. If it changes depending on who's missing, it isn't. If you already have a network trained with dropout, all it takes is changing one line of code.

## Why would dropout be Bayesian?

During training, dropout sets the output of each unit to 0 with probability $p$. For the weight matrix $\mathbf{W}_l$ of layer $l$, that's like setting randomly chosen columns to 0 every time.

$$
\widetilde{\mathbf{W}}_l = \mathbf{W}_l \, \mathrm{diag}(\mathbf{z}_l), \qquad z_{l,j} \sim \mathrm{Bernoulli}(1 - p)
$$

**Treat the distribution of these random weights $\widetilde{\mathbf{W}}_l$ as a variational distribution $q(\boldsymbol{\theta})$. Then ordinary training with dropout and weight decay can be read as approximately maximizing the ELBO for this $q$.** The loss with dropout on is the expected negative log likelihood under weights drawn from $q$, and weight decay plays the role of the KL term. This interpretation is due to Gal and Ghahramani (2016).

If you accept it, you should make predictions in the same way. Draw a new mask $S$ times, and compute the mean and variance.

$$
\mathbb{E}[y_*] \approx \frac{1}{S} \sum_{s=1}^{S} f(\mathbf{x}_*; \widetilde{\boldsymbol{\theta}}^{(s)}), \qquad \mathbb{V}[y_*] \approx \sigma_y^2 + \frac{1}{S} \sum_{s=1}^{S} f(\mathbf{x}_*; \widetilde{\boldsymbol{\theta}}^{(s)})^2 - \mathbb{E}[y_*]^2
$$

## How do you implement it?

Training is the same as always. Here we use 100 hidden units, the mean squared error, and a weight decay of $10^{-4}$.

```python
def make_dropout_mlp(p, hidden=100, seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(1, hidden), nn.Tanh(), nn.Dropout(p),
        nn.Linear(hidden, hidden), nn.Tanh(), nn.Dropout(p),
        nn.Linear(hidden, 1),
    )


def train_dropout(net, x, y, steps=10000, lr=3e-3, weight_decay=1e-4):
    """Train as usual, with dropout and weight decay."""
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    net.train()
    for _ in range(steps):
        opt.zero_grad()
        loss = ((net(x) - y) ** 2).mean()
        loss.backward()
        opt.step(); sched.step()
    return net


def mc_dropout_predict(net, x_new, n_samples=500):
    """Predict many times with dropout on, and return the mean and standard deviation."""
    net.train()                                   # don't turn dropout off
    with torch.no_grad():
        fs = torch.stack([net(x_new)[:, 0] for _ in range(n_samples)])
    return fs.mean(0), fs.std(0), fs
```

Normally, you'd call `net.eval()` before predicting, to turn dropout off. With MC dropout, you leave the network in `net.train()` mode, and that's all there is to it. Let's try three dropout probabilities.

```python
for p in [0.05, 0.1, 0.3]:
    net_do = train_dropout(make_dropout_mlp(p), x, y)
    mean, fstd, fs = mc_dropout_predict(net_do, XS)
    report(f"MC dropout (p={p})", mean, torch.sqrt(fstd ** 2 + SIGMA_Y ** 2))
    rmse = float(((mc_dropout_predict(net_do, x)[0][:, None] - y) ** 2).mean().sqrt())
    print(f"   train RMSE = {rmse:.3f}")
```

```text
MC dropout (p=0.05)    x=+0: -0.07 +- 0.19  x=+2: +0.31 +- 0.18  x=+5: +1.65 +- 0.19
   train RMSE = 0.158
MC dropout (p=0.1)     x=+0: +0.02 +- 0.21  x=+2: +0.31 +- 0.20  x=+5: +1.49 +- 0.21
   train RMSE = 0.165
MC dropout (p=0.3)     x=+0: +0.05 +- 0.26  x=+2: +0.37 +- 0.25  x=+5: +1.17 +- 0.26
   train RMSE = 0.213
```

```{figure} ../figures/fig7_3_3a_mc_dropout.png
:alt: Left, with p of 0.05 the band is no wider in the gap than at the data. Right, with p of 0.3 the band is wider everywhere, including at the data
:width: 95%
```

## What decides the size of the uncertainty?

**In this experiment, the uncertainty from MC dropout couldn't tell where there was data and where there wasn't.** With $p=0.1$, the standard deviation is 0.21 in the gap, 0.20 at the data, and 0.21 outside, which is practically the same everywhere. For HMC, the three values were 1.01, 0.16, and 0.55.

You can make the band wider by raising the dropout probability. But look at $p=0.3$. It's wider in the gap (0.26), and also at the data (0.25), and the error on the training data has gone up from 0.158 at $p=0.05$ to 0.213. The size of the uncertainty is set by the $p$ we chose, not by the data. From the variational point of view, that's no surprise. The shape of the variational distribution is fixed at "turn off columns with probability $p$," and there's no variance parameter that could adapt to the data.

:::{note}
Others have found this too. Foong and colleagues (2020) showed, in theory and in experiments, that both mean-field Gaussians and MC dropout have trouble raising the uncertainty in a gap between clusters of data. There are improved versions, such as Concrete Dropout, which learns $p$ from the data.
:::

:::{note}
`nn.Dropout` draws a separate mask for each row of the input. So the curve you get from a single prediction above uses a different mask at each $x$, and it isn't one smooth function. That doesn't affect the mean and variance at each point. But if you want to draw function samples, you need to use the same mask for all inputs.
:::

Even so, MC dropout is popular, because it costs so little. You don't change the training, you don't add any parameters, and all you pay for is predicting several times. On large classification models, it often gives better calibration than a point estimate, and we'll see that in the experiment in [Section 7.4](evaluating-uncertainty.md).

:::{note}
Further reading: Y. Gal and Z. Ghahramani, "Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning," ICML 2016. A. Y. K. Foong, D. R. Burt, Y. Li, and R. E. Turner, "On the Expressiveness of Approximate Inference in Bayesian Neural Networks," NeurIPS 2020.
:::

So far, every method has stayed around a single peak. Next, we'll train the network several times and collect several peaks: [deep ensembles](deep-ensembles.md).
