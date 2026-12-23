# 7.3.4 Deep Ensembles

A **deep ensemble** trains the same network several times from different starting points, and averages the predictions.

If one doctor tells you something serious, you might go to a few others for a second opinion. When they all say the same thing, you feel surer. When they disagree, you know the case isn't clear. Each member of an ensemble is like one of those doctors: same training material, different starting point. The method doesn't start from Bayes' theorem, but its uncertainty works so well in practice that it's often the baseline other methods are compared with.

## How do you combine the predictions?

Say you've trained $M$ networks and have weights $\boldsymbol{\theta}_1, \dots, \boldsymbol{\theta}_M$. **The predictive distribution is a mixture of the members' predictive distributions, all with equal weight.**

$$
p(y_* \mid \mathbf{x}_*, \mathcal{D}) \approx \frac{1}{M} \sum_{m=1}^{M} p(y_* \mid \mathbf{x}_*, \boldsymbol{\theta}_m)
$$

In regression, if member $m$ predicts $\mathcal{N}(\mu_m(\mathbf{x}_*), \sigma_m^2(\mathbf{x}_*))$, the mean and variance of the mixture are

$$
\mu_* = \frac{1}{M} \sum_{m} \mu_m, \qquad \sigma_*^2 = \underbrace{\frac{1}{M} \sum_{m} \sigma_m^2}_{\text{within members}} + \underbrace{\frac{1}{M} \sum_{m} \mu_m^2 - \mu_*^2}_{\text{between members}}
$$

The second part, how much the members disagree, plays the role of epistemic uncertainty. Put this next to the Bayesian model average in [Section 7.1](what-is-a-bnn.md), and you can read a deep ensemble as approximating the posterior by $M$ points. Variational inference and the Laplace approximation draw one peak in detail. A deep ensemble puts just one dot on each peak, but it covers several.

:::{note}
In the original method of Lakshminarayanan and colleagues (2017), each network outputs both a mean and a variance, and trains on the negative log likelihood. To keep the comparison fair, we fix the noise at $\sigma_y = 0.15$ and use the MAP training from Section 7.1 as is.
:::

## How do you implement it?

```python
def train_ensemble(n_models, x, y):
    """Train the same network several times, changing only the initialization."""
    return [train_map(make_mlp(seed=m), x, y) for m in range(n_models)]


def ensemble_predict(nets, x_new):
    """Mean and variance of the Gaussian mixture."""
    with torch.no_grad():
        mus = torch.stack([net(x_new)[:, 0] for net in nets])
    mean = mus.mean(0)
    var = (SIGMA_Y ** 2 + mus ** 2).mean(0) - mean ** 2
    return mean, torch.sqrt(var), mus
```

We'll train 20 networks, and compare predictions that use 1, 5, and all 20 of them.

```python
nets = train_ensemble(20, x, y)
for m in [1, 5, 20]:
    mean, std, mus = ensemble_predict(nets[:m], XS)
    report(f"Deep ensemble (M={m})", mean, std)
```

```text
Deep ensemble (M=1)    x=+0: +0.04 +- 0.15  x=+2: +0.23 +- 0.15  x=+5: +3.39 +- 0.15
Deep ensemble (M=5)    x=+0: -0.10 +- 0.17  x=+2: +0.24 +- 0.15  x=+5: +3.42 +- 0.18
Deep ensemble (M=20)   x=+0: -0.12 +- 0.20  x=+2: +0.24 +- 0.15  x=+5: +3.43 +- 0.19
```

```{figure} ../figures/fig7_3_4a_deep_ensemble.png
:alt: Left, five networks trained from five seeds draw nearly the same curve. Right, the ensemble band is only slightly wider in the gap, far narrower than HMC, shown by dashed lines
:width: 95%
```

## Why is the band so narrow?

**A deep ensemble is only as uncertain as its members are different, and here they all ended up at nearly the same function.** At $x=0$, the first five members predict 0.04, −0.06, −0.20, −0.12, and −0.18. At $x=5$, they predict 3.39, 3.36, 3.60, 3.40, and 3.32. Even with 20 members, the standard deviation in the gap is 0.20, nowhere near HMC's 1.01.

There's something else to notice. At $x=5$, the members gather between 3.3 and 3.6, and HMC predicts $2.43 \pm 0.55$. Every member is a MAP estimate, so it's a point where the posterior density is highest. But in a space with 2,701 dimensions, there's far more probability in the vast region where the density is a bit lower than right around the top. That vast region is where HMC spends its time, and the functions there look quite different from the MAP estimate. You can't see that by collecting summits.

How diverse the members are depends a lot on the problem. Ours has a one-dimensional input, a smooth tanh activation, and a strong Gaussian prior. Wherever you start, you're pulled toward the same smooth function that connects the data. For large image classifiers, the loss landscape is complicated, and there are many solutions that stand for different functions. There, a different starting point is enough to make the members different, and deep ensembles have repeatedly been reported to beat variational inference and MC dropout in both accuracy and calibration. If your members aren't diverse enough, you can resample the data for each one (bagging), give them different hyperparameters, or add a random function from the prior to each.

:::{note}
Both training and prediction cost $M$ times as much. Some methods, such as SWAG, lower the cost by collecting several sets of weights along a single training run.
:::

:::{note}
Further reading: B. Lakshminarayanan, A. Pritzel, and C. Blundell, "Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles," NIPS 2017. S. Fort, H. Hu, and B. Lakshminarayanan, "Deep Ensembles: A Loss Landscape Perspective," arXiv:1912.02757, 2019.
:::

To explore where the probability really is, and not only the summits, you need sampling. Next up are [HMC and SGLD](hmc-and-sgld.md).
