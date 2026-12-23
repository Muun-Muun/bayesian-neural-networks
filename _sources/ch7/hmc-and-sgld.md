# 7.3.5 Sampling with HMC and SGLD

**Markov chain Monte Carlo (MCMC)** draws samples of the weights straight from the posterior, without assuming anything about its shape.

The other methods are like describing a city from a postcard or two. MCMC is like living there and walking its streets every day. The other methods begin by swapping the posterior for a Gaussian or a handful of points. MCMC comes with a guarantee that it converges to the real posterior if you run it long enough. That's why research on Bayesian neural networks treats MCMC, and HMC in particular, as the closest thing to the right answer, and uses it to judge other methods. What you pay is computing time.

## Which kind of MCMC works for a neural network?

In thousands of dimensions, almost every random walk proposal gets rejected. **For neural networks, we use [Hamiltonian Monte Carlo](../ch3/hamiltonian-monte-carlo.md), which follows the gradient and moves a long way in one go.** The potential energy is the negative log joint.

$$
U(\boldsymbol{\theta}) = -\log p(\mathcal{D} \mid \boldsymbol{\theta}) - \log p(\boldsymbol{\theta})
$$

Draw a new momentum $\mathbf{v} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, then take $L$ leapfrog steps.

$$
\mathbf{v} \leftarrow \mathbf{v} - \tfrac{\epsilon}{2} \nabla U(\boldsymbol{\theta}), \qquad \boldsymbol{\theta} \leftarrow \boldsymbol{\theta} + \epsilon \mathbf{v}, \qquad \mathbf{v} \leftarrow \mathbf{v} - \tfrac{\epsilon}{2} \nabla U(\boldsymbol{\theta})
$$

Finally, the change in the total energy $H = U(\boldsymbol{\theta}) + \tfrac{1}{2} \lVert \mathbf{v} \rVert^2$ decides whether you accept the move. You get $\nabla U$ from the same backpropagation you'd use for training. To handle all the weights as one long vector, we use `torch.func.functional_call`.

```python
from torch.func import functional_call

def make_potential(net, x, y):
    """Potential energy U(theta) = -log p(D, theta) for the flattened parameter vector theta."""
    names = [n for n, _ in net.named_parameters()]
    shapes = [p.shape for p in net.parameters()]
    sizes = [p.numel() for p in net.parameters()]
    stds = torch.cat([torch.full((p.numel(),), s) for p, s in zip(net.parameters(), prior_stds(net))])

    def unflatten(theta):
        parts = torch.split(theta, sizes)
        return {n: v.reshape(s) for n, v, s in zip(names, parts, shapes)}

    def predict(theta, x_new):
        return functional_call(net, unflatten(theta), (x_new,))

    def potential(theta):
        nll = ((predict(theta, x) - y) ** 2).sum() / (2 * SIGMA_Y ** 2)
        return nll + (theta ** 2 / (2 * stds ** 2)).sum()

    return potential, predict


def grad_of(potential, theta):
    theta = theta.detach().requires_grad_(True)
    u = potential(theta)
    return u.detach(), torch.autograd.grad(u, theta)[0]


def hmc(potential, theta0, n_samples, step_size, n_leapfrog, seed=0):
    """Hamiltonian Monte Carlo: n_leapfrog leapfrog steps, then a Metropolis accept step."""
    gen = torch.Generator().manual_seed(seed)
    theta = theta0.clone()
    u, g = grad_of(potential, theta)
    samples, n_accept = [], 0
    for _ in range(n_samples):
        v = torch.randn(theta.shape, generator=gen)
        h_old = u + 0.5 * (v ** 2).sum()
        th, gr = theta.clone(), g.clone()
        v = v - 0.5 * step_size * gr
        for i in range(n_leapfrog):
            th = th + step_size * v
            u_new, gr = grad_of(potential, th)
            if i < n_leapfrog - 1:
                v = v - step_size * gr
        v = v - 0.5 * step_size * gr
        h_new = u_new + 0.5 * (v ** 2).sum()
        if torch.rand((), generator=gen) < torch.exp(h_old - h_new):
            theta, u, g = th, u_new, gr
            n_accept += 1
        samples.append(theta.clone())
    return torch.stack(samples), n_accept / n_samples


def rhat(chains):
    """chains: array of shape (M, N). R-hat from the between-chain and within-chain variances."""
    m, n = chains.shape
    w = chains.var(dim=1, unbiased=True).mean()
    b = n * chains.mean(dim=1).var(unbiased=True)
    return float(torch.sqrt(((n - 1) / n * w + b / n) / w))
```

We'll start four chains from MAP estimates trained from different initial values. Each chain runs 600 iterations of 100 leapfrog steps, with a step size of 0.004, and we throw away the first third.

```python
chains, fchains = [], []
for c in range(4):
    net_c = train_map(make_mlp(seed=c), x, y)
    potential, predict = make_potential(net_c, x, y)
    theta0 = torch.cat([p.detach().flatten() for p in net_c.parameters()])
    print(f"chain {c}: U at MAP = {float(potential(theta0)):.1f}")
    s, acc = hmc(potential, theta0, n_samples=600, step_size=0.004, n_leapfrog=100, seed=c)
    s = s[200:]                               # drop the first third as burn-in
    with torch.no_grad():
        f = torch.stack([predict(t, XS)[:, 0] for t in s[::2]])
    chains.append(s); fchains.append(f)
    print(f"chain {c}: acceptance = {acc:.2f}, U at end = {float(potential(s[-1])):.1f}")

Fs = torch.stack(fchains)                     # (chain, sample, grid)
for p in PROBE:
    i = int(torch.argmin((XS[:, 0] - p).abs()))
    print(f"R-hat of f({p:+.0f}) = {rhat(Fs[:, :, i]):.3f}")
fall = Fs.reshape(-1, Fs.shape[-1])
report("HMC", fall.mean(0), torch.sqrt(fall.var(0) + SIGMA_Y ** 2))
report("HMC (model only)", fall.mean(0), fall.std(0))
```

```text
chain 0: U at MAP = 81.9
chain 0: acceptance = 0.79, U at end = 1432.8
chain 1: U at MAP = 82.9
chain 1: acceptance = 0.80, U at end = 1443.3
chain 2: U at MAP = 82.5
chain 2: acceptance = 0.81, U at end = 1397.3
chain 3: U at MAP = 81.5
chain 3: acceptance = 0.80, U at end = 1391.1
R-hat of f(+0) = 0.999
R-hat of f(+2) = 1.003
R-hat of f(+5) = 1.016
HMC                    x=+0: -0.03 +- 1.01  x=+2: +0.27 +- 0.16  x=+5: +2.43 +- 0.55
HMC (model only)       x=+0: -0.03 +- 1.00  x=+2: +0.27 +- 0.05  x=+5: +2.43 +- 0.53
```

The acceptance rate is about 0.8, and $\hat{R}$ is below 1.02 at all three points (see [Section 3.2.4](../ch3/convergence.md)). With 600 iterations, each chain computes the gradient 60,000 times. Even for this small problem, four chains took about 18 minutes.

:::{note}
We checked convergence on the function values $f(x)$, not on the weights. As we saw in [Section 7.3](approximating-the-posterior.md), there are peaks that differ only in the order of the units, so the weights can be in different places in each chain while the predictions are the same. When we first ran just 60 iterations per chain, $\hat{R}$ for $f(5)$ was 1.14, and the standard deviation in the gap came out too small, at 0.43. If you don't run MCMC long enough, you tend to underestimate the uncertainty.
:::

## Where do the samples live?

One thing in the output may surprise you. The potential energy at the MAP estimate is about 82. For the HMC samples, it's between 1,390 and 1,440. **Samples from the posterior don't sit at the summit, where the density is highest. They gather where the energy is higher by about $d/2$**, with $d$ the number of dimensions. For a Gaussian in $d$ dimensions, the energy of a sample is $d/2$ above the minimum on average. Our network has $d = 2701$, so $d/2 \approx 1350$, and the actual difference is almost exactly that. The summit has a high density but hardly any volume. A bit lower down, the density is lower, but there's so much more volume that nearly all the probability is there. This region is called the **typical set**.

That explains what we saw in [Section 7.3.4](deep-ensembles.md), where the ensemble members predicted 3.3 to 3.6 at $x=5$ and HMC predicted $2.43 \pm 0.55$. The MAP estimate isn't a typical sample from the posterior.

## What if you have a lot of data?

HMC uses all the data for every gradient, and needs all of it again for the accept step. With millions of data points, you can't afford that. **Stochastic gradient Langevin dynamics (SGLD) takes a step with a minibatch gradient and adds Gaussian noise. It's stochastic gradient descent with one extra line for the noise.**

$$
\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \frac{\epsilon}{2} \, \widehat{\nabla U}(\boldsymbol{\theta}_t) + \sqrt{\epsilon} \, \boldsymbol{\eta}_t, \qquad \boldsymbol{\eta}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I})
$$

$$
\widehat{\nabla U}(\boldsymbol{\theta}) = -\frac{N}{B} \sum_{n \in \mathcal{B}} \nabla \log p(y_n \mid \mathbf{x}_n, \boldsymbol{\theta}) - \nabla \log p(\boldsymbol{\theta})
$$

Here $\mathcal{B}$ is a minibatch of size $B$, and the factor $N/B$ makes it an unbiased estimate of the full gradient. We skip the accept step. Welling and Teh (2011) argued that if the step size $\epsilon$ is small, the discretization error and the minibatch noise are small next to the noise you add yourself, so the samples come from close to the posterior.

```python
def make_minibatch_grad(net, x, y, batch_size):
    """Minibatch estimate of the gradient of U(theta). The likelihood term is multiplied by N / B to match the full data size."""
    _, predict = make_potential(net, x, y)
    stds = torch.cat([torch.full((p.numel(),), s) for p, s in zip(net.parameters(), prior_stds(net))])

    def grad(theta, gen):
        idx = torch.randperm(len(x), generator=gen)[:batch_size]
        theta = theta.detach().requires_grad_(True)
        nll = ((predict(theta, x[idx]) - y[idx]) ** 2).sum() / (2 * SIGMA_Y ** 2)
        u = len(x) / batch_size * nll + (theta ** 2 / (2 * stds ** 2)).sum()
        return torch.autograd.grad(u, theta)[0]

    return grad, predict


def sgld(grad_fn, theta0, n_steps, step_size, thin, seed=0):
    """Stochastic gradient Langevin dynamics: half a step down the minibatch gradient, plus Gaussian noise."""
    gen = torch.Generator().manual_seed(seed)
    theta = theta0.clone()
    samples = []
    for t in range(n_steps):
        g = grad_fn(theta, gen)
        theta = theta - 0.5 * step_size * g + np.sqrt(step_size) * torch.randn(theta.shape, generator=gen)
        if (t + 1) % thin == 0:
            samples.append(theta.clone())
    return torch.stack(samples)
```

With a minibatch size of 10 and a step size of $3 \times 10^{-5}$, each chain takes 100,000 steps. We pick the samples in the same way as for HMC.

```python
fchains = []
for c in range(4):
    net_c = train_map(make_mlp(seed=c), x, y)
    grad_fn, predict = make_minibatch_grad(net_c, x, y, batch_size=10)
    theta0 = torch.cat([p.detach().flatten() for p in net_c.parameters()])
    s = sgld(grad_fn, theta0, n_steps=100000, step_size=3e-5, thin=100000 // 600, seed=c)
    s = s[len(s) // 3:]
    with torch.no_grad():
        fchains.append(torch.stack([predict(t, XS)[:, 0] for t in s[::2]]))

Fs = torch.stack(fchains)
for p in PROBE:
    i = int(torch.argmin((XS[:, 0] - p).abs()))
    print(f"R-hat of f({p:+.0f}) = {rhat(Fs[:, :, i]):.3f}")
fall = Fs.reshape(-1, Fs.shape[-1])
report("SGLD", fall.mean(0), torch.sqrt(fall.var(0) + SIGMA_Y ** 2))
```

```text
R-hat of f(+0) = 1.149
R-hat of f(+2) = 1.013
R-hat of f(+5) = 1.006
SGLD                   x=+0: -0.02 +- 0.72  x=+2: +0.26 +- 0.20  x=+5: +2.27 +- 0.49
```

```{figure} ../figures/fig7_3_5a_hmc_sgld.png
:alt: Left, HMC with a band that opens in the gap and outside. Right, SGLD has a similar shape, a little narrower in the gap and wider at the data. Dashed lines show HMC
:width: 95%
```

Of all the approximations in this chapter, SGLD has the shape most like HMC's. Outside, at $x=5$, it gives $2.27 \pm 0.49$, close to HMC's $2.43 \pm 0.55$, and its mean has moved away from MAP and toward HMC. There are two differences, though. In the gap, its standard deviation is 0.72, smaller than HMC's 1.01, and $\hat{R}$ is 1.15, so it hasn't converged yet. Langevin dynamics is like HMC with a new momentum at every single step, so it spreads slowly, like a random walk. And at the data, its standard deviation is 0.20, larger than HMC's 0.16. Without an accept step, the minibatch noise and the discretization error go straight into the variance.

What if you lower the step size to $10^{-5}$? At the data, you get 0.17, closer to HMC. But in the gap it's even narrower, 0.49, and $\hat{R}$ for $f(5)$ gets worse, 1.26. With this one number, you're trading bias against mixing speed.

:::{note}
Stochastic gradient MCMC has been developed further. SGHMC adds momentum to SGLD, and cyclical methods raise and lower the learning rate again and again to visit several peaks.
:::

:::{note}
Further reading: M. Welling and Y. W. Teh, "Bayesian Learning via Stochastic Gradient Langevin Dynamics," ICML 2011. P. Izmailov, S. Vikram, M. D. Hoffman, and A. G. Wilson, "What Are Bayesian Neural Network Posteriors Really Like?," ICML 2021. The second paper runs HMC at a large scale on networks the size of a ResNet and compares it with other approximations.
:::

So far, we've judged the uncertainty by eye, by comparing bands with HMC. Next, we'll [put numbers on how trustworthy it is](evaluating-uncertainty.md).
