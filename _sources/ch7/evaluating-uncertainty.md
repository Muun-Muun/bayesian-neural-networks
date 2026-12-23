# 7.4 Evaluating Uncertainty

To evaluate uncertainty, you check whether a model is right as often as its confidence says it should be.

Think of a friend who's always giving you tips. If they say "I'm 70% sure," and over the years they've been right about 70% of those times, you know how to use their advice. This property is called **calibration**. Two models can have the same accuracy, but if one says "I'm not sure" when it's wrong, and the other says 99% even then, they're not equally useful.

## Does the confidence match the accuracy?

For an input $\mathbf{x}_n$, call the probability of the class the model picked its **confidence**, $c_n$. Sort the test data into confidence bins $B_1, \dots, B_K$, and for each bin, compute the average confidence $\mathrm{conf}(B_k)$ and the accuracy $\mathrm{acc}(B_k)$. Plot them against each other and you have a **reliability diagram**. For a perfectly calibrated model, all the points are on the diagonal. **The expected calibration error (ECE) is the gap between confidence and accuracy, averaged over the bins and weighted by the number of samples in each.**

$$
\mathrm{ECE} = \sum_{k=1}^{K} \frac{|B_k|}{N} \, \bigl| \mathrm{acc}(B_k) - \mathrm{conf}(B_k) \bigr|
$$

Along with ECE, we look at the **negative log likelihood (NLL)** on the test data.

$$
\mathrm{NLL} = -\frac{1}{N} \sum_{n=1}^{N} \log p(y_n \mid \mathbf{x}_n, \mathcal{D})
$$

NLL depends on the probability you gave to the correct answer, so being confident and wrong costs you a lot. It measures accuracy and calibration in a single score.

## Can it tell when it sees something new?

An input that's nothing like the training data is called **out-of-distribution (OOD)**. Good uncertainty should go up for inputs like that. We measure the uncertainty with the entropy of the predictive distribution.

$$
\mathbb{H}[y_* \mid \mathbf{x}_*, \mathcal{D}] = -\sum_{c} p(y_* = c \mid \mathbf{x}_*, \mathcal{D}) \, \log p(y_* = c \mid \mathbf{x}_*, \mathcal{D})
$$

**Mix ordinary test inputs with OOD inputs, and see how well you can tell them apart by entropy alone. The score for this is AUROC.** It's the probability that a randomly chosen OOD input has a higher entropy than a randomly chosen ordinary one. A score of 1 means you can always tell, and 0.5 is no better than a coin flip. Below 0.5, the model is actually *more* confident on inputs it's never seen.

## The experiment: two moons

We'll compare four methods on a binary classification problem in two dimensions. We train on 200 points in the shape of two interlocking half-moons, and test on 5,000 points from the same distribution. For OOD inputs, we draw 5,000 points from a ring far away from the data, with a radius between 4 and 6. The network has two hidden layers of 50 ReLU units each. We train it for 3,000 steps without weight decay, on purpose, so that it's easy to overfit.

```python
import torch.nn.functional as F

def make_moons(n, noise=0.25, seed=0):
    """Two-moons data (binary classification)."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, np.pi, n)
    label = rng.integers(0, 2, n)
    x = np.where(label[:, None] == 0,
                 np.c_[np.cos(t), np.sin(t)],
                 np.c_[1 - np.cos(t), 0.5 - np.sin(t)])
    x = x + noise * rng.normal(size=x.shape)
    return torch.tensor(x), torch.tensor(label, dtype=torch.float64)


def make_ood(n, seed=0):
    """Out-of-distribution (OOD) inputs on a ring far from the training data."""
    rng = np.random.default_rng(seed)
    ang, r = rng.uniform(0, 2 * np.pi, n), rng.uniform(4, 6, n)
    return torch.tensor(np.c_[0.5 + r * np.cos(ang), 0.25 + r * np.sin(ang)])


def make_classifier(hidden=50, p_drop=0.0, seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(2, hidden), nn.ReLU(), nn.Dropout(p_drop),
        nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(p_drop),
        nn.Linear(hidden, 1),
    )


def train_classifier(net, x, y, steps=3000, lr=1e-2, weight_decay=0.0):
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    net.train()
    for _ in range(steps):
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(net(x)[:, 0], y).backward()
        opt.step()
    net.eval()
    return net
```

There's one prediction function per method. The point estimate uses the output of the network as is. MC dropout and the deep ensemble average the probabilities. The last-layer Laplace approximation works as in [Section 7.3.1](laplace.md), with one change for classification. The logit has a distribution $\mathcal{N}(\mu_*, s_*^2)$, and there's no closed form for its average after the sigmoid, so we use the probit approximation, $\sigma\bigl(\mu_* / \sqrt{1 + \pi s_*^2 / 8}\bigr)$. The larger the variance $s_*^2$ of the logit, the more the probability is pulled toward 0.5.

```python
def predict_map(net, x_new):
    with torch.no_grad():
        return torch.sigmoid(net(x_new)[:, 0])


def predict_mc_dropout(net, x_new, n_samples=200):
    net.train()                                   # keep dropout on for prediction too
    with torch.no_grad():
        p = torch.stack([torch.sigmoid(net(x_new)[:, 0]) for _ in range(n_samples)]).mean(0)
    net.eval()
    return p


def predict_ensemble(nets, x_new):
    return torch.stack([predict_map(net, x_new) for net in nets]).mean(0)


def predict_last_layer_laplace(net, x, x_new, prior_prec=1.0):
    """Last-layer Laplace approximation + probit approximation for the predictive probability."""
    feats = lambda z: torch.cat([net[:-1](z), torch.ones(len(z), 1)], dim=1).detach()
    Phi, Phi_new = feats(x), feats(x_new)
    p = torch.sigmoid(net(x)[:, 0]).detach()
    H = Phi.T @ (Phi * (p * (1 - p))[:, None]) + prior_prec * torch.eye(Phi.shape[1])
    mu = net(x_new)[:, 0].detach()
    var = (Phi_new @ torch.linalg.solve(H, Phi_new.T)).diagonal()
    return torch.sigmoid(mu / torch.sqrt(1 + np.pi * var / 8))
```

Next, the metrics.

```python
def accuracy(p, y):
    return float(((p > 0.5).double() == y).double().mean())


def nll(p, y):
    p = p.clamp(1e-12, 1 - 1e-12)
    return float(-(y * p.log() + (1 - y) * (1 - p).log()).mean())


def reliability(p, y, n_bins=10):
    """Average confidence, accuracy, and share of samples in each confidence bin (confidence = probability of the predicted class)."""
    conf = torch.maximum(p, 1 - p)
    correct = ((p > 0.5).double() == y).double()
    edges = torch.linspace(0.5, 1.0, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            rows.append((float(conf[m].mean()), float(correct[m].mean()), float(m.double().mean())))
    return rows


def ece(p, y, n_bins=10):
    return sum(w * abs(a - c) for c, a, w in reliability(p, y, n_bins))


def entropy(p):
    p = p.clamp(1e-12, 1 - 1e-12)
    return -(p * p.log() + (1 - p) * (1 - p).log())


def auroc(score_in, score_out):
    """Probability that an OOD input scores higher than an in-distribution input."""
    s = torch.cat([score_in, score_out])
    ranks = torch.empty_like(s)
    order = s.argsort()
    ranks[order] = torch.arange(1, len(s) + 1, dtype=s.dtype)
    n_in, n_out = len(score_in), len(score_out)
    return float((ranks[n_in:].sum() - n_out * (n_out + 1) / 2) / (n_in * n_out))
```

```python
x, y = make_moons(200, seed=0)
x_te, y_te = make_moons(5000, seed=1)
x_ood = make_ood(5000)

nets = [train_classifier(make_classifier(seed=s), x, y) for s in range(5)]
net_do = train_classifier(make_classifier(p_drop=0.2, seed=0), x, y)
methods = {
    "MAP": lambda z: predict_map(nets[0], z),
    "Last-layer Laplace": lambda z: predict_last_layer_laplace(nets[0], x, z),
    "MC dropout": lambda z: predict_mc_dropout(net_do, z),
    "Deep ensemble (M=5)": lambda z: predict_ensemble(nets, z),
}

print(f"{'method':<22s} acc    NLL    ECE    conf(OOD)  AUROC")
for name, pred in methods.items():
    p_te, p_ood = pred(x_te), pred(x_ood)
    conf_ood = float(torch.maximum(p_ood, 1 - p_ood).mean())
    print(f"{name:<22s} {accuracy(p_te, y_te):.3f}  {nll(p_te, y_te):.3f}  {ece(p_te, y_te):.3f}  {conf_ood:.3f}      {auroc(entropy(p_te), entropy(p_ood)):.3f}")
```

```text
method                 acc    NLL    ECE    conf(OOD)  AUROC
MAP                    0.918  1.007  0.074  0.999      0.341
Last-layer Laplace     0.918  0.317  0.046  0.916      0.556
MC dropout             0.915  0.394  0.052  0.975      0.254
Deep ensemble (M=5)    0.920  0.668  0.055  0.941      0.392
```

## Same accuracy, different calibration

```{figure} ../figures/fig7_4a_reliability.png
:alt: Reliability diagrams for the four methods. MAP falls far below the diagonal around a confidence of 0.85, and the other methods move closer to it
:width: 100%
```

**All four methods have nearly the same accuracy, 0.915 to 0.920, but their NLL and ECE are very different.** The point estimate (MAP) has the worst NLL, 1.007. It gave 97% of the test data a confidence of 0.9 or more, and in that range its actual accuracy was 0.93. In the range from 0.8 to 0.9, its accuracy was only 0.47. It's sure of itself even when it's wrong, which is classic **overconfidence**. All three approximations bring the NLL down to between a third and two thirds of that (0.317 to 0.668), and the ECE from 0.074 to between 0.046 and 0.055. In the reliability diagrams, the points move up toward the diagonal.

Notice, too, that the last-layer Laplace approximation and MC dropout, which were among the weakest in the regression experiment, have the best NLL here. The ranking depends on the problem.

## The farther away, the more confident

```{figure} ../figures/fig7_4b_confidence_map.png
:alt: Confidence over the input space for the four methods. MAP is confident almost everywhere. The others have fan-shaped regions of lower confidence, but remain confident in most directions
:width: 100%
```

The figure shows the confidence at every point of the input space, with the training data in the middle. The result isn't what you'd hope for. **On the ring far from the data, all four methods had an average confidence above 0.9, and only the last-layer Laplace approximation had an AUROC above 0.5 (0.556).** Instead of becoming unsure about OOD inputs, the other three were more confident about them than about ordinary ones.

The cause is built into ReLU networks. A ReLU network is a piecewise linear function, so as an input moves away from the origin, the logit grows in proportion to the distance. After the sigmoid, the probability sticks to 0 or 1 (Hein et al., 2019). That's why the map of the point estimate is dark everywhere except for thin lines along the decision boundary. For the deep ensemble and MC dropout, confidence only drops in the fan-shaped regions where the members' decision boundaries split up. In directions where all the members extrapolate the same way, they're still confident. In the last-layer Laplace approximation, the variance of the logit grows with the square of the distance, which cancels the growth of the mean, so at least the confidence doesn't stick to 1 (Kristiadi et al., 2020). Even so, an average of 0.916 is hardly low.

:::{note}
The approximations aren't the only ones to blame here. The prior is part of the problem too. A Gaussian prior on the weights doesn't contain the belief "far from the data, I should say I don't know." Compare that with [Gaussian processes](../ch4/predictions.md), where a model with an RBF kernel goes back to its prior as you move away from the data. Some methods design the network to preserve distances between inputs, and replace the last layer with a Gaussian process.
:::

## Don't trust a single number

The metrics have limits of their own. ECE changes with how you choose the bins, and a useless model that always predicts the class proportions has an ECE of 0. **So don't look at ECE alone. Look at it together with accuracy and NLL.** OOD results depend a lot on what you decide to call OOD. If you moved the ring closer to the data, or kept only the part near the decision boundary, you'd get very different numbers.

If there's one thing to take away from this chapter, it's that the quality of a Bayesian neural network depends on three things together: the prior, the approximation, and how you evaluate it. The method closest to HMC on a small regression problem might not be the best calibrated on a classification problem. A method that's well calibrated on familiar data can still be overconfident on new data. To find out what works for your problem, you have to measure it yourself.

:::{note}
Further reading: C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On Calibration of Modern Neural Networks," ICML 2017. M. Hein, M. Andriushchenko, and J. Bitterwolf, "Why ReLU Networks Yield High-Confidence Predictions Far Away from the Training Data and How to Mitigate the Problem," CVPR 2019. A. Kristiadi, M. Hein, and P. Hennig, "Being Bayesian, Even Just a Bit, Fixes Overconfidence in ReLU Networks," ICML 2020. Y. Ovadia et al., "Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty under Dataset Shift," NeurIPS 2019.
:::

In the last chapter, we'll leave neural networks and follow something that moves: a hidden state that changes over time, seen only through noisy measurements. That's the job of the Kalman filter, in [Chapter 8](../ch8/index.md).
