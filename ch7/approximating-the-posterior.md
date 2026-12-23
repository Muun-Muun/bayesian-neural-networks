# 7.3 Approximating the Posterior

There's no formula for the posterior of a neural network. So to use a Bayesian neural network, you have to pick a method of **approximate inference**.

Suppose you want to learn the shape of a mountain range. You could climb to one summit and measure how steep it is around you. You could drop several people in different places and have each find a summit of their own. Or you could take your time and walk all over the range. The more accurate the picture, the more it costs.

## Why is this posterior so hard?

**It has a huge number of dimensions, and a huge number of peaks.** The dimensions come from the number of parameters. The peaks have a structural cause. Swap two units in a hidden layer, along with the weights connected to them, and the output of the network doesn't change at all. A single layer with $H$ units has $H!$ arrangements like that. With an odd activation function such as tanh, you can also flip the signs of all the weights going in and out of a unit without changing the output, which gives you another factor of $2^H$. On top of that, there are peaks that stand for truly different functions and fit the data about equally well.

Luckily, what we want isn't the distribution of the weights. It's the distribution of the predictions. Peaks that only differ in the order of the units stand for the same function, so knowing one of them is enough. That's why we judge an approximation by **how similar its predictions are**, and not by looking at the weights.

## Five ways to approximate it

| Method | How it represents the posterior | Extra cost |
| --- | --- | --- |
| [7.3.1 Laplace approximation](laplace.md) | One Gaussian centered on the MAP estimate | One training run, plus an approximate Hessian |
| [7.3.2 Variational inference](bayes-by-backprop.md) | An independent Gaussian for each weight | Twice the parameters, one training run |
| [7.3.3 MC dropout](mc-dropout.md) | The weights you get from dropout masks | One training run, many predictions |
| [7.3.4 Deep ensembles](deep-ensembles.md) | $M$ sets of weights trained from different starting points | $M$ training runs |
| [7.3.5 MCMC](hmc-and-sgld.md) | Samples drawn from the posterior itself | Tens of thousands to millions of gradients |

The cost generally goes up as you go down the table. Only MCMC comes with a guarantee that it converges to the true posterior if you run it long enough. So we'll use Hamiltonian Monte Carlo (HMC) as our reference and compare the others with it.

## How different are the results?

Here's what happens when you apply all of them to the regression problem from [Section 7.1](what-is-a-bnn.md). Each entry is the predictive mean plus or minus the predictive standard deviation. The code and details are in the sections that follow. The true function is 0 at $x=0$, 0.24 at $x=2$, and 1.96 at $x=5$.

| Method | $x=0$ (gap) | $x=2$ (data) | $x=5$ (outside) |
| --- | --- | --- | --- |
| MAP (noise only) | +0.04 ± 0.15 | +0.23 ± 0.15 | +3.39 ± 0.15 |
| Laplace (all weights) | +0.04 ± 0.64 | +0.23 ± 0.16 | +3.39 ± 1.10 |
| Laplace (last layer) | +0.04 ± 0.15 | +0.23 ± 0.15 | +3.39 ± 0.20 |
| Variational inference (KL weight 0.1) | +0.07 ± 0.67 | +0.30 ± 0.18 | +1.38 ± 0.16 |
| MC dropout ($p=0.1$) | +0.02 ± 0.21 | +0.31 ± 0.20 | +1.49 ± 0.21 |
| Deep ensemble ($M=5$) | −0.10 ± 0.17 | +0.24 ± 0.15 | +3.42 ± 0.18 |
| SGLD | −0.02 ± 0.72 | +0.26 ± 0.20 | +2.27 ± 0.49 |
| HMC (reference) | −0.03 ± 1.01 | +0.27 ± 0.16 | +2.43 ± 0.55 |

```{figure} ../figures/fig7_3a_std_comparison.png
:alt: Predictive standard deviation of each method along x. They agree where there is data. In the gap, HMC rises the highest, followed by SGLD, Bayes by Backprop, and the full Laplace approximation, while MC dropout and the deep ensemble stay nearly flat
:width: 85%
```

The figure shows the predictive standard deviation along $x$. **Where there's data, all the methods are about the same, between 0.15 and 0.20. They only differ where there isn't any.** Here's what stands out.

- In the gap ($x=0$), HMC has a standard deviation of 1.01. SGLD (0.72), variational inference (0.67), and the full Laplace approximation (0.64) get to around 60 to 70% of that. The deep ensemble (0.17), MC dropout (0.21), and the last-layer Laplace approximation (0.15) are hardly different from MAP (0.15).
- Outside ($x=5$), SGLD (0.49) is closest to HMC (0.55). The full Laplace approximation (1.10) is twice as wide as HMC, and the rest stay between 0.16 and 0.21.
- The means differ too. At $x=5$, MAP and the deep ensemble say about 3.4, and HMC says 2.43. The true value is 1.96. There's no data here, so getting the mean right is partly luck. But HMC's wide band has the true value within one standard deviation, and for the deep ensemble ($3.42 \pm 0.18$) it's 8 standard deviations away.

:::{note}
Don't take this ranking as a general conclusion. It comes from one 1D problem with 40 data points and 2,701 parameters, with one setting for each method. On large problems such as image classification, deep ensembles are considered one of the most reliable ways to get uncertainty. Here their band came out narrow because all the members share the same strong prior and end up at similar solutions. The next sections look at when each method works and when it doesn't.
:::

Let's begin with the oldest and simplest, which puts a Gaussian around the MAP estimate: [the Laplace approximation](laplace.md).
