# The Basic: Bayesian Neural Networks

Show a well-trained image classifier a photo of a cat, and it says "cat, 98%." Show it something it has never seen, like a blurry toaster, and it may still say "cat, 95%." An ordinary neural network always has an answer. What it can't do is tell you when it doesn't know.

That's no big deal when a recommendation app suggests an odd video. It matters a lot when a self-driving car meets an unfamiliar object, or when a medical model looks at a rare scan. In those cases, "how much should I trust this answer?" is as important as the answer itself.

A **Bayesian neural network** takes on this problem directly. Instead of learning a single value for each weight, it learns a probability distribution over the weights. So every prediction comes with a measure of how uncertain it is. This book builds up to that idea from the ground, one piece at a time.

You'll need some basic probability, a little linear algebra, and enough Python to read short functions. Every method comes with code you can run yourself.

## Contents

All eight chapters are here. There's also a [Korean edition](https://wikidocs.net/book/22273).

| Chapter | What's inside |
| --- | --- |
| [1. Bayesian Statistics](ch1/index.md) | [Bayes' rule](ch1/bayes-rule.md), [Bayesian inference](ch1/bayesian-inference.md), [conjugate priors](ch1/conjugate-priors.md), [choosing a prior](ch1/choosing-a-prior.md), [model selection](ch1/model-selection.md), [why we need approximations](ch1/why-approximate.md) |
| [2. Markov Chains](ch2/index.md) | [The Markov property](ch2/markov-property.md), [Markov chains](ch2/markov-chain.md), [the transition matrix](ch2/transition-matrix.md), [stationary distributions](ch2/stationary-distribution.md) |
| [3. Sampling-Based Inference](ch3/index.md) | [Monte Carlo](ch3/monte-carlo.md), [importance sampling](ch3/importance-sampling.md), [MCMC](ch3/mcmc.md), [Hamiltonian Monte Carlo](ch3/hamiltonian-monte-carlo.md), [checking convergence](ch3/convergence.md), [particle filters](ch3/particle-filter.md) |
| [4. Gaussian Processes](ch4/index.md) | [What a GP is](ch4/what-is-a-gp.md), [kernels](ch4/kernels.md), [GP regression](ch4/gp-regression.md), [learning the kernel](ch4/learning-the-kernel.md), [the link to neural networks](ch4/gps-and-neural-networks.md) |
| [5. Variational Inference](ch5/index.md) | [The ELBO](ch5/what-is-vi.md), [mean-field methods](ch5/variational-family.md), [the reparameterization trick](ch5/reparameterization.md), [minibatches and amortization](ch5/stochastic-and-amortized-vi.md), [the Laplace approximation](ch5/laplace-approximation.md) |
| [6. Bayesian Optimization](ch6/index.md) | [Surrogate models](ch6/surrogate-models.md), [acquisition functions](ch6/acquisition-functions.md), [comparing them](ch6/comparing-acquisition-functions.md), [hyperparameter tuning](ch6/hyperparameter-tuning.md) |
| [7. Bayesian Neural Networks](ch7/index.md) | [Weight priors](ch7/weight-priors.md), [the Laplace approximation](ch7/laplace.md), [Bayes by Backprop](ch7/bayes-by-backprop.md), [MC dropout](ch7/mc-dropout.md), [deep ensembles](ch7/deep-ensembles.md), [HMC and SGLD](ch7/hmc-and-sgld.md), [calibration](ch7/evaluating-uncertainty.md) |
| [8. State-Space Models and the Kalman Filter](ch8/index.md) | [Filtering and smoothing](ch8/filtering-and-smoothing.md), [the Kalman filter](ch8/kalman-filter.md), [EKF](ch8/extended-kalman-filter.md) and [UKF](ch8/unscented-kalman-filter.md), [orbit determination](ch8/orbit-determination.md) |

## Where to start

You don't have to read every page in order.

- **New to Bayesian statistics?** Read [1.1](ch1/bayes-rule.md), [1.2](ch1/bayesian-inference.md), and [1.6](ch1/why-approximate.md).
- **Here for Markov chains?** Start at [2.1](ch2/markov-property.md) and go straight through to [2.4](ch2/stationary-distribution.md).
- **Want to run MCMC?** Read [3.2](ch3/mcmc.md) and [3.2.1](ch3/metropolis-hastings.md), then [3.2.4](ch3/convergence.md) to check your results.
- **Interested in Gaussian processes?** Chapter 4 stands mostly on its own. Start at [4.1](ch4/what-is-a-gp.md).
- **Here for Bayesian neural networks?** Start at [7.1](ch7/what-is-a-bnn.md), and use [7.3](ch7/approximating-the-posterior.md) to compare the methods.
- **Tracking something that moves?** Read [8.1](ch8/state-space-models.md) to [8.3](ch8/kalman-filter.md), then see it at work in [8.6](ch8/orbit-determination.md).

## Setup

The code needs Python with NumPy, SciPy, and Matplotlib. Chapter 7 also needs [PyTorch](https://pytorch.org/get-started/locally/).

```bash
pip install numpy scipy matplotlib
```

## Videos

Short video lessons that go with the book are on YouTube.

- [Markov Property: Do We Need the Past to Predict the Future?](https://youtu.be/Zztuk_WfVHI)
- [Markov Chain: How One Simple Rule Builds 100 Days of Weather](https://youtu.be/EZP1GokZGzE)

## References

The explanations, code, and figures were made for this book. The main source for the underlying material is Murphy's textbook.

- Kevin P. Murphy, *Probabilistic Machine Learning: Advanced Topics*, MIT Press, 2023
- David M. Blei, Alp Kucukelbir, and Jon D. McAuliffe, "Variational Inference: A Review for Statisticians," *Journal of the American Statistical Association*, 2017
- Roman Garnett, *Bayesian Optimization*, Cambridge University Press, 2023
- Simo Särkkä and Lennart Svensson, *Bayesian Filtering and Smoothing*, 2nd ed., Cambridge University Press, 2023
