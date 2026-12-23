# 8.5 Nonlinear Kalman Filters

A **nonlinear Kalman filter** handles nonlinear dynamics $f$ or observations $h$. It approximates the filtering distribution with a Gaussian, and keeps the predict-and-update structure of the Kalman filter.

Look at your reflection in the back of a spoon. A flat mirror keeps your shape, but a curved one stretches and bends it. A linear function is a flat mirror for a Gaussian. A nonlinear function is the spoon. And there are plenty of spoons in the real world. A radar doesn't measure coordinates. It measures a distance, $\sqrt{p_1^2 + p_2^2}$, and an angle, $\operatorname{atan2}(p_2, p_1)$. Gravity gets weaker with the square of the distance. After functions like these, a Gaussian is no longer a Gaussian, so a mean and a covariance can't give you the exact answer anymore.

## What happens to a Gaussian in a nonlinear function?

Let's put a Gaussian $z \sim \mathcal{N}(0.6, 0.6^2)$ into the nonlinear function $h(z) = \sin(1.5z) + 0.5z$, shown on the left. The bars on the right are the actual distribution of the output. Values pile up near the top of the function, so the result is lopsided, with a sharp spike.

```{figure} ../figures/fig8_5a_nonlinear_gaussian.png
:alt: Left, a nonlinear function with a Gaussian input. Right, the true output is skewed with a sharp spike, and the Gaussian with the same mean and variance only matches its location and spread
:width: 90%
```

You can't describe this distribution exactly with just a mean and a variance. But if you replace it with a Gaussian that has the same mean (0.822) and standard deviation (0.751), the green line, you at least get the location and the spread right. All nonlinear Kalman filters share this **Gaussian assumption**: at every step, they approximate the distribution with a single Gaussian.

## What do you have to compute?

Suppose your current approximation is $\mathcal{N}(\mu_{t-1}, \Sigma_{t-1})$. **All you need for the next step is a few expected values, which are integrals. The different nonlinear Kalman filters are different ways of computing those integrals.** In the predict step, you need the mean and covariance of the state after it's gone through $f$.

$$
\mu_{t \mid t-1} = \int f(z)\, \mathcal{N}(z \mid \mu_{t-1}, \Sigma_{t-1})\, dz, \qquad
\Sigma_{t \mid t-1} = \int (f(z) - \mu_{t \mid t-1})(f(z) - \mu_{t \mid t-1})^\top \mathcal{N}(z \mid \mu_{t-1}, \Sigma_{t-1})\, dz + Q
$$

In the update step, under the predicted distribution $\mathcal{N}(\mu_{t \mid t-1}, \Sigma_{t \mid t-1})$, you need the mean of the observation $\hat{y}_t$, its covariance $S_t$, and the cross-covariance $C_t$ between the state and the observation.

$$
\hat{y}_t = \mathbb{E}[h(z_t)], \qquad
S_t = \operatorname{Cov}[h(z_t)] + R, \qquad
C_t = \operatorname{Cov}[z_t, h(z_t)]
$$

From there on, it's just like the Kalman filter. Treat $(z_t, y_t)$ as jointly Gaussian with these means and covariances, and condition on $y_t$.

$$
K_t = C_t S_t^{-1}, \qquad \mu_t = \mu_{t \mid t-1} + K_t (y_t - \hat{y}_t), \qquad \Sigma_t = \Sigma_{t \mid t-1} - K_t S_t K_t^\top
$$

If $f$ and $h$ are linear, then $C_t = \Sigma_{t \mid t-1} H^\top$, and you're back to the Kalman filter of [Section 8.3](kalman-filter.md). If not, you have to approximate the expected values. These are the main ways to do it.

| Method | How it approximates the integrals | Where |
| --- | --- | --- |
| Extended Kalman filter (EKF) | Linearizes the function around the mean, with a first-order Taylor expansion | [8.5.1](extended-kalman-filter.md) |
| Unscented Kalman filter (UKF) | Uses a few points chosen by a fixed rule, called sigma points | [8.5.2](unscented-kalman-filter.md) |
| Cubature and Gauss-Hermite Kalman filters | Numerical integration formulas | Not covered here |
| Ensemble Kalman filter (EnKF) | The mean and covariance of random samples | Not covered here |

:::{note}
Fitting the distribution back into a fixed shape at every step, here a Gaussian, is known more broadly as assumed density filtering (ADF). The Gaussian assumption works well when the filtering distribution has one peak. If it has several, you'll want a [particle filter](../ch3/particle-filter.md).
:::

Let's start with the oldest and most widely used one, the [extended Kalman filter](extended-kalman-filter.md).
