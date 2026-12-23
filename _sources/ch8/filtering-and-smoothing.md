# 8.2 Filtering and Smoothing

**Bayesian filtering** means finding the posterior of the current state, $p(z_t \mid y_{1:t})$, from the observations so far, $y_{1:t}$.

You do something like it when you walk through your own house in the dark. From the last step, you have a pretty good idea where you are. You take another step, and now you're a little less sure. Then your hand touches the back of the sofa, and you know again. Predict, then correct, over and over. In a state-space model, you can do exactly this with probability distributions.

## It's called something different depending on what you want to know

With the same model, the problem has a different name depending on which state you want, and which observations you use.

- **Filtering**: estimate the current state from the observations so far, $p(z_t \mid y_{1:t})$. You'd use this for real-time tracking.
- **Prediction**: estimate a future state from the observations so far, $p(z_{t+h} \mid y_{1:t})$.
- **Fixed-lag smoothing**: wait a little, then estimate the state $\ell$ steps ago, $p(z_{t-\ell} \mid y_{1:t})$.
- **Smoothing**: once all the observations are in, go back and estimate the past states again, $p(z_t \mid y_{1:T})$. You'd use this for analysis after the fact, or for learning a model.

```{figure} ../figures/fig8_2a_inference_types.png
:alt: Four rows of boxes showing which observations are used and which state is estimated. Filtering uses observations up to now, prediction looks ahead, fixed-lag smoothing looks slightly back, and smoothing uses all observations
:width: 95%
```

The shaded boxes are the observations you use, and the triangle marks the state you want. Smoothing also uses future observations, so on average it's at least as accurate as filtering. But you can't do it in real time.

## Predict and update

Suppose you already have the filtering distribution at time $t-1$, $p(z_{t-1} \mid y_{1:t-1})$. **Filtering alternates between two steps. The predict step moves the state forward with the dynamics model, and the update step applies Bayes' rule to the new observation.**

### The predict step

By the Markov property, $z_t$ is connected to the past only through $z_{t-1}$. So you integrate over $z_{t-1}$ to get the distribution one step ahead. This is called the **Chapman-Kolmogorov equation**.

$$
p(z_t \mid y_{1:t-1}) = \int p(z_t \mid z_{t-1})\, p(z_{t-1} \mid y_{1:t-1})\, dz_{t-1}
$$

It's the same calculation as moving the distribution of a Markov chain forward with a [transition matrix](../ch2/transition-matrix.md). The process noise adds uncertainty at this point.

### The update step

When a new observation $y_t$ arrives, use the predicted distribution as the prior and the observation model as the likelihood, and apply Bayes' rule.

$$
p(z_t \mid y_{1:t}) = \frac{p(y_t \mid z_t)\, p(z_t \mid y_{1:t-1})}{p(y_t \mid y_{1:t-1})}, \qquad
p(y_t \mid y_{1:t-1}) = \int p(y_t \mid z_t)\, p(z_t \mid y_{1:t-1})\, dz_t
$$

The denominator, $p(y_t \mid y_{1:t-1})$, tells you how expected this observation was. Multiply it over all the time steps and you get the marginal likelihood of the data, $p(y_{1:T}) = \prod_t p(y_t \mid y_{1:t-1})$, which you can use to choose the parameters of the model.

### An example in one dimension

Take a model where the state moves as $z_t = z_{t-1} + q_t$ and we observe $y_t = z_t + r_t$, with $Q = 0.5$ and $R = 0.8$. Say the last filtering distribution was $\mathcal{N}(0, 1)$, and the new observation is $y_t = 1.5$. The prediction widens to $\mathcal{N}(0, 1.5)$, and after the update we have $\mathcal{N}(0.978, 0.522)$.

```python
from scipy.stats import norm

def predict_update_1d(m, v, Q, R, y):
    """Predict and update for a 1D random walk model."""
    m_pred, v_pred = m, v + Q            # predict: the variance grows by Q
    K = v_pred / (v_pred + R)            # how much to trust the observation over the prediction
    return m_pred, v_pred, m_pred + K * (y - m_pred), (1 - K) * v_pred, K
```

```python
m_pred, v_pred, m_post, v_post, K = predict_update_1d(0.0, 1.0, 0.5, 0.8, 1.5)
print(v_pred, K, m_post, v_post)
```

```text
1.5 0.6522 0.9783 0.5217
```

```{figure} ../figures/fig8_2b_predict_update.png
:alt: Left, the prediction is wider than the previous belief. Right, the posterior lies between the prior and the likelihood and is narrower than both
:width: 90%
```

The new mean, 0.978, is between the prediction, 0, and the observation, 1.5. The new variance, 0.522, is smaller than both the variance of the prediction, 1.5, and that of the observation, 0.8. Put two pieces of information together, and you're surer than you'd be with either one alone. The Kalman filter does this same calculation in many dimensions.

## Can the future correct the past?

**Yes. When filtering is done, you can walk backward from the last time step and pass what you've learned from later observations back to earlier states.** Once you know $z_{t+1}$, $z_t$ is independent of all future observations. That gives you this backward recursion.

$$
p(z_t \mid y_{1:T}) = p(z_t \mid y_{1:t}) \int \frac{p(z_{t+1} \mid z_t)\, p(z_{t+1} \mid y_{1:T})}{p(z_{t+1} \mid y_{1:t})}\, dz_{t+1}
$$

On the right, $p(z_t \mid y_{1:t})$ and $p(z_{t+1} \mid y_{1:t})$ are things you already computed while filtering. So you filter once going forward, then smooth once going backward. For a linear-Gaussian model, this becomes the [Kalman smoother](kalman-smoother.md).

## You rarely get an exact answer

In general, you can't compute these integrals. **In practice, there are two main cases with an exact solution: HMMs with discrete states, and linear-Gaussian state-space models.** For everything else, you have to approximate, and there are two broad approaches.

| Approach | How it represents the filtering distribution | Methods | Where |
| --- | --- | --- | --- |
| Gaussian approximation | A mean and a covariance | Extended and unscented Kalman filters | [Section 8.5](nonlinear-filters.md) |
| Monte Carlo approximation | Weighted particles | Particle filter | [Section 3.3.1](../ch3/particle-filter.md) |

Gaussian approximations are fast and hold up well as the state gets more dimensions, but they can't represent a distribution with several peaks. A particle filter can represent any shape, but it needs a lot of particles. We'll put the two side by side when we track a satellite in [Section 8.6](orbit-determination.md). First, let's solve the case with an exact answer, using the [Kalman filter](kalman-filter.md).
