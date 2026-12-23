# 8.3 The Kalman Filter

The **Kalman filter** computes the filtering distribution $p(z_t \mid y_{1:t})$ of a linear-Gaussian state-space model exactly.

Your phone's map uses the same idea. It has a guess of where you are, based on how fast you were walking, and it gets a noisy GPS signal. The dot on the screen goes somewhere between the two, closer to whichever is more reliable at the moment. In a linear-Gaussian model, the filtering distribution is always Gaussian, so all you have to keep track of is a mean $\mu_t$ and a covariance $\Sigma_t$. In the [last section](filtering-and-smoothing.md), a single number $K$ decided where to put the new mean, between the prediction and the observation. The Kalman filter does the same with vectors and matrices. Rudolf Kálmán published it in 1960, and it was soon used to estimate trajectories in the Apollo program.

In this section, $\mu_t, \Sigma_t$ are the mean and covariance given the observations up to time $t$, and $\mu_{t \mid t-1}, \Sigma_{t \mid t-1}$ are the predicted ones, given the observations up to $t-1$.

## The predict step: push a Gaussian through a matrix

If $z_{t-1} \sim \mathcal{N}(\mu_{t-1}, \Sigma_{t-1})$ and $z_t = F z_{t-1} + q_t$, then $z_t$ is a linear transformation of a Gaussian plus independent Gaussian noise, so it's Gaussian as well. Multiply the mean by $F$. Multiply the covariance by $F$ on both sides, and add the process noise $Q$.

$$
\mu_{t \mid t-1} = F \mu_{t-1}, \qquad \Sigma_{t \mid t-1} = F \Sigma_{t-1} F^\top + Q
$$

## The update step: how do you mix the prediction and the observation?

First, write down the joint distribution of $z_t$ and $y_t$. Since $y_t = H z_t + r_t$, the two are jointly Gaussian.

$$
\begin{pmatrix} z_t \\ y_t \end{pmatrix} \Big|\, y_{1:t-1} \sim \mathcal{N}\left( \begin{pmatrix} \mu_{t \mid t-1} \\ H \mu_{t \mid t-1} \end{pmatrix}, \begin{pmatrix} \Sigma_{t \mid t-1} & \Sigma_{t \mid t-1} H^\top \\ H \Sigma_{t \mid t-1} & S_t \end{pmatrix} \right), \qquad S_t = H \Sigma_{t \mid t-1} H^\top + R
$$

The formula for conditioning a Gaussian then gives you the distribution of $z_t$ after you've seen $y_t$.

$$
K_t = \Sigma_{t \mid t-1} H^\top S_t^{-1}
$$

$$
\mu_t = \mu_{t \mid t-1} + K_t (y_t - H \mu_{t \mid t-1}), \qquad \Sigma_t = (I - K_t H)\, \Sigma_{t \mid t-1}
$$

$K_t$ is the **Kalman gain**. The difference between the observation and what you expected to see, $e_t = y_t - H \mu_{t \mid t-1}$, is the **innovation**, and its covariance $S_t$ is the **innovation covariance**. **When the prediction is much less certain than the observation, the gain is close to 1, and you follow the observation. When the observation is the less certain one, the gain is close to 0, and you stay with your prediction.** In the one-dimensional example, we had $K = v_{\text{pred}} / (v_{\text{pred}} + R)$, and that's this same formula.

:::{note}
Because of rounding errors, the update $\Sigma_t = (I - K_t H)\Sigma_{t \mid t-1}$ can give you a covariance that's no longer symmetric or positive definite. In practice, people often use the Joseph form, $(I - K_t H)\Sigma_{t \mid t-1}(I - K_t H)^\top + K_t R K_t^\top$, or a square-root filter, which updates the Cholesky factor of the covariance.
:::

```python
def kf_predict(mu, Sigma, F, Q):
    """Predict step: mean and covariance of p(z_t | y_{1:t-1})."""
    return F @ mu, F @ Sigma @ F.T + Q


def kf_update(mu_pred, Sigma_pred, y, H, R):
    """Update step: pull the prediction toward the observation with the Kalman gain."""
    y_hat = H @ mu_pred
    S = H @ Sigma_pred @ H.T + R                     # innovation covariance
    K = Sigma_pred @ H.T @ np.linalg.inv(S)          # Kalman gain
    e = y - y_hat                                    # innovation
    mu = mu_pred + K @ e
    Sigma = (np.eye(len(mu)) - K @ H) @ Sigma_pred
    loglik = -0.5 * (e @ np.linalg.solve(S, e) + np.linalg.slogdet(2 * np.pi * S)[1])
    return mu, Sigma, loglik


def kalman_filter(ys, F, Q, H, R, mu0, Sigma0):
    """Run the Kalman filter over all the observations. Returns the filtering distributions and the log likelihood."""
    mu, Sigma = mu0, Sigma0
    out = {'mu_pred': [], 'Sigma_pred': [], 'mu': [], 'Sigma': []}
    ll = 0.0
    for y in ys:
        mu_p, Sig_p = kf_predict(mu, Sigma, F, Q)
        mu, Sigma, l = kf_update(mu_p, Sig_p, y, H, R)
        ll += l
        for k, v in zip(out, (mu_p, Sig_p, mu, Sigma)):
            out[k].append(v)
    out = {k: np.array(v) for k, v in out.items()}
    out['loglik'] = ll
    return out
```

## Tracking an object

Let's run it on the constant velocity data from [Section 8.1](state-space-models.md). The initial distribution is $\mathcal{N}(z_0, I)$.

```python
mu0, Sigma0 = np.array([0., 0., 1., 0.]), np.eye(4)
kf = kalman_filter(ys, F, Q, H, R, mu0, Sigma0)

rmse = lambda est: np.sqrt(np.mean(np.sum((est[:, :2] - zs[:, :2])**2, axis=1)))
print(rmse(ys), rmse(kf['mu']), kf['loglik'])
```

```text
1.4904 1.1651 -109.10
```

```{figure} ../figures/fig8_3a_kalman_tracking.png
:alt: The Kalman filter estimate follows the true path closely, with green circles marking 95 percent regions of nearly constant size
:width: 60%
```

The position error drops from 1.49, using the observations alone, to 1.17. The green circles are 95% regions of the filtering distribution, and after the first few steps, their size hardly changes. In a linear-Gaussian model with constant matrices, $\Sigma_t$ and $K_t$ don't depend on the observations at all, only on $F$, $Q$, $H$, and $R$, and here they settle down to fixed values, called the steady state. So you can compute the covariance and the gain in advance and update only the mean. That's a **steady-state Kalman filter**, and it's used a lot.

## How do you choose the noise levels?

In a real problem, you often don't know the process noise $q$ or the observation noise $r$. **The innovation $e_t$ follows $\mathcal{N}(0, S_t)$ under the predictive distribution. Add up the log probabilities of the innovations, and you get the log marginal likelihood of the data. Then pick the noise levels that make it largest.**

$$
\log p(y_{1:T}) = \sum_{t=1}^{T} \log \mathcal{N}(y_t \mid H \mu_{t \mid t-1}, S_t)
$$

That's `loglik` in the code. It's the same idea as choosing the hyperparameters of a Gaussian process with the [marginal likelihood](../ch4/marginal-likelihood.md). Let's try a few values of the process noise.

```python
for q in [0.001, 0.1, 10.0]:
    F_q, Q_q, _, _ = cv_model(q=q)
    kf_q = kalman_filter(ys, F_q, Q_q, H, R, mu0, Sigma0)
    print(q, rmse(kf_q['mu']), kf_q['loglik'])
```

```text
0.001 2.3025 -165.03
0.1   1.1651 -109.10
10.0  1.4131 -140.62
```

```{figure} ../figures/fig8_3b_noise_ratio.png
:alt: With q too small, the estimate lags behind when the path turns. With the true q it follows well. With q too large it chases the noise
:width: 100%
```

**Set $q$ too small, and the filter trusts the dynamics too much, so it falls behind when the object turns. Set it too large, and it follows the noise in the observations.** At $q = 0.1$, the value that generated the data, the log likelihood is the highest and the error is the smallest. If you want to learn whole noise matrices, or even $F$ and $H$, you can maximize this log likelihood with gradient methods, or use the EM algorithm with the smoother from the next section as the E-step.

:::{note}
Source: R. E. Kalman, "A New Approach to Linear Filtering and Prediction Problems," *Journal of Basic Engineering*, 82(1), 35–45, 1960.
:::

The Kalman filter only uses observations up to time $t$. If you already have all the data, you can use the later observations too, and do better. That's the [Kalman smoother](kalman-smoother.md).
