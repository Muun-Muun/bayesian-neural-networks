# 8.5.1 The Extended Kalman Filter

The **extended Kalman filter (EKF)** linearizes the nonlinear functions $f$ and $h$ around the current mean, with a first-order Taylor expansion, and then runs a Kalman filter on the linear model.

The Earth is round, but when you walk to the corner shop, you can pretend it's flat and nothing goes wrong. The EKF works on the same principle. If the uncertainty is small, the state stays near the mean, and over such a small range, any smooth function looks like a straight line. The Kalman filter that flew on Apollo was an EKF.

## Linearizing with the Jacobian

Expand $f$ to first order around the previous mean $\mu_{t-1}$, and $h$ around the predicted mean $\mu_{t \mid t-1}$.

$$
f(z) \approx f(\mu_{t-1}) + F_t (z - \mu_{t-1}), \qquad F_t = \frac{\partial f}{\partial z}\Big|_{\mu_{t-1}}
$$

$$
h(z) \approx h(\mu_{t \mid t-1}) + H_t (z - \mu_{t \mid t-1}), \qquad H_t = \frac{\partial h}{\partial z}\Big|_{\mu_{t \mid t-1}}
$$

**And that's the whole EKF: send the mean through the nonlinear function itself, and transform the covariance with the Jacobians $F_t$ and $H_t$.** Put the linearized functions into the equations of [Section 8.5](nonlinear-filters.md), and you get

$$
\mu_{t \mid t-1} = f(\mu_{t-1}), \qquad \Sigma_{t \mid t-1} = F_t \Sigma_{t-1} F_t^\top + Q
$$

$$
K_t = \Sigma_{t \mid t-1} H_t^\top (H_t \Sigma_{t \mid t-1} H_t^\top + R)^{-1}, \qquad
\mu_t = \mu_{t \mid t-1} + K_t (y_t - h(\mu_{t \mid t-1})), \qquad
\Sigma_t = (I - K_t H_t) \Sigma_{t \mid t-1}
$$

Compared with the Kalman filter, the only change is that $F$ and $H$ are now Jacobians you compute again at every step.

```python
def ekf_step(mu, Sigma, y, f, jac_f, Q, h, jac_h, R):
    """One step of the extended Kalman filter: linearize f and h at the current mean."""
    Fz = jac_f(mu)
    mu_p = f(mu)
    Sig_p = Fz @ Sigma @ Fz.T + Q
    Hz = jac_h(mu_p)
    e = y - h(mu_p)
    S = Hz @ Sig_p @ Hz.T + R
    K = Sig_p @ Hz.T @ np.linalg.inv(S)
    return mu_p + K @ e, (np.eye(len(mu)) - K @ Hz) @ Sig_p
```

## Tracking with a radar

A radar at the origin measures the distance and the bearing of an object. The object moves with the constant velocity model from [Section 8.1](state-space-models.md), with $q = 0.01$. So the dynamics are linear, and only the observation is nonlinear.

$$
h(z) = \begin{pmatrix} \sqrt{p_1^2 + p_2^2} \\ \operatorname{atan2}(p_2, p_1) \end{pmatrix}, \qquad
H_t = \begin{pmatrix} p_1/\rho & p_2/\rho & 0 & 0 \\ -p_2/\rho^2 & p_1/\rho^2 & 0 & 0 \end{pmatrix}, \quad \rho = \sqrt{p_1^2 + p_2^2}
$$

The noise has a standard deviation of 0.5 for the distance and 2° for the angle. The object starts at $(-30, 20)$. We give the filter a wrong starting point on purpose. Its initial mean is drawn from a Gaussian with a standard deviation of 5 for the position and 0.5 for the velocity.

```python
F, Q, _, _ = cv_model(dt=1.0, q=0.01)
R_radar = np.diag([0.5**2, np.deg2rad(2.0)**2])

def h_radar(z):
    return np.array([np.hypot(z[0], z[1]), np.arctan2(z[1], z[0])])

def jac_h_radar(z):
    r2 = z[0]**2 + z[1]**2; r = np.sqrt(r2)
    return np.array([[z[0] / r, z[1] / r, 0, 0], [-z[1] / r2, z[0] / r2, 0, 0]])

def simulate_radar(rng, T=60):
    z = np.array([-30., 20., 1.0, -0.3]); zs, ys = [], []
    for _ in range(T):
        z = F @ z + rng.multivariate_normal(np.zeros(4), Q)
        zs.append(z); ys.append(h_radar(z) + rng.multivariate_normal(np.zeros(2), R_radar))
    return np.array(zs), np.array(ys)

def run_filter(ys, step, mu0, S0, **kw):
    mu, S = mu0, S0; means, covs = [], []
    for y in ys:
        mu, S = step(mu, S, y, **kw); means.append(mu); covs.append(S)
    return np.array(means), np.array(covs)
```

```python
S0 = np.diag([25., 25., 0.25, 0.25])
results = []
for seed in range(100):
    rng = np.random.default_rng(seed)
    zs_r, ys_r = simulate_radar(rng)
    mu0 = rng.multivariate_normal(np.array([-30., 20., 1.0, -0.3]), S0)
    M, C = run_filter(ys_r, ekf_step, mu0, S0, f=lambda z: F @ z, jac_f=lambda z: F,
                      Q=Q, h=h_radar, jac_h=jac_h_radar, R=R_radar)
    e = M - zs_r
    nees = np.mean([ei[:2] @ np.linalg.solve(Ci[:2, :2], ei[:2]) for ei, Ci in zip(e, C)])
    results.append((np.sqrt(np.mean(np.sum(e[:, :2]**2, 1))), nees))
results = np.array(results)
print(np.median(results, axis=0), (results[:, 1] > 10).sum())
```

```text
[0.6602 2.0304] 6
```

```{figure} ../figures/fig8_5_1a_ekf_radar.png
:alt: Left, a typical run where the EKF follows the path. Right, a run where the EKF estimate shoots away from the track soon after the start while the UKF stays on it
:width: 95%
```

Most of the time, the EKF does well, as in the left panel. Over 100 runs, the median position error is 0.66. The second number is the average **normalized estimation error squared (NEES)**, which checks whether the filter's uncertainty matches its actual error.

$$
\text{NEES}_t = (z_t - \mu_t)^\top \Sigma_t^{-1} (z_t - \mu_t)
$$

If the filter's covariance is right, NEES follows a chi-squared distribution with as many degrees of freedom as the state has dimensions, so its average should equal that number. We only looked at the two dimensions of the position, so the target is 2, and the median, 2.03, is right on it.

## When does the EKF fail?

In 6 of the 100 runs, though, the average NEES was above 10. The right panel shows one of them. Right after the start, the EKF's estimate leaves the path and never comes back. **The EKF only looks at the slope at one point, the mean. If the uncertainty is large, and the function bends a lot over the range where the state could be, it gets both the mean and the covariance wrong.** Here, the starting position has a standard deviation of 5. Even at a distance of 36, that's a fairly wide range of angles. Treating $\operatorname{atan2}$ as a straight line over that range causes an error, and a wrong Jacobian makes the next linearization wrong too.

What makes it worse is that the EKF is confident while it's wrong. Linearization ignores the extra uncertainty that comes from the nonlinearity, so the covariance tends to come out smaller than the actual error. With a small covariance, the Kalman gain is small, and the filter doesn't listen to new observations. So once it's off track, it has a hard time getting back.

:::{note}
In practice, people make the process noise $Q$ larger on purpose, or use an iterated EKF, which repeats the update several times and moves the linearization point to the new mean each time. If you don't feel like deriving Jacobians by hand, use automatic differentiation.
:::

What if, instead of taking the slope at one point, you just put several points into the function? That's where the [unscented Kalman filter](unscented-kalman-filter.md) begins.
