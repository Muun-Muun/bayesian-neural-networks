# 8.5.2 The Unscented Kalman Filter

The **unscented Kalman filter (UKF)** doesn't linearize anything. It picks a few points that represent the Gaussian, called sigma points, sends them through the nonlinear function as they are, and computes the mean and covariance again from where they land.

Suppose you want to know the shape of the land around you. You could measure the slope under your feet and assume it goes on like that. Or you could walk to a few spots nearby and check how high each one is. The second way gives you a better picture. Julier and Uhlmann introduced the method in 1997, and their starting point was this: **it's easier to approximate a probability distribution than to approximate a nonlinear function.**

:::{note}
There's no technical meaning behind the word "unscented." Uhlmann has said he got the name from a stick of unscented deodorant he saw on a colleague's desk.
:::

## Can a handful of points carry a distribution?

For an $n$-dimensional Gaussian $\mathcal{N}(\mu, \Sigma)$, take the mean, plus $2n$ more points, one on each side along the columns of a square root of the covariance matrix. These $2n+1$ points are the **sigma points**.

$$
\chi_0 = \mu, \qquad \chi_i = \mu + \left(\sqrt{(n+\lambda)\Sigma}\right)_i, \qquad \chi_{n+i} = \mu - \left(\sqrt{(n+\lambda)\Sigma}\right)_i, \quad i = 1, \dots, n
$$

Here $(\cdot)_i$ is the $i$-th column of the matrix square root, usually the Cholesky factor, and $\lambda = \alpha^2 (n + \kappa) - n$ sets how far the points spread out. Apply the function to each point, $\gamma_i = g(\chi_i)$, and compute the mean and covariance of the output.

$$
\hat{\mu} = \sum_{i=0}^{2n} w_i^{(m)} \gamma_i, \qquad \hat{\Sigma} = \sum_{i=0}^{2n} w_i^{(c)} (\gamma_i - \hat{\mu})(\gamma_i - \hat{\mu})^\top
$$

$$
w_0^{(m)} = \frac{\lambda}{n+\lambda}, \qquad w_0^{(c)} = \frac{\lambda}{n+\lambda} + (1 - \alpha^2 + \beta), \qquad w_i^{(m)} = w_i^{(c)} = \frac{1}{2(n+\lambda)}
$$

This is called the **unscented transform**. **The sigma points reproduce the mean and covariance of the input exactly, and because of that, the mean and covariance of the output are right up to the second-order terms of the Taylor expansion.** The EKF is only right up to first order, so its mean drifts off when the function bends. The unscented transform takes the bend into account. In this book, we use $\alpha = 1$, $\beta = 2$ (a good value for Gaussians), and $\kappa = 3 - n$, which gives $n + \lambda = 3$.

```python
def sigma_points(mu, Sigma, alpha=1.0, beta=2.0, kappa=None):
    """The 2n+1 sigma points, with weights for the mean and the covariance."""
    n = len(mu)
    kappa = 3.0 - n if kappa is None else kappa
    lam = alpha**2 * (n + kappa) - n
    L = np.linalg.cholesky((n + lam) * Sigma)
    pts = np.vstack([mu, mu + L.T, mu - L.T])        # spread out along the columns of L
    wm = np.full(2 * n + 1, 1 / (2 * (n + lam))); wc = wm.copy()
    wm[0] = lam / (n + lam); wc[0] = wm[0] + (1 - alpha**2 + beta)
    return pts, wm, wc


def unscented_transform(mu, Sigma, g, **kw):
    """Move the sigma points through g and match the mean and covariance of the output."""
    pts, wm, wc = sigma_points(mu, Sigma, **kw)
    Y = np.array([g(p) for p in pts])
    m = wm @ Y
    d = Y - m
    return m, (wc[:, None] * d).T @ d, pts, Y
```

### From polar to Cartesian coordinates

Say you want to convert a radar measurement to Cartesian coordinates. The distance $r \sim \mathcal{N}(1, 0.02^2)$ is precise, but the bearing $\theta \sim \mathcal{N}(\pi/2, 0.35^2)$ isn't. In Cartesian coordinates, $(r\cos\theta, r\sin\theta)$, the distribution is bent like a banana.

```python
m = np.array([1.0, np.pi / 2]); S = np.diag([0.02**2, 0.35**2])
polar_to_xy = lambda p: np.array([p[0] * np.cos(p[1]), p[0] * np.sin(p[1])])

rng = np.random.default_rng(0)
P = rng.multivariate_normal(m, S, 5000)
mc_mean = np.array([polar_to_xy(p) for p in P]).mean(axis=0)            # Monte Carlo (reference)
lin_mean = polar_to_xy(m)                                               # linearization (EKF)
ut_mean, ut_cov, _, _ = unscented_transform(m, S, polar_to_xy)          # unscented transform (UKF)
print(mc_mean[1], lin_mean[1], ut_mean[1])
```

```text
0.9399 1.0000 0.9406
```

```{figure} ../figures/fig8_5_2a_unscented_transform.png
:alt: A banana-shaped cloud of samples in three panels. The linearized ellipse is flat and its mean sits on the outer edge. The unscented transform's ellipse and mean nearly match Monte Carlo
:width: 100%
```

According to Monte Carlo, the actual mean of $p_2$ is 0.940. Linearization simply puts the mean at $g(\mu)$, so it says 1.000, which is out on the outer edge of the banana. Its covariance only spreads sideways and is almost 0 wide in the $p_2$ direction, so it misses the part that curves down. With just 5 points, the unscented transform gets a mean of 0.941, and its covariance ellipse is almost the same as Monte Carlo's.

## One step of the UKF

The UKF uses the unscented transform for every integral in [Section 8.5](nonlinear-filters.md). In the predict step, it moves the sigma points of $\mathcal{N}(\mu_{t-1}, \Sigma_{t-1})$ through $f$. In the update step, it moves the sigma points of the predicted distribution through $h$, and gets the mean of the observation $\hat{y}_t$, its covariance $S_t$, and the cross-covariance $C_t$.

$$
C_t = \sum_{i=0}^{2n} w_i^{(c)} (\chi_i - \mu_{t \mid t-1})(\gamma_i - \hat{y}_t)^\top, \qquad K_t = C_t S_t^{-1}
$$

A big advantage is that you never compute a Jacobian. All you need is the value of the function, so it works right away with models that are hard to differentiate, such as a simulator. The cost is about $2n+1$ calls to the function, which is similar to the EKF.

```python
def ukf_step(mu, Sigma, y, f, Q, h, R, **kw):
    """One step of the unscented Kalman filter: the unscented transform does both predict and update."""
    mu_p, Sig_p, _, _ = unscented_transform(mu, Sigma, f, **kw)
    Sig_p = Sig_p + Q
    pts, wm, wc = sigma_points(mu_p, Sig_p, **kw)
    Y = np.array([h(p) for p in pts])
    y_hat = wm @ Y
    dY, dZ = Y - y_hat, pts - mu_p
    S = (wc[:, None] * dY).T @ dY + R
    C = (wc[:, None] * dZ).T @ dY                    # cross-covariance of state and observation
    K = C @ np.linalg.inv(S)
    return mu_p + K @ (y - y_hat), Sig_p - K @ S @ K.T
```

## EKF against UKF

Let's give the radar tracking problem from [Section 8.5.1](extended-kalman-filter.md) to the UKF, with the same data and the same starting points.

```python
results_ukf = []
for seed in range(100):
    rng = np.random.default_rng(seed)
    zs_r, ys_r = simulate_radar(rng)
    mu0 = rng.multivariate_normal(np.array([-30., 20., 1.0, -0.3]), S0)
    M, C = run_filter(ys_r, ukf_step, mu0, S0, f=lambda z: F @ z, Q=Q, h=h_radar, R=R_radar)
    e = M - zs_r
    nees = np.mean([ei[:2] @ np.linalg.solve(Ci[:2, :2], ei[:2]) for ei, Ci in zip(e, C)])
    results_ukf.append((np.sqrt(np.mean(np.sum(e[:, :2]**2, 1))), nees))
results_ukf = np.array(results_ukf)
print(np.median(results_ukf, axis=0), (results_ukf[:, 1] > 10).sum())
```

```text
[0.6440 1.8975] 2
```

| Method | Median position error | Median NEES (target 2) | Runs with average NEES above 10 (of 100) |
| --- | --- | --- | --- |
| EKF | 0.660 | 2.03 | 6 |
| UKF | 0.644 | 1.90 | 2 |

**When the filters work, which is most of the time, they're about equally accurate. The difference is in how often they diverge early on, when the uncertainty is large.** Of the 6 runs where the EKF diverged, the UKF diverged in just 1. It isn't perfect, though. There was also 1 run where the EKF held on and the UKF diverged. If the uncertainty is so large that a few sigma points can't capture how the distribution bends, you've reached the limit of the Gaussian assumption itself.

:::{note}
Source: S. J. Julier and J. K. Uhlmann, "A New Extension of the Kalman Filter to Nonlinear Systems," *Proc. SPIE 3068, Signal Processing, Sensor Fusion, and Target Recognition VI*, 1997. The weights with $\alpha, \beta, \kappa$ follow E. A. Wan and R. van der Merwe, "The Unscented Kalman Filter for Nonlinear Estimation," *IEEE AS-SPCC*, 2000.
:::

In the radar example, the dynamics were linear. For our last problem, everything is nonlinear, and the measurements keep cutting out. It's time to [track a satellite](orbit-determination.md).
