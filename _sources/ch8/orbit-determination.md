# 8.6 Example: Orbit Determination

**Orbit determination** means estimating the position and velocity of a satellite from measurements, made by ground stations or by the satellite itself.

Imagine a runner on a long circular track at night. You're standing at one spot with a flashlight, and you only see them for a few seconds each time they pass. In between, you have to work out where they are from how fast they were going. A satellite is like that runner. It obeys a law we know very well, gravity, but if you get its starting position even slightly wrong, you'll be off by tens of kilometers after one orbit. So on a space mission, every time a ground station is in contact, it measures the distance and how fast the distance is changing, and the orbit is corrected again. In this section, we'll try the EKF, the UKF, and the particle filter from [Section 3.3.1](../ch3/particle-filter.md) on this problem.

:::{note}
Real orbit determination works in three dimensions, and includes the flattening of the Earth, air drag, the pressure of sunlight, and more. We want to see how the filters behave, so we simplify it to a two-body problem in the plane of the equator.
:::

## Setting up the problem

### Dynamics: two-body motion

The state is the position and velocity in a frame centered on the Earth, $z = (x, y, v_x, v_y)$, and the only force on the satellite is the Earth's gravity.

$$
\ddot{\mathbf{r}} = -\frac{\mu_\oplus}{\lVert \mathbf{r} \rVert^3} \mathbf{r}, \qquad \mu_\oplus = 398600.4418 \ \text{km}^3/\text{s}^2
$$

We integrate this equation numerically, 20 seconds at a time, with the fourth-order Runge-Kutta method (RK4), and use that as our dynamics function $f$. For the small forces we've left out, we add a random acceleration with strength $q = 10^{-12} \ \text{km}^2/\text{s}^3$.

```python
MU, RE, WE = 398600.4418, 6378.137, 7.2921159e-5     # km^3/s^2, km, rad/s
STATIONS = np.deg2rad([0.0, 120.0, 240.0])           # longitudes of the ground stations (2D, on the equator)

def accel(r):
    """Two-body motion: r'' = -mu r / |r|^3 (the last axis of r is (x, y))."""
    n = np.linalg.norm(r, axis=-1, keepdims=True)
    return -MU * r / n**3

def deriv(z):
    return np.concatenate([z[..., 2:], accel(z[..., :2])], axis=-1)

def rk4(z, dt):
    """Integrate the state (x, y, vx, vy) over dt seconds with fourth-order Runge-Kutta. Handles many states at once."""
    k1 = deriv(z); k2 = deriv(z + dt / 2 * k1); k3 = deriv(z + dt / 2 * k2); k4 = deriv(z + dt * k3)
    return z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

def process_cov(dt, q):
    """Covariance from integrating continuous white acceleration noise (strength q) over dt."""
    Q = np.zeros((4, 4))
    for i in range(2):
        Q[np.ix_([i, i + 2], [i, i + 2])] = q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    return Q
```

### Observations: range and range rate

There are three ground stations on the equator, at longitudes of 0°, 120°, and 240°, and they turn with the Earth. When the satellite is more than 10° above a station's horizon, that station measures its distance $\rho$ (the range) and how fast the distance is changing, $\dot{\rho}$ (the range rate). If $\mathbf{r}_s, \mathbf{v}_s$ are the position and velocity of the station, the observation model is

$$
\rho = \lVert \mathbf{r} - \mathbf{r}_s \rVert, \qquad \dot{\rho} = \frac{(\mathbf{r} - \mathbf{r}_s) \cdot (\mathbf{v} - \mathbf{v}_s)}{\rho}
$$

The measurement noise is 100 m for the range and 1 m/s for the range rate.

```python
def station_state(t, lon):
    th = lon + WE * t
    return RE * np.array([np.cos(th), np.sin(th)]), RE * WE * np.array([-np.sin(th), np.cos(th)])

def visible(z, t, lon, min_elev_deg=10.0):
    rs, _ = station_state(t, lon)
    d = z[:2] - rs
    sin_el = d @ (rs / RE) / np.linalg.norm(d)
    return sin_el > np.sin(np.deg2rad(min_elev_deg))

def measure(z, t, lon):
    """Range and range rate seen from a ground station. z has shape (..., 4)."""
    rs, vs = station_state(t, lon)
    d, dv = z[..., :2] - rs, z[..., 2:] - vs
    rho = np.linalg.norm(d, axis=-1)
    return np.stack([rho, np.sum(d * dv, axis=-1) / rho], axis=-1)

def simulate_orbit(z0, dt, T, q, R, rng):
    """Simulate the true orbit and the list of observations from the stations that can see the satellite."""
    Q = process_cov(dt, q); z = z0.copy(); zs, obs = [], []
    for k in range(1, T + 1):
        z = rk4(z, dt) + rng.multivariate_normal(np.zeros(4), Q)
        t = k * dt
        ob = [(lon, measure(z, t, lon) + rng.multivariate_normal(np.zeros(2), R))
              for lon in STATIONS if visible(z, t, lon)]
        zs.append(z); obs.append(ob)
    return np.array(zs), obs
```

The satellite is on an elliptical orbit with a semi-major axis of 7,500 km and an eccentricity of 0.05. One orbit takes about 108 minutes, and we simulate two of them, which is 646 steps.

```python
a, e = 7500.0, 0.05
rp = a * (1 - e); vp = np.sqrt(MU * (1 + e) / rp)
z0 = np.array([rp, 0.0, 0.0, vp])                    # start at perigee
period = 2 * np.pi * np.sqrt(a**3 / MU)
dt, q = 20.0, 1e-12
T = int(2 * period / dt)
R_os = np.diag([0.1**2, 0.001**2])                   # 100 m, 1 m/s

rng = np.random.default_rng(0)
zs_o, obs = simulate_orbit(z0, dt, T, q, R_os, rng)
print(period / 60, T, sum(1 for o in obs if o))
```

```text
107.73 646 246
```

```{figure} ../figures/fig8_6a_orbit_geometry.png
:alt: The orbit around the Earth with three ground stations. Only parts of the orbit are green, where a station is tracking the satellite
:width: 60%
```

The green parts are where a ground station could see the satellite. (The stations are drawn where they were at the start.) Only 246 of the 646 steps, 38%, have a measurement. **While there are no measurements, the filter has to predict with the dynamics model alone, so the uncertainty grows. When the next station picks up the satellite, it shrinks again.**

## Building the three filters

### EKF: linearize with the state transition matrix

The EKF needs the Jacobian of $f$, and here $f$ is an RK4 integration, which is awkward to differentiate by hand. In orbital mechanics, you integrate the **state transition matrix (STM)**, $\Phi = \partial z(t + \Delta) / \partial z(t)$, along with the state. It follows the differential equation below, starting from $\Phi(t) = I$.

$$
\dot{\Phi} = A(z)\, \Phi, \qquad A(z) = \begin{pmatrix} 0 & I \\ G(\mathbf{r}) & 0 \end{pmatrix}, \qquad G(\mathbf{r}) = \mu_\oplus \left( \frac{3 \mathbf{r}\mathbf{r}^\top}{\lVert \mathbf{r} \rVert^5} - \frac{I}{\lVert \mathbf{r} \rVert^3} \right)
$$

$G$ is the gravity gradient matrix, the derivative of the gravitational acceleration with respect to position. If several stations have measurements at the same time, we update with them one after another.

```python
def jac_accel(r):
    """Derivative of the acceleration with respect to position (gravity gradient matrix)."""
    n = np.linalg.norm(r)
    return MU * (3 * np.outer(r, r) / n**5 - np.eye(2) / n**3)

def propagate_stm(z, dt, n_sub=4):
    """Integrate the state together with the state transition matrix Phi = dz(t+dt)/dz(t), the Jacobian for the EKF."""
    Phi = np.eye(4); h = dt / n_sub
    def d(z, P):
        A = np.zeros((4, 4)); A[:2, 2:] = np.eye(2); A[2:, :2] = jac_accel(z[:2])
        return deriv(z), A @ P
    for _ in range(n_sub):
        k1 = d(z, Phi); k2 = d(z + h/2*k1[0], Phi + h/2*k1[1])
        k3 = d(z + h/2*k2[0], Phi + h/2*k2[1]); k4 = d(z + h*k3[0], Phi + h*k3[1])
        z = z + h/6*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0]); Phi = Phi + h/6*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
    return z, Phi

def jac_measure(z, t, lon):
    rs, vs = station_state(t, lon)
    d, dv = z[:2] - rs, z[2:] - vs
    rho = np.linalg.norm(d); rdot = d @ dv / rho
    Hm = np.zeros((2, 4))
    Hm[0, :2] = d / rho
    Hm[1, :2] = dv / rho - rdot * d / rho**2; Hm[1, 2:] = d / rho
    return Hm

def ekf_orbit(obs, mu0, S0, dt, q, R):
    Q = process_cov(dt, q); mu, S = mu0.copy(), S0.copy(); M, C = [], []
    for k, ob in enumerate(obs, start=1):
        mu, Phi = propagate_stm(mu, dt)
        S = Phi @ S @ Phi.T + Q
        for lon, y in ob:                                # update with each visible station in turn
            Hm = jac_measure(mu, k * dt, lon)
            Sy = Hm @ S @ Hm.T + R
            Kg = S @ Hm.T @ np.linalg.inv(Sy)
            mu = mu + Kg @ (y - measure(mu, k * dt, lon)); S = (np.eye(4) - Kg @ Hm) @ S
        M.append(mu); C.append(S)
    return np.array(M), np.array(C)
```

### UKF: just integrate the sigma points

The UKF doesn't need the STM. It simply integrates its 9 sigma points with RK4. We wrote `rk4` so that it takes many states at once, so the code is short.

```python
def ukf_orbit(obs, mu0, S0, dt, q, R, alpha=1.0):
    Q = process_cov(dt, q); mu, S = mu0.copy(), S0.copy(); M, C = [], []
    for k, ob in enumerate(obs, start=1):
        pts, wm, wc = sigma_points(mu, S, alpha=alpha)
        P = rk4(pts, dt); mu = wm @ P; d = P - mu; S = (wc[:, None] * d).T @ d + Q
        for lon, y in ob:
            pts, wm, wc = sigma_points(mu, S, alpha=alpha)
            Y = measure(pts, k * dt, lon); yh = wm @ Y
            dY, dZ = Y - yh, pts - mu
            Sy = (wc[:, None] * dY).T @ dY + R; Cz = (wc[:, None] * dZ).T @ dY
            Kg = Cz @ np.linalg.inv(Sy)
            mu = mu + Kg @ (y - yh); S = S - Kg @ Sy @ Kg.T
        M.append(mu); C.append(S)
    return np.array(M), np.array(C)
```

### Particle filter: the bootstrap filter

This is the bootstrap filter from [Section 3.3.1](../ch3/particle-filter.md). Move the particles with the dynamics, weight them by the likelihood of the measurement, and do systematic [resampling](../ch3/resampling.md) at every step with a measurement. We also record the effective sample size (ESS), to see how unevenly the weight is spread.

```python
def pf_orbit(obs, mu0, S0, dt, q, R, N, rng):
    """Bootstrap particle filter (Section 3.3.1): move with the dynamics, weight by the likelihood, resample."""
    Q = process_cov(dt, q); Rinv = np.linalg.inv(R)
    X = rng.multivariate_normal(mu0, S0, size=N); M, C, ESS = [], [], []
    for k, ob in enumerate(obs, start=1):
        X = rk4(X, dt) + rng.multivariate_normal(np.zeros(4), Q, size=N)
        logw = np.zeros(N)
        for lon, y in ob:
            e = y - measure(X, k * dt, lon)
            logw += -0.5 * np.einsum('ni,ij,nj->n', e, Rinv, e)
        w = np.exp(logw - logw.max()); w /= w.sum()
        ESS.append(1 / np.sum(w**2))
        m = w @ X; d = X - m; M.append(m); C.append((w[:, None] * d).T @ d)
        if ob:                                           # systematic resampling
            u = (rng.random() + np.arange(N)) / N
            X = X[np.minimum(np.searchsorted(np.cumsum(w), u), N - 1)]
    return np.array(M), np.array(C), np.array(ESS)
```

## Which one does best?

The initial distribution has a standard deviation of 5 km for the position and 5 m/s for the velocity, and we draw the filter's starting mean from it, so it's wrong on purpose. The particle filter gets 5,000 particles.

```python
S0 = np.diag([5.0**2, 5.0**2, 0.005**2, 0.005**2])
mu0 = rng.multivariate_normal(z0, S0)

M_ekf, C_ekf = ekf_orbit(obs, mu0, S0, dt, q, R_os)
M_ukf, C_ukf = ukf_orbit(obs, mu0, S0, dt, q, R_os)
M_pf, C_pf, ess = pf_orbit(obs, mu0, S0, dt, q, R_os, 5000, np.random.default_rng(1))

for name, M in [('EKF', M_ekf), ('UKF', M_ukf), ('PF', M_pf)]:
    pos_err = np.linalg.norm(M[:, :2] - zs_o[:, :2], axis=1)
    print(name, np.sqrt(np.mean(pos_err[T // 2:]**2)))     # position RMSE over the second orbit (km)
print(ess[0])
```

```text
EKF 0.0967
UKF 0.0965
PF  52.18
1.26
```

```{figure} ../figures/fig8_6b_orbit_errors.png
:alt: Position error over time on a log scale. Left, with a small initial error the EKF and UKF overlap at a low error while the particle filter keeps drifting. Right, with a large initial error the UKF converges quickly and the EKF takes much longer
:width: 95%
```

The left panel shows the position error in this run on a log scale, and the gray bars at the bottom mark when there were measurements. We also repeated the experiment 30 times for each size of initial error. The position RMSE is over the second orbit only. NEES is for the whole four-dimensional state, so its target is 4.

| Initial error | Method | Median position RMSE | Runs with RMSE above 1 km | Median of the largest error | Median NEES (target 4) |
| --- | --- | --- | --- | --- | --- |
| 5 km, 5 m/s | EKF | 93 m | 0 / 30 | 6.4 km | 4.2 |
| 5 km, 5 m/s | UKF | 93 m | 0 / 30 | 6.5 km | 4.1 |
| 5 km, 5 m/s | Particle filter (5,000) | 62.7 km | 30 / 30 | 91 km | Very large |
| 100 km, 100 m/s | EKF | 229 m | 11 / 30 | 264 km | 2,348 |
| 100 km, 100 m/s | UKF | 94 m | 0 / 30 | 24.9 km | 4.3 |

### With a small initial error

**With an initial error of about 5 km, the EKF and the UKF are almost the same. On the second orbit, both have a position error of 93 m, less than the 100 m noise of a single range measurement.** Their NEES is close to the target of 4, so you can take their uncertainty at face value. In the figure, the error grows during every gap in the measurements, then drops sharply at the next one. After the first few passes, it grows less in each gap. The better the filter knows the velocity, the better it can predict.

### With a large initial error

Raise the initial error to 100 km, and the difference shows. In the right panel, **the EKF linearizes around the wrong point during the first pass, and its covariance becomes far smaller than its actual error. After that, it doesn't listen to new measurements. Its error grows to hundreds of kilometers and more, and it takes more than a full orbit to catch up.** In 11 of the 30 runs, its position error was still above 1 km on the second orbit. Its median NEES was 2,348, so its squared error was hundreds of times what its own covariance claimed. This is the EKF we saw in [Section 8.5.1](extended-kalman-filter.md), confident while it's wrong. Under the same conditions, the UKF converged in all 30 runs, and on the second orbit its error and NEES were almost the same as with a small initial error.

:::{note}
On real missions, the initial error is often made small first, using the orbit reported by the launch vehicle or an earlier solution, and then an EKF takes over. If the initial error is large, you can collect many measurements, solve for the orbit with nonlinear least squares, and start the filter from there. That's called batch estimation.
:::

### Why did the particle filter fail?

Even with 5,000 particles, the particle filter failed in all 30 runs. You can see why at the very first measurement. It's the last number in the output: **right after the first measurement, the effective sample size was 1.26 out of 5,000.** The particles start out spread over about 5 km, and the range measurement is accurate to 100 m. Hardly any particles agree with it, so practically all the weight lands on one. This is an extreme case of the weight degeneracy we saw in [Section 3.3](../ch3/sequential-monte-carlo.md). After resampling, nearly all the particles are copies of that one, and the process noise is so small that the copies never spread out again. The filter is stuck on the orbit of the one particle it happened to pick. We tried 50,000 particles too, and the effective sample size after the first measurement was 9.0.

That doesn't make particle filters a bad method. What it shows is this: **if the likelihood is very sharp compared with the prior, and you draw your particles from the dynamics as a bootstrap filter does, the number of particles you need grows exponentially with the dimension of the state.** It helps to use a proposal that takes the observation into account, such as one built from a UKF, or to add a little noise after resampling to spread the particles out again. But when the posterior has a single peak, as it does here, a Gaussian filter is far cheaper and more accurate. When the measurements are ambiguous and the posterior has several peaks, you do need a particle filter. Think of a robot trying to find itself on a map with several corridors that look alike.

## Which filter should you use?

| Situation | What to use |
| --- | --- |
| The model is linear and Gaussian | Kalman filter (exact) |
| Nonlinear, but the uncertainty is small and the Jacobian is easy to get | EKF |
| Strongly nonlinear, or very uncertain at the start, or the Jacobian is hard to get | UKF |
| The posterior has several peaks, or the noise is far from Gaussian | Particle filter |
| You're analyzing data you've already collected | The smoother that goes with each filter |

:::{note}
Sources: B. D. Tapley, B. E. Schutz, and G. H. Born, *Statistical Orbit Determination*, Elsevier Academic Press, 2004. S. Särkkä and L. Svensson, *Bayesian Filtering and Smoothing* (2nd ed.), Cambridge University Press, 2023.
:::

And that's the end of the book. We started with [Bayes' rule](../ch1/bayes-rule.md) and a wet street, and here we are tracking a satellite. The rule hasn't changed: take what you believe, look at the data, and update. Everything in between was about how to do that when you can't compute the answer exactly.
