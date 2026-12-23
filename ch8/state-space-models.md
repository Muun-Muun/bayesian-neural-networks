# 8.1 State-Space Models

A **state-space model** is a probabilistic model with two parts: a hidden state $z_t$ that changes over time, and an observation $y_t$ that the state gives rise to.

Say you're filming a ball someone has thrown, with a shaky camera. The ball's real position and velocity are the state. Where it shows up in each frame is the observation. The ball follows the laws of physics, but the wind pushes it around a little, and its position in the frame is slightly off too. A state-space model writes down each of these two kinds of uncertainty as a probability distribution.

## The world in two equations

You need a **dynamics model**, which says how the state moves, and an **observation model**, which says how the state turns into an observation.

$$
z_t = f(z_{t-1}) + q_t, \qquad q_t \sim \mathcal{N}(0, Q)
$$

$$
y_t = h(z_t) + r_t, \qquad r_t \sim \mathcal{N}(0, R)
$$

The function $f$ moves the state one step forward, and $q_t$ is the **process noise**, which covers any motion the model doesn't explain. The function $h$ turns a state into an observation, and $r_t$ is the **observation noise** of the sensor. As probability distributions, the dynamics model is $p(z_t \mid z_{t-1})$ and the observation model is $p(y_t \mid z_t)$.

:::{note}
It's still a state-space model if the noise isn't Gaussian, or if $f$ and $h$ are replaced by any conditional distributions. The version with additive noise is the one you'll see most often in engineering.
:::

## Why don't you need to remember the whole past?

A state-space model makes two assumptions about conditional independence. First, the state has the [Markov property](../ch2/markov-property.md). Second, an observation depends only on the state at the same time.

$$
p(z_t \mid z_{1:t-1}, y_{1:t-1}) = p(z_t \mid z_{t-1}), \qquad p(y_t \mid z_{1:t}, y_{1:t-1}) = p(y_t \mid z_t)
$$

**The current state $z_t$ contains everything you need to know about the past. So you don't have to carry around all the old observations. You just keep one belief about the state, and update it.** If you know where the ball is and how fast it's going, you don't need to know how it got there to predict where it'll be next. Thanks to these assumptions, the joint distribution splits into a product.

$$
p(z_{1:T}, y_{1:T}) = p(z_1)\, p(y_1 \mid z_1) \prod_{t=2}^{T} p(z_t \mid z_{t-1})\, p(y_t \mid z_t)
$$

You can draw this structure as a graph. The hidden states form a chain, and one observation hangs from each.

```{figure} ../figures/fig8_1a_ssm_graph.png
:alt: Graph of a state-space model. Hidden states are linked in a chain by arrows, and each state has an arrow down to its own observation
:width: 80%
```

The states form a Markov chain that you can't see directly, so in a broad sense, a state-space model is a **hidden Markov model (HMM)**. Usually, though, people say HMM when the states are discrete, such as sunny or rainy, and state-space model when they're continuous, such as position and velocity.

## Linear-Gaussian models

If $f$ and $h$ are just matrix multiplications, you have a **linear-Gaussian state-space model (LG-SSM)**, also called a **linear dynamical system (LDS)**.

$$
z_t = F z_{t-1} + q_t, \qquad y_t = H z_t + r_t
$$

What makes this model special? A linear transformation of a Gaussian is a Gaussian, and a product of Gaussians is (up to a constant) a Gaussian too. So the filtering distribution, which we'll meet in the next section, is exactly Gaussian at every step, and the [Kalman filter](kalman-filter.md) gives it to you in closed form.

| Model | State | Dynamics | Observation | Exact inference |
| --- | --- | --- | --- | --- |
| HMM | Discrete | Transition matrix | Anything | Forward-backward algorithm |
| Linear-Gaussian SSM | Continuous | $F z + q$ | $H z + r$ | Kalman filter and smoother |
| Nonlinear SSM | Continuous | $f(z) + q$ | $h(z) + r$ | None (approximate with an EKF, a UKF, or a particle filter) |

### An example: constant velocity

For the next few sections, we'll track an object moving in a plane. The state is its position and velocity, $z = (p_1, p_2, v_1, v_2)$, and we assume the velocity stays the same over a time step $\Delta$. A real object speeds up and turns, so we add that as a random acceleration with strength $q$.

$$
F = \begin{pmatrix} 1 & 0 & \Delta & 0 \\ 0 & 1 & 0 & \Delta \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix}, \qquad
Q_{\text{1D}} = q \begin{pmatrix} \Delta^3/3 & \Delta^2/2 \\ \Delta^2/2 & \Delta \end{pmatrix}, \qquad
H = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \end{pmatrix}
$$

$Q_{\text{1D}}$ is the process noise covariance of the position and velocity along one axis. You get it by integrating white-noise acceleration over $\Delta$. We only observe the position, with observation noise $R = r I$.

```python
import numpy as np

def cv_model(dt=1.0, q=0.05, r=1.0):
    """2D constant velocity model: state z = (p1, p2, v1, v2), observation y = (p1, p2)."""
    F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    Q1 = q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])     # covariance from integrating the acceleration noise
    Q = np.zeros((4, 4)); Q[np.ix_([0, 2], [0, 2])] = Q1; Q[np.ix_([1, 3], [1, 3])] = Q1
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
    R = r * np.eye(2)
    return F, Q, H, R


def simulate_lgssm(F, Q, H, R, z0, T, rng):
    """Draw a trajectory and observations from z_t = F z_{t-1} + q_t,  y_t = H z_t + r_t."""
    zs, ys = [], []
    z = z0
    for _ in range(T):
        z = F @ z + rng.multivariate_normal(np.zeros(len(z)), Q)
        zs.append(z); ys.append(H @ z + rng.multivariate_normal(np.zeros(H.shape[0]), R))
    return np.array(zs), np.array(ys)
```

Let's simulate 30 steps with $q = 0.1$ and $r = 1$.

```python
F, Q, H, R = cv_model(dt=1.0, q=0.1, r=1.0)
rng = np.random.default_rng(22)
z0 = np.array([0., 0., 1., 0.])
zs, ys = simulate_lgssm(F, Q, H, R, z0, 30, rng)

print(np.sqrt(np.mean(np.sum((ys - zs[:, :2])**2, axis=1))))   # position error of the observations (RMSE)
```

```text
1.4904
```

```{figure} ../figures/fig8_1b_tracking_data.png
:alt: The true path as a black curve that bends upward, with noisy green observations scattered around it
:width: 60%
```

The black line is the true path, and the green dots are the observations. If you just connected the dots, you'd get a jagged path, with a position error (RMSE) of 1.49. But an object doesn't suddenly teleport. That's what the dynamics model knows, and combining it with the observations can bring the error down. Let's see [how to combine the two](filtering-and-smoothing.md).
