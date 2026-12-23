# 8.4 The Kalman Smoother

The **Kalman smoother** computes the smoothing distribution $p(z_t \mid y_{1:T})$ of a linear-Gaussian state-space model exactly, once all the observations are in.

Think of watching a mystery film for the second time. In an early scene, someone hesitates at the door, and now you know why, because you've seen the ending. Later events tell you something about earlier ones. The smoother goes back over the past in the same way, with the whole recording in hand. It was published in 1965 by Rauch, Tung, and Striebel, so it's also called the **RTS smoother**.

## Working backward

Put Gaussians into the backward equation from [Section 8.2](filtering-and-smoothing.md), and you get the recursion below. At the last time step, the smoothing and filtering distributions are the same, so you start from $\mu_{T \mid T} = \mu_T$ and $\Sigma_{T \mid T} = \Sigma_T$.

$$
J_t = \Sigma_t F^\top \Sigma_{t+1 \mid t}^{-1}
$$

$$
\mu_{t \mid T} = \mu_t + J_t (\mu_{t+1 \mid T} - \mu_{t+1 \mid t}), \qquad
\Sigma_{t \mid T} = \Sigma_t + J_t (\Sigma_{t+1 \mid T} - \Sigma_{t+1 \mid t}) J_t^\top
$$

$J_t$ is called the **smoother gain**. Look at the difference in parentheses, $\mu_{t+1 \mid T} - \mu_{t+1 \mid t}$. The first is the state at $t+1$, estimated again after seeing the future. The second is what you predicted for $t+1$ from the observations up to $t$. **The difference is what the future has taught you, and the smoother gain sends it back to time $t$.** It has the same structure as the Kalman filter, which used the Kalman gain to turn the innovation into a correction of the state.

You've already saved everything you need, $\mu_t, \Sigma_t, \mu_{t+1 \mid t}, \Sigma_{t+1 \mid t}$, while running the filter. You never have to look at the observations again.

```python
def rts_smoother(kf, F):
    """Rauch-Tung-Striebel smoother: correct the filter's results from the end backward."""
    mu_s, Sig_s = kf['mu'].copy(), kf['Sigma'].copy()
    for t in range(len(mu_s) - 2, -1, -1):
        J = kf['Sigma'][t] @ F.T @ np.linalg.inv(kf['Sigma_pred'][t + 1])     # smoother gain
        mu_s[t] = kf['mu'][t] + J @ (mu_s[t + 1] - kf['mu_pred'][t + 1])
        Sig_s[t] = kf['Sigma'][t] + J @ (Sig_s[t + 1] - kf['Sigma_pred'][t + 1]) @ J.T
    return mu_s, Sig_s
```

## Filter or smoother?

Let's apply the smoother to the results of the Kalman filter from [Section 8.3](kalman-filter.md).

```python
mu_s, Sigma_s = rts_smoother(kf, F)
print(rmse(kf['mu']), rmse(mu_s))
print(np.sqrt(kf['Sigma'][:, 0, 0]).mean(), np.sqrt(Sigma_s[:, 0, 0]).mean())   # average standard deviation of p1
```

```text
1.1651 0.6331
0.7505 0.4648
```

```{figure} ../figures/fig8_4a_rts_smoother.png
:alt: Left, the smoother path is smooth where the filter path has corners. Right, the smoother's standard deviation is well below the filter's and meets it at the last step
:width: 95%
```

**The smoother's position error is 0.63, close to half of the filter's 1.17, and the standard deviation drops from 0.75 to 0.46.** On the left, the filter's path bends sharply with every new observation. The smoother looks at the observations on both sides, so its path is smooth. On the right, the two standard deviations are the same at the last time step, because there's no future left to look at. The very beginning has no observations before it, so the uncertainty is a bit higher there than in the middle.

### Where do people use it?

You can't use a smoother in real time, but once the data is collected, it's very useful. In satellite operations, a day's worth of measurements is used to recompute the orbit and produce a precise record of where the satellite was. In meteorology, past observations are used to reconstruct the state of the atmosphere, which gives you reanalysis data. And if you learn the parameters $F, Q, H, R$ with the EM algorithm, you use the smoother in the E-step, to get the posterior of the hidden states.

:::{note}
Source: H. E. Rauch, F. Tung, and C. T. Striebel, "Maximum Likelihood Estimates of Linear Dynamic Systems," *AIAA Journal*, 3(8), 1445–1450, 1965.
:::

So far, our models have been linear, so every distribution was exactly Gaussian. But the distance and angle a radar measures aren't linear in the state, and neither is the pull of gravity on a satellite. Next, we'll see [how to use a Kalman filter on nonlinear models](nonlinear-filters.md).
