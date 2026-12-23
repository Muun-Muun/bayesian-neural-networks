# 8. State-Space Models and the Kalman Filter

Nobody can see where a satellite is. A ground station sends out a radio signal, works out the distance from how long it takes to come back, and works out how fast the satellite is moving away from how much the frequency shifts. The measurements are noisy, and when the satellite drops below the horizon, they stop altogether. Even so, you need to know where it is now, and where it'll be in ten minutes. A robot finding its way around a building, a radar following a plane, and an analyst looking for the hidden trend in a stock price all have the same problem. Something you can't see is changing over time, and all you get is noisy measurements of it.

A **state-space model (SSM)** describes a problem like this with two probability models: how the hidden state moves, and how it's observed. Every time a new measurement comes in, you apply [Bayes' rule](../ch1/bayes-rule.md) once and update your belief about the state. The [particle filter](../ch3/particle-filter.md) did this with samples. But if the model is linear and the noise is Gaussian, you don't need samples. A mean and a covariance are enough to compute the posterior exactly, and that's the **Kalman filter**. It helped guide Apollo to the Moon, and today it's in GPS receivers, self-driving cars, and weather forecasting.

In this chapter, we'll define state-space models, look at filtering and smoothing in general, and then build the Kalman filter and the Kalman smoother. For nonlinear models, we'll add the extended and the unscented Kalman filter. We'll finish by tracking a satellite from three ground stations, and see how the filters compare.

The code uses NumPy and SciPy, and it carries on from one page to the next, so run it in order. You can also download the whole chapter as one file, {download}`chapter8.py`. The outputs on these pages are rounded.

```{tableofcontents}
```
