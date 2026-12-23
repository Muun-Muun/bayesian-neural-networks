---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 3.1.2 Rejection Sampling

**Rejection sampling** draws candidates from an easy distribution, then throws some of them away so that the ones left over follow the distribution you want. All you need is to be able to compute the target density. You don't need an inverse CDF or a special transformation.

It's the pond from [Section 3.1](monte-carlo.md) again. Scatter pebbles evenly inside the fence and keep only the ones that land in the water. The ones you keep are spread evenly over the pond. Now let the pond be the area under a density curve. The horizontal position of a point spread evenly under that curve is a sample from the distribution.

## The envelope: which candidates do we throw away?

Write the target as $p(x) = \tilde p(x)/Z_p$. Here $\tilde p$ is the unnormalized density, and we don't need to know the constant $Z_p = \int \tilde p(x)\,dx$. We do need two things: a **proposal distribution** $q(x)$ that's easy to sample from, and a constant $C$ such that, for every $x$,

$$
C\,q(x) \ge \tilde p(x)
$$

The curve $C\,q(x)$ covers $\tilde p$ completely from above, so it's called the **envelope**. Here's how to get one sample.

1. Draw a horizontal position $x_0 \sim q(x)$.
2. Draw a height $u_0 \sim \mathrm{U}(0,\ C\,q(x_0))$. The point $(x_0, u_0)$ is now spread evenly under the envelope.
3. **If $u_0 \le \tilde p(x_0)$, the point is under the target curve, so keep $x_0$. If it's above the curve, throw it away.**

```{figure} ../figures/fig3_1_2a_rejection_envelope.png
:alt: Points scattered under a tall envelope. The 15 percent that fall under the target curve are accepted, and the other 85 percent are rejected
:width: 85%
```

The green points were accepted, and the gray ones were rejected. Where the target density is higher, there's more room under the curve, so more candidates survive.

## Do the survivors really follow the target?

A candidate $x_0$ is accepted when its uniformly drawn height is at most $\tilde p(x_0)$, which happens with probability $\tilde p(x_0)/(C\,q(x_0))$. Multiply by $q(x_0)$, the probability of proposing it in the first place, and the proposal cancels.

$$
q(\text{propose and accept } x_0) = q(x_0)\,\frac{\tilde p(x_0)}{C\,q(x_0)} = \frac{\tilde p(x_0)}{C}
$$

Integrate over $x_0$ to get the overall chance that a candidate is accepted.

$$
q(\text{accept}) = \frac{\int \tilde p(x_0)\,dx_0}{C} = \frac{Z_p}{C}
$$

**Divide the first by the second, and the accepted samples follow $q(x_0 \mid \text{accept}) = \tilde p(x_0)/Z_p = p(x_0)$, which is exactly the target.** That's the appeal of rejection sampling. The samples aren't approximate. They're exact.

**The acceptance rate is $Z_p/C$, so the tighter the envelope fits, the smaller $C$ is and the less you throw away.** If $\tilde p$ is already normalized, the rate is just $1/C$.

### Example: the gamma distribution

Let's sample from $\mathrm{Ga}(x \mid \alpha, \lambda) = \frac{\lambda^\alpha}{\Gamma(\alpha)}x^{\alpha - 1}e^{-\lambda x}$. If the shape $\alpha$ is an integer $k$, you can just add up $k$ [exponential samples](simple-distributions.md). With something like $\alpha = 5.7$, you can't.

What you can do is use $\mathrm{Ga}(k, \lambda - 1)$ with $k = \lfloor\alpha\rfloor$ as the proposal, as long as $\lambda > 1$. The ratio of the two densities is largest at $x = \alpha - k$.

$$
\frac{p(x)}{q(x)} = \frac{\mathrm{Ga}(x \mid \alpha, \lambda)}{\mathrm{Ga}(x \mid k, \lambda - 1)} = \frac{\Gamma(k)\,\lambda^\alpha}{\Gamma(\alpha)\,(\lambda - 1)^k}\; x^{\alpha - k}\, e^{-x}
$$

The smallest $C$ that still covers the target is that largest ratio, $C = p(\alpha - k)/q(\alpha - k)$. Let's try it with $\alpha = 5.7$ and $\lambda = 2$.

```{code-cell} python
import numpy as np
from scipy.special import gammaln

def gamma_pdf(x, alpha, lam):
    return np.exp(alpha * np.log(lam) + (alpha - 1) * np.log(x) - lam * x - gammaln(alpha))

def rejection_sample_gamma(alpha, lam, n_proposals, rng):
    """Sample from Ga(alpha, lam) using the proposal Ga(k, lam - 1), k = floor(alpha)."""
    k = int(np.floor(alpha))
    x_star = alpha - k                                        # where p/q is largest
    C = gamma_pdf(x_star, alpha, lam) / gamma_pdf(x_star, k, lam - 1)
    # proposal: the sum of k exponential samples follows Ga(k, lam - 1)
    x = np.sum(-np.log(1.0 - rng.uniform(size=(n_proposals, k))), axis=1) / (lam - 1)
    u = rng.uniform(size=n_proposals) * C * gamma_pdf(x, k, lam - 1)   # height under the envelope
    accept = u <= gamma_pdf(x, alpha, lam)
    return x[accept], accept.mean(), C
```

```{code-cell} python
rng = np.random.default_rng(0)
xs, acc_rate, C = rejection_sample_gamma(alpha=5.7, lam=2.0, n_proposals=100_000, rng=rng)
print(f"C={C:.3f}, 1/C={1 / C:.3f}, acceptance rate={acc_rate:.3f}")
print(f"mean={xs.mean():.3f} (exact {5.7 / 2:.3f}), var={xs.var():.3f} (exact {5.7 / 4:.3f})")
```

The mean and variance of the accepted samples match the exact values $\alpha/\lambda$ and $\alpha/\lambda^2$, and the acceptance rate is $1/C = 0.15$, just as predicted. The figure above shows this same example. The envelope is much bigger than the target, so 85% of the candidates are wasted.

### Adaptive rejection sampling

Finding a good envelope by hand can be hard. For a one-dimensional density whose logarithm is concave, you can build one automatically. Draw a few tangent lines to the log density. Because the curve is concave, the tangents all lie above it, so joining them together gives you the log of an envelope. That makes the envelope piecewise exponential, which is easy to sample from.

Every time a candidate is rejected, add another tangent at that point. The envelope fits the target more and more closely, and the acceptance rate goes up. This is called **adaptive rejection sampling (ARS)**.

## What happens in high dimensions?

**The acceptance rate falls exponentially with the dimension, so in practice you can't use rejection sampling in high dimensions.** Let's check this with about the friendliest case there is. The target is a $D$-dimensional Gaussian $\mathcal{N}(\mathbf{0}, \sigma_p^2\mathbf{I})$, and the proposal $\mathcal{N}(\mathbf{0}, \sigma_q^2\mathbf{I})$ has the same shape and is just a little wider. To cover the target we need $\sigma_q \ge \sigma_p$, and then the best constant and the acceptance rate are

$$
C = \left(\frac{\sigma_q}{\sigma_p}\right)^{D}, \qquad \text{acceptance rate} = \frac{1}{C} = \left(\frac{\sigma_p}{\sigma_q}\right)^{D}
$$

A small mismatch in one dimension gets multiplied $D$ times over. Even if $\sigma_q$ is only 1% larger than $\sigma_p$, in 1,000 dimensions only about one candidate in 20,000 is accepted.

```{figure} ../figures/fig3_1_2b_acceptance_vs_dim.png
:alt: Acceptance rate against dimension on log axes, for width ratios 1.01, 1.1, and 1.5. All three curves plunge, and the 1.01 curve reaches 1 in 20,000 at 1,000 dimensions
:width: 80%
```

Here's the case where the proposal is 1.2 times as wide, measured and compared with the formula.

```{code-cell} python
def acceptance_rate_gaussian(D, ratio, n_proposals, rng):
    """Measure the acceptance rate in D dimensions for target N(0, I) and proposal N(0, ratio^2 I)."""
    x = ratio * rng.standard_normal((n_proposals, D))
    log_p_over_Cq = -0.5 * np.sum(x**2, axis=1) * (1.0 - 1.0 / ratio**2)   # C = ratio^D
    return np.mean(np.log(rng.uniform(size=n_proposals)) <= log_p_over_Cq)
```

```{code-cell} python
for D in [1, 2, 10, 50]:
    rate = acceptance_rate_gaussian(D, ratio=1.2, n_proposals=200_000, rng=rng)
    print(f"D={D:>2}: acceptance rate={rate:.5f}, theory={1.2**(-D):.5f}")
```

In one dimension, we keep 83% of the candidates. In 50 dimensions, we keep about one in ten thousand. And that's with a proposal that has exactly the right shape. The weights of a neural network live in thousands or tens of thousands of dimensions, where you'd be lucky to get a single sample.

:::{note}
[MCMC](mcmc.md) avoids this problem. Rather than starting from scratch every time, it takes small steps from the sample it already has.
:::

Or you could keep every candidate and use weights to correct for having the wrong distribution. That's [importance sampling](importance-sampling.md), and it's next.
