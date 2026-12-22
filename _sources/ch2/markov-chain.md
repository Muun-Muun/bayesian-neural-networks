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

# 2.2 Markov Chains

A **Markov chain** is a probability model of a sequence that uses the [Markov assumption](markov-property.md) to break the joint distribution into simple pieces: where the sequence starts, and how it moves from one step to the next. You'll also see it called a **Markov model**.

## The chain rule: what goes wrong without an assumption?

Suppose we have 100 days of weather, $x_1, x_2, \dots, x_{100}$, and we want the probability $p(x_{1:T})$ of the whole record. The **chain rule** of probability lets us write any joint distribution one variable at a time, and it always holds, with no assumptions at all.

$$
p(x_{1:T}) = p(x_1)\, p(x_2 \mid x_1)\, p(x_3 \mid x_1, x_2) \cdots p(x_T \mid x_{1:T-1})
$$

Choose the weather for day one. Choose day two given day one, then day three given days one and two, and keep going. **The trouble is that the conditions keep getting longer.** By day 100, you need to look back at all 99 days before it, and no table could list every possible history.

## Adding the Markov assumption

Now assume that only the day before matters, $p(x_t \mid x_{1:t-1}) = p(x_t \mid x_{t-1})$. **Every one of those long conditions shrinks to a single state.**

$$
p(x_{1:T}) = p(x_1)\, p(x_2 \mid x_1)\, p(x_3 \mid x_2)\, p(x_4 \mid x_3) \cdots
= p(x_1) \prod_{t=2}^{T} p(x_t \mid x_{t-1})
$$

That's a Markov chain. You only need two things to define one.

| Ingredient | Symbol | What it says |
| --- | --- | --- |
| Initial distribution | $p(x_1)$ | Which state do we start in? |
| Transition distribution | $p(x_t \mid x_{t-1})$ | How do we get from this state to the next? |

### Why is it called a chain?

Draw an arrow into each variable from the ones it depends on. With the chain rule alone, arrows run everywhere. With the Markov assumption, each state gets an arrow only from the one just before it, and the picture turns into a chain.

```{figure} ../figures/fig2_2a_chain_vs_full.png
:alt: Top, with the chain rule only, every earlier state points to every later one. Bottom, with the Markov assumption, each state points only to the next
:width: 85%
```

There's no arrow straight from $x_1$ to $x_3$, so day one can only affect day three by way of day two. **This is a picture of the Markov property itself: the past reaches the future only through the present.**

### How many numbers do we save?

Say the weather is one of $K$ types, so $K = 3$ for sunny, cloudy, and rainy. With the chain rule alone, the last factor by itself has to cover $K^{T-1}$ possible histories. In total we need on the order of $K^T$ numbers, which grows exponentially with $T$.

**In a Markov chain, each transition is one table: $K$ kinds of today by $K$ kinds of tomorrow. There are $T-1$ of those tables, so we need roughly $T \times K^2$ numbers.** For $K = 3$ and $T = 100$, that's about 900, compared with $3^{100}$.

```{figure} ../figures/fig2_2b_param_count.png
:alt: On a log scale, the chain rule needs about 5 times 10 to the 47 numbers for 100 days, a Markov chain about 900, and a time-invariant chain always 9
:width: 85%
```

:::{note}
The count still grows with the length of the record, because each day is allowed its own table. If the rule for moving between states is the same every day, we need just $K^2$ numbers no matter how long the sequence is. That's the time-invariant line in the figure, and we'll get to it in [Section 2.3](transition-matrix.md).
:::

## Ancestral sampling: let's generate some weather

Now that the joint distribution is split into steps, making up a sequence is easy. Draw day one from the initial distribution. Then draw each following day, given the day before.

$$
x_1 \sim p(x_1), \qquad x_t \sim p(x_t \mid x_{t-1}), \quad t = 2, \dots, T
$$

The first function below does that. The second uses the same breakdown to compute the log probability of a whole sequence.

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt

def sample_markov_chain(pi0, A, T, rng=None):
    """
    Sample a sequence of length T from a discrete-state Markov chain.
    pi0 : (K,)   initial distribution p(x_1)
    A   : (K, K) transition matrix, A[i, j] = p(x_t = j | x_{t-1} = i)
    """
    rng = np.random.default_rng() if rng is None else rng
    K = len(pi0)
    x = np.empty(T, dtype=int)
    x[0] = rng.choice(K, p=pi0)
    for t in range(1, T):
        x[t] = rng.choice(K, p=A[x[t - 1]])
    return x

def log_joint_prob(x, pi0, A):
    """
    Log probability of a sequence, log p(x_{1:T}):
    log p(x_1) + sum_t log p(x_t | x_{t-1})
    """
    return np.log(pi0[x[0]]) + np.sum(np.log(A[x[:-1], x[1:]]))
```

Let's keep it to two states, sunny (0) and rainy (1), and generate 100 days.

```{code-cell} python
# Two-state weather model: 0 = sunny, 1 = rainy
pi0 = np.array([0.5, 0.5])
A = np.array([[0.9, 0.1],     # after a sunny day: 0.9 sunny, 0.1 rainy
              [0.3, 0.7]])    # after a rainy day: 0.3 sunny, 0.7 rainy

rng = np.random.default_rng(0)
x = sample_markov_chain(pi0, A, T=100, rng=rng)
print(f"log p(x_1:T) = {log_joint_prob(x, pi0, A):.2f}")

fig, ax = plt.subplots(figsize=(10, 2.5))
ax.step(np.arange(1, len(x) + 1), x, where="mid", color="#10B981")
ax.set_yticks([0, 1])
ax.set_yticklabels(["Sunny", "Rainy"])
ax.set_xlabel("Day $t$")
ax.set_title("100 days from a two-state Markov chain")
plt.tight_layout()
plt.show()
```

The sun stays out for a while, and once it starts to rain, it often keeps raining for a few days. That's because we made it likely for the weather to stay the same, with probabilities 0.9 and 0.7. Change those two numbers, run it again, and you'll see the weather change more or less often.

So far, the matrix `A` has just been a convenient way to store the transition probabilities. Next, we'll see how much more it can do.

:::{admonition} Watch the video
:class: tip
[Markov Chain: How One Simple Rule Builds 100 Days of Weather](https://youtu.be/EZP1GokZGzE)
:::
