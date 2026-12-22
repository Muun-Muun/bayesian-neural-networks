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

# 2.3 The Transition Kernel and Transition Matrix

A **transition kernel** is the rule for moving from the current state to the next one, the conditional distribution $p(x_t \mid x_{t-1})$. When there are finitely many states, the whole rule fits in a single **transition matrix**. To look many steps ahead, you just raise that matrix to a power.

## The transition kernel

You'll see $p(x_t \mid x_{t-1})$ called a **transition function**, a **transition kernel**, or a **Markov kernel**. They all mean the same thing. Since it's a probability distribution, it has to satisfy two conditions.

$$
p(x_t \mid x_{t-1}) \ge 0, \qquad \int_{x \in \mathcal{X}} p(x_t = x \mid x_{t-1})\, dx = 1
$$

**Probabilities can't be negative, and the probabilities of all the places you could go next have to add up to 1.** For discrete states, replace the integral with a sum.

:::{note}
A common example with a continuous state is $x_t \mid x_{t-1} \sim \mathcal{N}(a\, x_{t-1},\ \sigma^2)$, the first-order autoregressive or AR(1) model. The next value lands near $a$ times the current one, plus a little noise. Two numbers, $a$ and $\sigma^2$, describe moves between infinitely many states.
:::

### Does the rule change over time?

In the [last section](markov-chain.md), a Markov chain still needed about $T \times K^2$ numbers, because each day could follow its own rule. But there's rarely a reason for the chance of rain after a rainy day to be different on March 2 and March 3. **So we assume the rule stays the same at every step.**

$$
p_t(x_t \mid x_{t-1}) = p(x_t \mid x_{t-1}) \quad \text{for all } t
$$

A model like this is called **time-invariant**, **homogeneous**, or **stationary**. Here, the three words mean the same thing.

:::{note}
Careful with "stationary." A stationary model isn't the same thing as a stationary *distribution*, which is the topic of [Section 2.4](stationary-distribution.md).
:::

Now every time step shares the same numbers, which is known as **parameter tying**. Whether the sequence has 10 steps or 10,000, $K^2$ numbers are enough. Recurrent neural networks use the same idea when they reuse one set of weights at every time step. From here on, we'll assume that all our chains are time-invariant.

## Writing the rule as a matrix

When the state is one of $\{1, 2, \dots, K\}$, we have a **finite-state Markov chain**, and the whole transition rule fits in a $K \times K$ matrix $\mathbf{A}$.

$$
A_{ij} = p(X_t = j \mid X_{t-1} = i)
$$

$A_{ij}$ is the probability of going from state $i$ to state $j$. Row $i$ tells you where you might go if you're in state $i$ now. You have to end up somewhere, so each row adds up to 1.

$$
\sum_{j=1}^{K} A_{ij} = 1, \qquad A_{ij} \ge 0
$$

A matrix with these properties is called a **stochastic matrix**.

:::{note}
In this book, rows are where you come from and columns are where you go, so the rows add up to 1. Some textbooks do it the other way around, with columns that add up to 1. Check which one you're looking at before you compare formulas.
:::

### State transition diagrams

It's hard to see the structure of a chain in a table of numbers. So we often draw it instead: a circle for each state, an arrow for each possible move ($A_{ij} > 0$), and the probability next to the arrow. This is a **state transition diagram**. Any time-invariant chain with finitely many states can be drawn this way.

```{figure} ../figures/fig2_3a_state_diagrams.png
:alt: Left, a two-state chain with moves alpha and beta between the states. Right, a three-state left-to-right chain whose last state can never be left
:width: 100%
```

The chain on the left has two states.

$$
\mathbf{A} = \begin{pmatrix} 1-\alpha & \alpha \\ \beta & 1-\beta \end{pmatrix}
$$

From state 1, you move to state 2 with probability $\alpha$ and stay put with probability $1-\alpha$. From state 2, you go back with probability $\beta$ and stay with probability $1-\beta$. The sunny-and-rainy weather model was a chain like this.

The chain on the right has three states and only moves forward.

$$
\mathbf{A} = \begin{pmatrix} A_{11} & A_{12} & 0 \\ 0 & A_{22} & A_{23} \\ 0 & 0 & 1 \end{pmatrix}
$$

Everything below the diagonal is zero, so you can never go back. And since $A_{33} = 1$, once you reach state 3 you never leave. This is a **left-to-right transition matrix**. It's a natural fit for anything with a beginning, a middle, and an end, which is why it shows up in the hidden Markov models used for speech recognition.

Let's write one function that builds a two-state matrix and another that checks whether a matrix is stochastic.

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt

def two_state_matrix(alpha, beta):
    """Two-state transition matrix A = [[1-alpha, alpha], [beta, 1-beta]]."""
    return np.array([[1 - alpha, alpha],
                     [beta, 1 - beta]])

def is_stochastic(A, tol=1e-12):
    """Check that no entry is negative and every row adds up to 1."""
    return bool(np.all(A >= 0) and np.allclose(A.sum(axis=1), 1.0, atol=tol))
```

```{code-cell} python
alpha, beta = 0.3, 0.1
A = two_state_matrix(alpha, beta)
print(A)
print("Stochastic matrix:", is_stochastic(A))
```

## What happens after n steps?

The matrix $\mathbf{A}$ only looks one step ahead. If it's sunny today, what's the chance of rain a week from now? For that, we need the **n-step transition matrix** $\mathbf{A}(n)$.

$$
A_{ij}(n) \triangleq p(X_{t+n} = j \mid X_t = i)
$$

It holds the probability of being in state $j$ exactly $n$ steps after being in state $i$. By definition, $\mathbf{A}(1) = \mathbf{A}$.

### The Chapman–Kolmogorov equation

We can split a trip of $m+n$ steps from $i$ to $j$ into two legs. In the first $m$ steps, you get from $i$ to some state $k$. In the next $n$, you get from $k$ to $j$. The stop in the middle could be any state, so we add up over all of them.

$$
A_{ij}(m+n) = \sum_{k=1}^{K} A_{ik}(m)\, A_{kj}(n)
$$

This is the **Chapman–Kolmogorov equation**. The name is a mouthful, but all it says is "add up the probability of every way to get there." We already did this for two steps in [Section 2.1](markov-property.md).

:::{note}
Two assumptions are at work here. The Markov property lets us forget how we got to $k$. Time invariance lets us use the same $A_{kj}(n)$ no matter when the second leg starts.
:::

### It's just matrix multiplication

That sum is exactly how you multiply two matrices, so

$$
\mathbf{A}(m+n) = \mathbf{A}(m)\, \mathbf{A}(n)
$$

Apply it over and over, and you get

$$
\mathbf{A}(n) = \mathbf{A}\,\mathbf{A}(n-1) = \mathbf{A}\,\mathbf{A}\,\mathbf{A}(n-2) = \cdots = \mathbf{A}^n
$$

**To look $n$ steps ahead, raise the transition matrix to the power $n$.** For the weather a week from now, compute $\mathbf{A}^7$.

We can check this by computing $\mathbf{A}^n$ and comparing it with a simulation.

```{code-cell} python
def n_step_matrix(A, n):
    """n-step transition matrix A(n) = A^n."""
    return np.linalg.matrix_power(A, n)

def mc_n_step_estimate(A, i, n, n_samples=20000, rng=None):
    """
    Start many chains in state i, run them n steps, and return the share that ends in each state.
    This is a Monte Carlo estimate of row i of A^n.
    """
    rng = np.random.default_rng() if rng is None else rng
    K = A.shape[0]
    cdf = np.cumsum(A, axis=1)
    x = np.full(n_samples, i)
    for _ in range(n):
        u = rng.random(n_samples)
        x = (u[:, None] > cdf[x]).sum(axis=1)   # move every chain one step
    return np.bincount(x, minlength=K) / n_samples
```

```{code-cell} python
# Chapman-Kolmogorov: A(m+n) = A(m) A(n)
m, n = 3, 5
lhs = n_step_matrix(A, m + n)
rhs = n_step_matrix(A, m) @ n_step_matrix(A, n)
print("A(m+n) == A(m)A(n):", np.allclose(lhs, rhs))

# Compare with simulation
rng = np.random.default_rng(0)
print("A^5 row 0      :", n_step_matrix(A, 5)[0])
print("Monte Carlo est:", mc_n_step_estimate(A, i=0, n=5, rng=rng))
```

Multiplying the matrix five times and counting 20,000 simulated chains give nearly the same numbers.

### What if you keep going?

Let's take $n$ from 0 to 40 and track the probability of being in state 2.

```{code-cell} python
ns = np.arange(0, 41)
p_from_1 = np.array([n_step_matrix(A, k)[0, 1] for k in ns])   # p(X_{t+n}=2 | X_t=1)
p_from_2 = np.array([n_step_matrix(A, k)[1, 1] for k in ns])   # p(X_{t+n}=2 | X_t=2)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(ns, p_from_1, "o-", ms=3, color="#10B981", label="Start in state 1")
ax.plot(ns, p_from_2, "s-", ms=3, color="#1a1a1a", label="Start in state 2")
ax.axhline(alpha / (alpha + beta), color="gray", ls="--",
           label=r"$\alpha / (\alpha + \beta)$")
ax.set_xlabel("Number of steps $n$")
ax.set_ylabel(r"$[\mathbf{A}^n]_{i,2}$")
ax.set_title("Probability of being in state 2 after n steps")
ax.legend()
plt.tight_layout()
plt.show()
```

**Wherever you start, the probability of being in state 2 settles at the same value, 0.75.** After enough steps, the chain has forgotten where it began, and all the rows of $\mathbf{A}^n$ become the same. The distribution it settles into is called the **stationary distribution**, and it's the subject of the next section.
