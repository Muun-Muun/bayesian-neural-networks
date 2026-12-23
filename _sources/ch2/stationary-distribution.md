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

# 2.4 The Stationary Distribution

A **stationary distribution** is a distribution over states that doesn't change when the chain takes another step. At the end of [Section 2.3](transition-matrix.md), two curves with different starting points both settled at 0.75. Many chains behave this way. Run them long enough, and the share of time spent in each state levels off, no matter where they started. Those shares are the stationary distribution.

## What does it mean for a distribution to be stationary?

Suppose the weather is sunny, cloudy, or rainy, and follows this transition matrix. Rows are today, columns are tomorrow.

$$
\mathbf{A} = \begin{pmatrix} 0.7 & 0.2 & 0.1 \\ 0.3 & 0.4 & 0.3 \\ 0.2 & 0.3 & 0.5 \end{pmatrix}
$$

If today is sunny, the forecast for tomorrow is the first row, $(0.7, 0.2, 0.1)$. For the day after, multiply that by $\mathbf{A}$ again. Writing the distribution after $n$ days as a row vector $\mathbf{p}_n$, we have

$$
\mathbf{p}_n = \mathbf{p}_{n-1}\mathbf{A} = \mathbf{p}_0\mathbf{A}^n
$$

Here's what happens if we start from a sunny day, and if we start from a rainy one.

```{figure} ../figures/fig2_4a_convergence.png
:alt: Bar charts of the weather distribution over 10 days. Starting from sunny or from rainy, both end at 0.46 sunny, 0.28 cloudy, 0.26 rainy
:width: 100%
```

For the first few days, the two look very different. After about ten days, both have settled near 0.46 sunny, 0.28 cloudy, and 0.26 rainy, and they stay there. Multiplying by $\mathbf{A}$ once more changes nothing, so

$$
\boldsymbol{\pi} = \boldsymbol{\pi}\mathbf{A}, \qquad \sum_j \pi_j = 1, \quad \pi_j \ge 0
$$

**Any $\boldsymbol{\pi}$ that satisfies this is called a stationary distribution, or an invariant distribution.**

:::{note}
In Section 2.3, a stationary *model* was one whose transition rule doesn't change over time. A stationary *distribution* is one where the distribution over states doesn't change. The names are similar, but the ideas are different.
:::

### Global balance: what flows in must flow out

Writing out one entry at a time makes the meaning clearer.

$$
\pi_j = \sum_i \pi_i A_{ij}
$$

The right side is all the probability flowing into state $j$. Since each row of $\mathbf{A}$ adds up to 1, the left side is the same as $\pi_j \sum_k A_{jk}$, which is all the probability flowing out of $j$. What comes in equals what goes out at every state, so the distribution stays put. These are the **global balance** equations.

## Three ways to compute it

**As an eigenvector.** Transpose both sides of $\boldsymbol{\pi} = \boldsymbol{\pi}\mathbf{A}$ and you get $\mathbf{A}^\top\boldsymbol{\pi}^\top = \boldsymbol{\pi}^\top$. So $\boldsymbol{\pi}$ is an eigenvector of $\mathbf{A}^\top$ with eigenvalue 1. A stochastic matrix always has 1 as an eigenvalue, so we find that eigenvector and scale it to add up to 1.

**As a linear system.** Rearranging gives $(\mathbf{I} - \mathbf{A}^\top)\boldsymbol{\pi}^\top = \mathbf{0}$. These equations add up to $0 = 0$, so one of them is redundant and they don't pin down a single answer. We replace the last one with $\sum_j \pi_j = 1$ and solve.

$$
\mathbf{M}\boldsymbol{\pi}^\top = \mathbf{b}, \qquad
\mathbf{M} = \begin{pmatrix} (\mathbf{I} - \mathbf{A}^\top)_{1:K-1,\,:} \\ \mathbf{1}^\top \end{pmatrix}, \quad
\mathbf{b} = (0, \dots, 0, 1)^\top
$$

**With the power method.** Just keep raising $\mathbf{A}$ to higher powers. When all the rows look the same, any row is the stationary distribution. It's the simplest of the three, but it can take a long time for a chain that settles slowly, and as we'll see shortly, some chains never settle at all.

```{code-cell} python
import numpy as np

def stationary_eig(A):
    """Eigenvector of A^T with eigenvalue 1, scaled to add up to 1."""
    w, V = np.linalg.eig(A.T)
    v = np.real(V[:, np.argmin(np.abs(w - 1))])
    return v / v.sum()

def stationary_solve(A):
    """Solve (I - A^T) pi = 0 with the last equation replaced by sum(pi) = 1."""
    K = A.shape[0]
    M = np.eye(K) - A.T
    M[-1, :] = 1.0
    b = np.zeros(K)
    b[-1] = 1.0
    return np.linalg.solve(M, b)

def stationary_power(A, n=100):
    """Use the first row of A^n as an approximation."""
    return np.linalg.matrix_power(A, n)[0]
```

```{code-cell} python
A = np.array([[0.7, 0.2, 0.1],
              [0.3, 0.4, 0.3],
              [0.2, 0.3, 0.5]])

np.set_printoptions(precision=4, suppress=True)
print("eigenvector :", stationary_eig(A))
print("linear solve:", stationary_solve(A))
print("power A^100 :", stationary_power(A))
print("pi A        :", stationary_solve(A) @ A)
```

All three agree. The last line shows that $\boldsymbol{\pi}\mathbf{A}$ gives back $\boldsymbol{\pi}$, so this really is a stationary distribution.

## Does every chain settle down?

The weather chain had exactly one stationary distribution, and it got there from any starting point. Not every chain is so well behaved. Here are two that aren't.

```{figure} ../figures/fig2_4b_failure_cases.png
:alt: Left, a three-state chain where states 1 and 3 can never be left. Right, a two-state chain that alternates between its states forever
:width: 100%
```

### Irreducibility: more than one stationary distribution

In the chain on the left, states 1 and 3 are absorbing: once you're in, you never get out. Staying in state 1 forever, $(1, 0, 0)$, satisfies $\boldsymbol{\pi} = \boldsymbol{\pi}\mathbf{A}$. So does staying in state 3 forever, $(0, 0, 1)$, and so does any mix of the two. If you start in state 2, you'll get stuck in state 1 half the time and in state 3 the other half. Where you end up depends on where you start, and on luck.

The problem is that you can't get from state 1 to state 3, or back. A chain is **irreducible** if you can eventually get from any state to any other. An irreducible chain with finitely many states has exactly one stationary distribution.

### Periodicity: never settling down

The chain on the right simply switches between states 1 and 2 forever.

$$
\mathbf{A} = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}
$$

It does have a stationary distribution, $\boldsymbol{\pi} = (0.5, 0.5)$. But if you start in state 1, the probability of being there goes 1, 0, 1, 0, and so on, and never settles at 0.5. That's because the chain can only return to where it started after an even number of steps. The **period** of state $i$ is the greatest common divisor of all the step counts at which it can return.

$$
d(i) = \gcd \lbrace n \ge 1 : (\mathbf{A}^n)_{ii} > 0 \rbrace
$$

This chain has period 2. A chain whose states all have period 1 is called **aperiodic**.

:::{note}
If a state can stay where it is ($A_{ii} > 0$), its period is 1. In an irreducible chain, all states share the same period, so a single state like that makes the whole chain aperiodic.
:::

### Ergodic chains: when everything works

**If a chain with finitely many states is both irreducible and aperiodic, it has exactly one stationary distribution, and it gets there from any starting point.** A chain like this is called **ergodic**.

$$
\lim_{n \to \infty} \mathbf{p}_0 \mathbf{A}^n = \boldsymbol{\pi} \quad \text{for all } \mathbf{p}_0
$$

There's an equivalent test: for some $n$, every entry of $\mathbf{A}^n$ is positive. A transition matrix like that is called **regular**. The weather chain passes right away, since every entry of $\mathbf{A}$ itself is positive.

:::{note}
With infinitely many states, or continuous ones, irreducible and aperiodic aren't enough. The chain also has to be positive recurrent, which means the average time it takes to return is finite.
:::

## Detailed balance

Global balance only asks that the total flow into each state equal the total flow out. **Detailed balance** asks for more. For every pair of states, the flow from $i$ to $j$ has to equal the flow from $j$ back to $i$.

$$
\pi_i A_{ij} = \pi_j A_{ji} \quad \text{for all } i, j
$$

**If a distribution $\boldsymbol{\pi}$ satisfies detailed balance, it's stationary.** To see why, add up both sides over $i$. The global balance equation comes right out.

$$
\sum_i \pi_i A_{ij} = \sum_i \pi_j A_{ji} = \pi_j \sum_i A_{ji} = \pi_j
$$

It doesn't work the other way around. Our weather chain is a good example. The flow from sunny to cloudy is $0.4565 \times 0.2 \approx 0.0913$, but the flow from cloudy to sunny is $0.2826 \times 0.3 \approx 0.0848$. The totals balance at every state, yet a small current keeps circling from sunny to cloudy to rainy and back to sunny.

A chain that satisfies detailed balance is called **reversible**. Once it has reached its stationary distribution, you couldn't tell a recording of it played forward from one played backward.

```{code-cell} python
def is_detailed_balance(A, pi):
    """Check that pi_i A_ij = pi_j A_ji for every i and j."""
    F = pi[:, None] * A          # F_ij = pi_i A_ij, the flow from i to j
    return np.allclose(F, F.T)
```

Let's test the two-state chain from Section 2.3 and the weather chain.

```{code-cell} python
alpha, beta = 0.3, 0.1
A2 = np.array([[1 - alpha, alpha], [beta, 1 - beta]])
pi2 = stationary_solve(A2)
print("two-state pi:", pi2, "detailed balance:", is_detailed_balance(A2, pi2))

pi3 = stationary_solve(A)
print("weather   pi:", pi3, "detailed balance:", is_detailed_balance(A, pi3))
F = pi3[:, None] * A
print(f"flow sunny->cloudy: {F[0, 1]:.4f}  cloudy->sunny: {F[1, 0]:.4f}")
```

With only two states, there's just one route between them, so the stationary distribution always satisfies detailed balance.

Now turn the idea around. Suppose you already know which distribution $\boldsymbol{\pi}$ you want. If you design the transition rule to satisfy detailed balance, and make sure the chain is ergodic, it will settle into $\boldsymbol{\pi}$ no matter where it starts. Let it run, and you're drawing samples from the distribution you chose. That's the idea behind **Markov chain Monte Carlo (MCMC)**, and it's where [Chapter 3](../ch3/index.md) picks up.
