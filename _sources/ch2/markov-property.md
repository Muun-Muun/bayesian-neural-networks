# 2.1 The Markov Property

A process has the **Markov property** if the present tells you everything you need to predict the future. Once you know the current state, the past has nothing to add.

If you want to guess tomorrow's weather, the most useful thing to know is today's. If it's raining now, tomorrow will probably be gray too. If it's sunny, there's a good chance it stays that way. You could dig up records for the whole past month, but once you know what today looks like, they won't improve your guess by much. The Markov property turns that intuition into probability.

## The Markov assumption: is the present really enough?

Let $x_t$ be the state of a system at time $t$, and let $x_{1:t} = (x_1, x_2, \dots, x_t)$ be its history up to now. **If the current state $x_t$ already holds everything that matters for the future, the earlier history $x_{1:t-1}$ can't tell us anything more.** We then say that $x_t$ is a **sufficient statistic** of the past, and we can write

$$
p(x_{t+\tau} \mid x_t, x_{1:t-1}) = p(x_{t+\tau} \mid x_t), \qquad \tau \ge 1
$$

On the left, we predict the future knowing the present and the past. On the right, we know only the present. The two are equal, so knowing the past doesn't change the prediction. This is the **Markov assumption**.

### Conditional independence: the past still matters

It's easy to misread this as "the past has no effect on the future." It does have an effect. Last week's weather shaped this week's, and this week's shaped today's. The Markov property says that all of that influence is already contained in the present state. In probability, we call this conditional independence.

$$
x_{t+\tau} \perp x_{1:t-1} \mid x_t
$$

In words: given the present $x_t$, the future and the past are independent.

```{figure} ../figures/fig2_1a_conditional_independence.png
:alt: A chain from the past states through the present state to the future state, with the past reaching the future only through the present
:width: 90%
```

## It depends on what you call the state

Picture a ball rolling across a frictionless floor. If the state is only the ball's position, the Markov property fails. Knowing where the ball is now doesn't tell you which way it's going or how fast. To work that out, you'd need its previous position as well.

Now let the state be the position and the velocity together. That's enough to work out where the ball will be next, and you can forget its history. So whether the Markov property holds isn't only about the system. **It depends on whether you've put enough information into the state.**

```{figure} ../figures/fig2_1b_rolling_ball.png
:alt: With position only, the ball could go either way. With position and velocity, the next position is determined
:width: 100%
```

## Do we have to check every future step?

The definition asks for the equation to hold for every $\tau \ge 1$. **In practice, it's enough to check a single step ahead, as long as that holds at every time $t$.**

$$
p(x_{t+1} \mid x_{1:t}) = p(x_{t+1} \mid x_t)
$$

Take $\tau = 2$. To get two steps ahead, you have to pass through some state $x_{t+1}$ in between, so we add up all the possibilities for it.

$$
\begin{aligned}
p(x_{t+2} \mid x_{1:t})
&= \sum_{x_{t+1}} p(x_{t+2} \mid x_{t+1}, x_{1:t})\, p(x_{t+1} \mid x_{1:t}) \\
&= \sum_{x_{t+1}} p(x_{t+2} \mid x_{t+1})\, p(x_{t+1} \mid x_t) \\
&= p(x_{t+2} \mid x_t)
\end{aligned}
$$

All we did was use the one-step assumption twice on the second line, and the past $x_{1:t-1}$ dropped out. Repeat the argument, and the same goes for three steps, four steps, and so on.

```{figure} ../figures/fig2_1c_two_step.png
:alt: Two steps from the present state to a later state, passing through each of three possible middle states
:width: 75%
```

:::{note}
Joining steps together by adding up every state in between will come back in [Section 2.3](transition-matrix.md), where it's called the Chapman–Kolmogorov equation.
:::

Once we accept the Markov assumption, the probability of a long sequence becomes much simpler to write. What we get is a [Markov chain](markov-chain.md).

:::{admonition} Watch the video
:class: tip
[Markov Property: Do We Need the Past to Predict the Future?](https://youtu.be/Zztuk_WfVHI)
:::
