# 5.3 Coordinate Ascent Variational Inference

**Coordinate ascent variational inference (CAVI)** goes through the mean-field factors $q_j$ one at a time. For each, it keeps the others fixed and makes the update that raises the ELBO the most.

Think of several people editing a shared document. They take turns, and each one improves their own section as much as they can while leaving the rest alone. The document gets a little better with every round, and they stop when nobody has anything left to fix. It's a lot like [Gibbs sampling](../ch3/gibbs-sampling.md). Gibbs draws a new *sample* for one variable at a time, and CAVI updates the *distribution* of one variable at a time.

## What's the best update for one factor?

Start with $q(\mathbf{z}) = \prod_j q_j(\mathbf{z}_j)$, and hold everything fixed except one factor, $q_j$. The ELBO, as a function of $q_j$, is

$$
\mathcal{L}(q_j) = \int q_j(\mathbf{z}_j)\,\mathbb{E}_{-j}\big[\log p(\mathbf{x}, \mathbf{z})\big]\,d\mathbf{z}_j - \int q_j(\mathbf{z}_j)\log q_j(\mathbf{z}_j)\,d\mathbf{z}_j + \text{const}
$$

Here $\mathbb{E}_{-j}$ is the expectation over all the factors except $q_j$. This has the form of a negative KL divergence between $q_j$ and a distribution proportional to $\exp(\mathbb{E}_{-j}[\log p])$, so it's largest when the two are the same. **That gives us the best $q_j$.**

$$
\log q_j^\star(\mathbf{z}_j) = \mathbb{E}_{-j}\big[\log p(\mathbf{x}, \mathbf{z})\big] + \text{const}
$$

In words: write down the log of the joint, then average over every variable except $\mathbf{z}_j$, using the current $q$. We never said what kind of distribution $q_j$ should be. This formula decides it for us.

### The algorithm

1. Initialize every $q_j$.
2. For $j = 1, \dots, J$, update $q_j$ with the formula above.
3. Repeat step 2 until the ELBO stops going up.

**No update ever lowers the ELBO, so it's guaranteed to converge. But the ELBO isn't concave, so there's no guarantee you've found the global maximum.** People usually run it from several starting points and keep the result with the highest ELBO.

## When can you use it?

**To compute the expectation in closed form, you need the full conditional of each variable to be in the exponential family.** The typical case is a model built from [conjugate priors](../ch1/conjugate-priors.md), and such models are called **conditionally conjugate**. They're more or less the same models where Gibbs sampling is easy. For them, $q_j^\star$ is the same type of distribution as the full conditional, and an update just means computing a few parameters.

For a model without that structure, such as a neural network, CAVI won't work, and we'll need [gradients](gradient-based-vi.md). But first, let's derive the updates for a [simple example](cavi-gaussian.md).

:::{note}
When you put distributions on all of a model's parameters, variational inference is sometimes called **variational Bayes (VB)**. In this book, we'll just say variational inference.
:::
