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

# 1.1 Bayes' Rule

**Bayes' rule** tells you how to update your belief in a hypothesis after you see something new. It takes "how likely is this observation if the hypothesis is true?" and turns it around into "how likely is the hypothesis, now that I've seen this?"

You look out the window in the morning and the street is wet. If it rained, the street would almost certainly be wet. But that's not what you want to know. You want the other direction: given a wet street, did it rain? Maybe a street-cleaning truck just went by. The answer depends on how often it rains where you live. Going from cause to effect is usually the easy part. Bayes' rule is for going from effect back to cause.

## The product and sum rules: how do we flip a conditional probability?

The **conditional probability** of $A$ given $B$ is the probability that both happen, divided by the probability of $B$.

$$
p(A \mid B) = \frac{p(A, B)}{p(B)}
$$

Rearranging gives the **product rule**, which lets us write the joint probability in two ways.

$$
p(A, B) = p(A \mid B)\,p(B) = p(B \mid A)\,p(A)
$$

**Set the two forms equal and divide by $p(B)$. Now you can get $p(A \mid B)$ from $p(B \mid A)$, and that's Bayes' rule.** The $p(B)$ on the bottom comes from the **sum rule**, which adds up every value $A$ could take.

$$
p(B) = \sum_{a} p(B \mid A = a)\,p(A = a)
$$

## Prior, likelihood, and posterior

Let $H$ be the hypothesis we care about and $y$ the data we observed. Bayes' rule becomes

$$
p(H = h \mid y) = \frac{p(y \mid H = h)\,p(H = h)}{p(y)}, \qquad p(y) = \sum_{h'} p(y \mid H = h')\,p(H = h')
$$

Each piece has a name.

| Term | Name | What it says |
| --- | --- | --- |
| $p(H)$ | Prior | How much we believe the hypothesis before seeing the data |
| $p(y \mid H)$ | Likelihood | How probable this data is if the hypothesis is true |
| $p(H \mid y)$ | Posterior | How much we believe the hypothesis after seeing the data |
| $p(y)$ | Evidence, or marginal likelihood | How probable this data is, averaged over all the hypotheses |

**The posterior is proportional to the likelihood times the prior.** The evidence is just the constant that makes everything add up to 1.

$$
\text{posterior} \propto \text{likelihood} \times \text{prior}
$$

:::{note}
We call $p(y \mid H)$ a likelihood when $y$ is fixed and we read it as a function of $H$. It isn't a probability distribution over $H$, because it doesn't have to add up to 1 across the hypotheses.
:::

## The base rate: does a positive test mean you're sick?

Suppose 1% of people have a certain disease. A test catches 90% of the people who have it, but it also comes back positive for 5% of the people who don't. You test positive. What's the chance you're actually sick?

```{code-cell} python
import numpy as np

def bayes_rule(prior, likelihood):
    """
    prior      : (K,) prior probability of each hypothesis, p(H = k)
    likelihood : (K,) probability of the observation under each one, p(y | H = k)
    Returns the posterior p(H = k | y) and the evidence p(y).
    """
    joint = np.asarray(prior) * np.asarray(likelihood)     # top: p(y | H) p(H)
    evidence = joint.sum()                                 # bottom: p(y)
    return joint / evidence, evidence
```

```{code-cell} python
prior = np.array([0.01, 0.99])            # [sick, healthy]
lik_positive = np.array([0.90, 0.05])     # chance of a positive test in each case

post, evidence = bayes_rule(prior, lik_positive)
print(f"p(positive) = {evidence:.4f}")
print(f"p(disease | positive) = {post[0]:.3f}")
```

**Even with a positive test, the chance that you're sick is only about 15%.** It's tempting to hear "the test catches 90% of cases" as "a positive result means a 90% chance of disease." But the first is $p(\text{positive} \mid \text{disease})$, and the one you want is $p(\text{disease} \mid \text{positive})$.

Counting people makes it clear. Out of 1,000 people, 10 are sick, and 9 of them test positive. Of the 990 healthy people, 5% test positive too, which is 49.5 on average. So only 9 of the 58.5 positives are real cases. The rarer the disease, the more the positives come from healthy people. How common something is to begin with is called its **base rate**, and forgetting about it is known as base rate neglect.

```{figure} ../figures/fig1_1a_base_rate.png
:alt: Out of 1000 people, 9 of the 10 sick and 49.5 of the 990 healthy test positive, so the chance of being sick after a positive test is about 0.15
:width: 90%
```

## Sequential updating: what if you take the test again?

**Use the posterior from the first test as the prior for the second.** As long as the two results are independent once we know whether you're sick, we can simply call the same function again.

```{code-cell} python
post2, _ = bayes_rule(post, lik_positive)                  # yesterday's posterior is today's prior
print(f"p(disease | two positives) = {post2[0]:.3f}")

post_neg, _ = bayes_rule(post, 1.0 - lik_positive)         # the second test comes back negative
print(f"p(disease | positive, then negative) = {post_neg[0]:.3f}")
```

A second positive takes you from 15% to 77%. A negative brings you down to 2%. Updating your belief each time data arrives is the basic move in all of Bayesian inference.

Here there were only two hypotheses, sick or healthy. Next we'll do the same calculation for a parameter that can take any value in a range.
