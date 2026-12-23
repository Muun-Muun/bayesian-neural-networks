"""Shared functions for Chapter 5: logistic regression data, log joint, and Adam."""
import numpy as np

def make_logistic_data(N=40, seed=5):
    """Logistic regression data with 2D inputs (no bias). The true weights are (2, -1)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N, 2))
    y = (rng.uniform(size=N) < 1 / (1 + np.exp(-X @ np.array([2.0, -1.0])))).astype(float)
    return X, y

def log_joint(W, X, y, prior_var=4.0):
    """log p(y, w) = log likelihood + log prior. W has shape (S, 2), so it handles many samples at once."""
    logits = W @ X.T
    loglik = np.sum(y * logits - np.logaddexp(0, logits), axis=1)
    return loglik - 0.5 * np.sum(W**2, axis=1) / prior_var - np.log(2 * np.pi * prior_var)

def grad_log_joint(W, X, y, prior_var=4.0):
    p = 1 / (1 + np.exp(-(W @ X.T)))
    return (y - p) @ X - W / prior_var

class Adam:
    def __init__(self, lr=0.05, b1=0.9, b2=0.999):
        self.lr, self.b1, self.b2, self.m, self.v, self.t = lr, b1, b2, 0.0, 0.0, 0
    def step(self, g):
        """Return the update for a step uphill along the gradient g."""
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g**2
        return self.lr * (self.m / (1 - self.b1**self.t)) / (np.sqrt(self.v / (1 - self.b2**self.t)) + 1e-8)
