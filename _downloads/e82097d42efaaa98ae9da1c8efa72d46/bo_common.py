"""Shared functions for Chapter 6: objective, GP surrogate, and the optimization loop."""
import numpy as np

def forrester(x):
    """The objective to maximize. On [0, 1], the global maximum is 6.02, near x = 0.757."""
    return -(6 * x - 2) ** 2 * np.sin(12 * x - 4)

def rbf(A, B, ell):
    d2 = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1)
    return np.exp(-0.5 * d2 / ell**2)

def gp_predict(X, y, Xs, ell=0.15, noise_var=1e-6, full_cov=False):
    """Standardize the observations, then return the GP posterior mean and standard deviation (or covariance matrix)."""
    m0, s0 = y.mean(), y.std() + 1e-9
    L = np.linalg.cholesky(rbf(X, X, ell) + noise_var * np.eye(len(X)))
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, (y - m0) / s0))
    Ks = rbf(X, Xs, ell)
    V = np.linalg.solve(L, Ks)
    mean = m0 + s0 * (Ks.T @ alpha)
    if full_cov:
        return mean, s0**2 * (rbf(Xs, Xs, ell) - V.T @ V)
    return mean, s0 * np.sqrt(np.maximum(1 - np.sum(V**2, axis=0), 0))

def bayes_opt(f, grid, rule, n_init=3, n_iter=12, seed=0):
    """Sequential model-based optimization. Evaluate the grid point with the highest score from rule next."""
    rng = np.random.default_rng(seed)
    idx = list(rng.choice(len(grid), n_init, replace=False))      # the first few points are random
    y = [f(*grid[i]) for i in idx]
    for t in range(n_iter):
        score = np.array(rule(grid[idx], np.array(y), grid, rng), dtype=float)
        score[idx] = -np.inf                                      # skip points we've already evaluated
        j = int(np.argmax(score))
        idx.append(j)
        y.append(f(*grid[j]))
    return grid[idx], np.array(y)

def acq_rule(acq, **gp_kw):
    """Turn an acquisition function acq(mean, std, best) into a rule for bayes_opt."""
    def rule(X, y, grid, rng):
        mean, std = gp_predict(X, y, grid, **gp_kw)
        return acq(mean, std, y.max())
    return rule

def random_rule(X, y, grid, rng):
    return rng.random(len(grid))

def simple_regret(y, f_max):
    """Gap between the true maximum and the best value so far, after each evaluation."""
    return f_max - np.maximum.accumulate(y)

def gp_sample(X, y, grid, rng, n=1, **gp_kw):
    """Draw n functions on the grid from the GP posterior."""
    mean, cov = gp_predict(X, y, grid, full_cov=True, **gp_kw)
    L = np.linalg.cholesky(cov + 1e-6 * np.eye(len(grid)))
    return mean + (L @ rng.standard_normal((len(grid), n))).T
