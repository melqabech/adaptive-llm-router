"""Bandits contextuels : le routeur n'observe que la récompense du LLM choisi (information partielle)."""
import numpy as np


class LinUCB:
    def __init__(self, d, k=3, alpha=1.0, reg=1.0):
        self.A = np.stack([np.eye(d) * reg for _ in range(k)])
        self.Ainv = np.stack([np.eye(d) / reg for _ in range(k)])
        self.b = np.zeros((k, d))
        self.alpha = alpha

    def choose(self, x, rng):
        theta = np.einsum("kij,kj->ki", self.Ainv, self.b)
        ucb = theta @ x + self.alpha * np.sqrt(np.einsum("i,kij,j->k", x, self.Ainv, x))
        return int(np.argmax(ucb + 1e-9 * rng.random(len(ucb))))

    def update(self, a, x, r):
        Ai = self.Ainv[a]
        Ax = Ai @ x
        self.Ainv[a] = Ai - np.outer(Ax, Ax) / (1 + x @ Ax)   # Sherman-Morrison
        self.b[a] += r * x


class LinTS(LinUCB):
    """Thompson Sampling linéaire (Agrawal & Goyal, 2013) : θ_k ~ N(μ_k, v² A_k⁻¹)."""
    def __init__(self, d, k=3, v=0.3, reg=1.0):
        super().__init__(d, k, 0.0, reg)
        self.v = v

    def choose(self, x, rng):
        scores = []
        for a in range(len(self.b)):
            mu = self.Ainv[a] @ self.b[a]
            L = np.linalg.cholesky(self.Ainv[a] + 1e-9 * np.eye(len(mu)))
            th = mu + self.v * L @ rng.standard_normal(len(mu))
            scores.append(th @ x)
        return int(np.argmax(scores))


class EpsGreedy(LinUCB):
    def __init__(self, d, k=3, eps=0.1, reg=1.0):
        super().__init__(d, k, 0.0, reg)
        self.eps = eps

    def choose(self, x, rng):
        if rng.random() < self.eps:
            return int(rng.integers(len(self.b)))
        theta = np.einsum("kij,kj->ki", self.Ainv, self.b)
        return int(np.argmax(theta @ x))


def simulate(policy, X, R, rng):
    """X : contextes (n x d) ; R : récompenses (n x k) — seule R[t, a_t] est révélée."""
    n = len(X)
    rewards, regrets, choices = np.zeros(n), np.zeros(n), np.zeros(n, int)
    for t in range(n):
        a = policy.choose(X[t], rng)
        policy.update(a, X[t], R[t, a])
        rewards[t], regrets[t], choices[t] = R[t, a], R[t].max() - R[t, a], a
    return rewards, regrets, choices
