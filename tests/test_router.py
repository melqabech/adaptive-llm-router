import numpy as np

from src import bandits as B
from src import router as RT


def W_toy():
    Q = np.array([[1, 1, 1], [0, 0, 1], [0, 1, 1]], float)
    C = np.array([[1, 5, 20], [1, 5, 20], [1, 5, 20]], float)
    L = np.ones((3, 3))
    return {"Q": Q, "C": C, "L": L}


def test_oracle_choice_with_cost():
    W = W_toy()
    ch = np.argmax(RT.utility(W["Q"], W["C"], W["L"], 0.01, 0.0), 1)
    assert list(ch) == [0, 2, 1]


def test_evaluate_choice_large_is_reference():
    W = W_toy()
    ev = RT.evaluate_choice(np.full(3, 2), W)
    assert ev["quality_retention"] == 1.0 and ev["cost_saving"] == 0.0


def test_linucb_learns_best_arm():
    rng = np.random.default_rng(0)
    X = np.c_[np.ones(2000), rng.normal(size=(2000, 2))]
    R = np.c_[0.2 + 0 * X[:, 1], 0.5 + 0.1 * X[:, 1], 0.1 + 0 * X[:, 1]]
    rew, reg, ch = B.simulate(B.LinUCB(3, alpha=0.5), X, R, rng)
    assert (ch[-500:] == 1).mean() > 0.9
