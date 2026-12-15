"""Stratégies de routage : références, classifieur de la meilleure utilité, prédicteurs de qualité par modèle,
routeur binaire (style RouteLLM) et oracle."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from . import config as C

TIERS = ["small", "medium", "large"]


def utility(Q, Cost, Lat, lam, gam):
    """U(q, m) = Q − λ·C − γ·L ; C en dollars pour 1 000 requêtes, L en secondes."""
    return Q - lam * Cost - gam * Lat


def evaluate_choice(choice, W):
    """choice : indice de tier par requête ; W : dict de matrices (n x 3) Q, C, L."""
    i = np.arange(len(choice))
    q, c, l = W["Q"][i, choice], W["C"][i, choice], W["L"][i, choice]
    qL, cL = W["Q"][:, 2].mean(), W["C"][:, 2].mean()
    return {"quality": q.mean(), "cost_per_1k": c.mean(), "latency_s": l.mean(), "latency_p95": np.quantile(l, 0.95),
            "quality_retention": q.mean() / qL, "cost_saving": 1 - c.mean() / cL,
            "share_small": (choice == 0).mean(), "share_medium": (choice == 1).mean(), "share_large": (choice == 2).mean()}


def baselines(W, task, rng):
    n = len(task)
    rule_map = {"gsm": 2, "math": 2, "med_qa": 1, "legalbench": 1, "mmlu": 1, "narrative_qa": 0, "natural_qa": 0, "wmt_14": 0, "commonsense": 0}
    rule = np.array([rule_map.get(t, 1) for t in task])
    return {"Always Small": np.zeros(n, int), "Always Medium": np.ones(n, int), "Always Large": np.full(n, 2),
            "Random": rng.integers(0, 3, n), "Rule-based (catégorie)": rule}


def rule_length(texts, cuts):
    L = np.array([len(t or "") for t in texts])
    return np.digitize(L, cuts)


class QualityRouter:
    """Approche « prédire puis optimiser » : un modèle de qualité par LLM (+ coût et latence attendus),
    puis argmax de l'utilité prédite. Un seul apprentissage couvre tous les compromis (λ, γ)."""

    def __init__(self, kind="lgbm"):
        self.kind = kind

    def fit(self, X, W):
        self.q, self.c, self.l = [], [], []
        for m in range(3):
            if self.kind == "lgbm":
                qm = LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.7, verbose=-1, random_state=C.SEED)
            else:
                from sklearn.linear_model import RidgeCV
                qm = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 11)))
            self.q.append(qm.fit(X, W["Q"][:, m]))
            self.c.append(LGBMRegressor(n_estimators=300, learning_rate=0.05, verbose=-1, random_state=C.SEED).fit(X, np.log(W["C"][:, m] + 1e-6)))
            self.l.append(LGBMRegressor(n_estimators=300, learning_rate=0.05, verbose=-1, random_state=C.SEED).fit(X, np.log(W["L"][:, m] + 1e-3)))
        return self

    def predict_parts(self, X):
        Q = np.column_stack([np.clip(m.predict(X), 0, 1) for m in self.q])
        Cst = np.column_stack([np.exp(m.predict(X)) for m in self.c])
        L = np.column_stack([np.exp(m.predict(X)) for m in self.l])
        return Q, Cst, L

    def route(self, X, lam, gam, parts=None):
        Q, Cst, L = parts or self.predict_parts(X)
        return np.argmax(utility(Q, Cst, L, lam, gam), axis=1)


def classifiers():
    return {
        "logistique multinomiale": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000)),
        "random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=4, random_state=C.SEED),
        "xgboost": XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.7, n_jobs=4, random_state=C.SEED),
        "lightgbm": LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=C.SEED),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier((64,), alpha=1e-2, early_stopping=True, max_iter=400, random_state=C.SEED)),
    }


def fit_classifier(clf, X, best):
    """Cible = LLM de meilleure utilité (λ, γ fixés). Gère l'absence éventuelle d'une classe."""
    classes = np.unique(best)
    if len(classes) == 1:
        return lambda Z: np.full(len(Z), classes[0])
    remap = {c: i for i, c in enumerate(classes)}
    clf.fit(X, np.vectorize(remap.get)(best))
    return lambda Z: classes[clf.predict(Z).astype(int)]


class BinaryRouter:
    """Style RouteLLM : probabilité que le grand modèle fasse mieux que le petit ; on envoie au grand modèle
    les requêtes au-dessus d'un seuil (balayage → courbe coût/qualité)."""

    def fit(self, X, W):
        y = (W["Q"][:, 2] > W["Q"][:, 0] + 1e-9).astype(int)
        self.m = LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, verbose=-1, random_state=C.SEED).fit(X, y)
        return self

    def route(self, X, thr):
        return np.where(self.m.predict_proba(X)[:, 1] >= thr, 2, 0)
