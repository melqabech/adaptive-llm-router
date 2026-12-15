"""Décision de routage pour un prompt (utilisée par l'API FastAPI et l'application Streamlit)."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config as C
from . import features as FE
from .router import TIERS, utility

_CACHE = {}


def load(family="llama31"):
    if family not in _CACHE:
        _CACHE[family] = joblib.load(C.MODELS / f"router_{family}.joblib")
    return _CACHE[family]


def decide(prompt, task=None, family="llama31", lam=None, gam=0.0):
    art = load(family)
    lam = art["lambda"] if lam is None else lam
    tasks = [task] if task else [None]
    X = art["featurizer"].transform([prompt], tasks if task else None, [FE.lang(prompt)])
    for col in [c for c in art["router"].q[0].feature_name_ if c not in X.columns] if hasattr(art["router"].q[0], "feature_name_") else []:
        X[col] = 0
    Q, Cst, L = art["router"].predict_parts(X)
    U = utility(Q, Cst, L, lam, gam)[0]
    k = int(np.argmax(U))
    rule = {"gsm": 2, "math": 2, "med_qa": 1, "legalbench": 1, "mmlu": 1}.get(task, 0)
    h = FE.handcrafted([prompt]).iloc[0]
    why = []
    if Q[0, 0] >= Q[0, 2] - 0.05:
        why.append("qualité prédite du petit modèle proche du grand modèle")
    if h.reasoning_cues + h.n_numbers + h.math_symbols > 5:
        why.append("indices de raisonnement multi-étapes (nombres, opérateurs, « how many »)")
    if h.n_chars > 2000:
        why.append("prompt long (coût d'entrée élevé)")
    return {"family": family, "chosen_tier": TIERS[k], "chosen_model": art["models"][TIERS[k]], "lambda": lam, "gamma": gam,
            "predicted": pd.DataFrame({"tier": TIERS, "model": [art["models"][t] for t in TIERS], "quality": Q[0], "cost_per_1k_usd": Cst[0],
                                       "latency_s": L[0], "utility": U}).round(4).to_dict("records"),
            "alternatives": {"Always Small": art["models"]["small"], "Always Large": art["models"]["large"],
                             "Rule-based (catégorie)": art["models"][TIERS[rule]]},
            "justification": why or ["meilleur compromis qualité − λ·coût − γ·latence prédit"]}
