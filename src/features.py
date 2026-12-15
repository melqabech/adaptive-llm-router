"""Variables explicatives du prompt (disponibles avant l'appel au LLM)."""
import re

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline

try:
    from langdetect import DetectorFactory, detect
    DetectorFactory.seed = 0
except ImportError:  # pragma: no cover
    detect = None

MATH = re.compile(r"[=+\-*/^√∑∫<>]|\\frac|\\sqrt|\$")
CODE = re.compile(r"(def |class |\{|\}|;\s*$|#include|import |</?\w+>)", re.M)
REASON = re.compile(r"\b(how many|how much|calculate|compute|find|prove|solve|total|each|per|if|then|combien|calculer|trouver)\b", re.I)


def lang(text):
    if detect is None or len(text) < 20:
        return "en"
    try:
        return detect(text[:500])
    except Exception:
        return "unk"


def handcrafted(texts):
    rows = []
    for t in texts:
        t = t or ""
        words = t.split()
        nums = re.findall(r"\d+(?:\.\d+)?", t)
        rows.append({"n_chars": len(t), "n_words": len(words), "log_chars": np.log1p(len(t)),
                     "n_sentences": max(1, len(re.findall(r"[.!?](\s|$)", t))), "n_numbers": len(nums),
                     "digit_ratio": sum(c.isdigit() for c in t) / max(len(t), 1), "math_symbols": len(MATH.findall(t)),
                     "has_code": int(bool(CODE.search(t))), "n_questions": t.count("?"), "reasoning_cues": len(REASON.findall(t)),
                     "upper_ratio": sum(c.isupper() for c in t) / max(len(t), 1), "avg_word_len": np.mean([len(w) for w in words]) if words else 0.0,
                     "has_choices": int(bool(re.search(r"\n\s*[A-D][.)]\s", t)))})
    return pd.DataFrame(rows)


class PromptFeaturizer:
    """Variables simples + représentation vectorielle (TF-IDF → SVD, 64 dimensions). Les embeddings de
    modèles pré-entraînés (BERT) ne sont pas téléchargeables depuis l'environnement : LSA en substitut."""

    def __init__(self, n_components=64, use_task=True):
        self.n_components, self.use_task = n_components, use_task

    def fit(self, texts, tasks=None):
        self.lsa = make_pipeline(TfidfVectorizer(min_df=3, max_features=30000, ngram_range=(1, 2), sublinear_tf=True),
                                 TruncatedSVD(self.n_components, random_state=0)).fit(texts)
        self.tasks = sorted(set(tasks)) if tasks is not None else []
        return self

    def transform(self, texts, tasks=None, langs=None):
        h = handcrafted(texts)
        e = pd.DataFrame(self.lsa.transform(texts), columns=[f"emb_{i}" for i in range(self.n_components)])
        out = [h, e]
        if langs is not None:
            out.append(pd.DataFrame({"lang_en": (pd.Series(langs) == "en").astype(int).values, "lang_fr": (pd.Series(langs) == "fr").astype(int).values}))
        if self.use_task and tasks is not None:
            out.append(pd.DataFrame({f"task_{t}": (pd.Series(tasks) == t).astype(int).values for t in self.tasks}))
        return pd.concat(out, axis=1)
