"""Application de routage — streamlit run dashboard/app.py

Saisir un prompt : le routeur affiche le modèle choisi, sa justification, les qualités / coûts / latences prédits
et le choix des autres stratégies. Mode comparatif : requêtes du benchmark (test) avec les réponses réellement
obtenues par les trois modèles dans HELM.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402
from src.service import decide  # noqa: E402

st.set_page_config(page_title="Adaptive LLM Router", layout="wide")
st.title("Adaptive LLM Router — coût, qualité, latence")
fam = st.sidebar.selectbox("Famille de modèles", list(C.FAMILIES))
lam = st.sidebar.slider("λ (poids du coût, par $ / 1 000 requêtes)", 0.0, 0.5, float(decide("x", None, fam)["lambda"]), 0.005)
gam = st.sidebar.slider("γ (poids de la latence, par seconde)", 0.0, 0.05, 0.0, 0.005)
task = st.sidebar.selectbox("Catégorie (facultative)", [None] + list(C.QUALITY_METRIC))

t1, t2, t3 = st.tabs(["Router un prompt", "Mode comparatif (benchmark)", "Résultats"])
with t1:
    prompt = st.text_area("Prompt", "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?")
    if st.button("Router"):
        d = decide(prompt, task, fam, lam, gam)
        st.success(f"Modèle choisi : **{d['chosen_model']}** ({d['chosen_tier']})")
        st.write("Justification :", "; ".join(d["justification"]))
        st.dataframe(pd.DataFrame(d["predicted"]), use_container_width=True)
        st.write("Autres stratégies :", d["alternatives"])
        st.caption("La réponse n'est pas générée ici (aucune clé d'API). Brancher l'appel du modèle choisi dans api/main.py.")
with t2:
    tq = pd.read_parquet(ROOT / "data" / "processed" / f"test_queries_{fam}.parquet")
    sc = st.selectbox("Tâche", sorted(tq.scenario.unique()))
    row = tq[tq.scenario == sc].sample(1, random_state=st.number_input("graine", 0, 10_000, 0)).iloc[0]
    st.code(row["query"][:3000])
    d = decide(row["query"], sc, fam, lam, gam)
    st.success(f"Le routeur choisit : {d['chosen_tier']}")
    st.dataframe(pd.DataFrame({t: {"qualité observée": row[f"quality_{t}"], "coût ($)": row[f"cost_usd_{t}"], "latence (s)": row[f"latency_s_{t}"]}
                               for t in ("small", "medium", "large")}).T, use_container_width=True)
with t3:
    T = ROOT / "reports" / "tables"
    s = pd.read_csv(T / "strategies_test.csv")
    st.dataframe(s[s.family == fam].round(4), use_container_width=True)
    cv = pd.read_csv(T / "cost_quality_curves.csv")
    st.plotly_chart(px.line(cv[cv.family == fam].sort_values("cost_per_1k"), x="cost_per_1k", y="quality", color="strategy", log_x=True,
                            title="Frontière coût-qualité (test)"), use_container_width=True)
    st.dataframe(pd.read_csv(T / "bandits.csv").query("family == @fam").groupby("policy").mean(numeric_only=True).round(4))
