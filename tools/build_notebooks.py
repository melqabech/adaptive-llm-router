"""Notebooks de présentation. Usage : python tools/build_notebooks.py && jupyter nbconvert --execute --inplace notebooks/*.ipynb"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nbbuild import build, code, md  # noqa: E402

NB = Path(__file__).resolve().parents[1] / "notebooks"
build(NB, "01_benchmark_multi_llm.ipynb", [
    md("# 1. Benchmark multi-LLM (prédictions HELM Lite)\n\n13 021 requêtes, 9 tâches, 2 familles de 3 modèles. Qualité = métrique officielle HELM ; coût = tokens réels × prix publics."),
    code('pd.DataFrame(R["data"]["by_family_tier"])'),
    code('pd.Series(R["data"]["scenarios"], name="requêtes")'),
    code('p = tab("phase1_models_by_scenario"); p[p.scenario == "TOUS"].round(3)'),
    code('p.pivot_table(index=["family", "scenario"], columns="tier", values="quality").round(3)'),
    code('fig("01_models_by_task.png")'),
    md("Part des requêtes où le petit (moyen) modèle fait aussi bien que le grand :"),
    code('{f: (R[f]["share_small_ge_large"], R[f]["share_medium_ge_large"]) for f in ("llama31", "claude3")}'),
])
build(NB, "02_routeurs_et_references.ipynb", [
    md("# 2. Routeurs appris et stratégies de référence (test)\n\nObjectif : coût minimal avec au moins 95 % de la qualité du grand modèle (λ choisi sur la validation)."),
    code('tab("strategies_test").round(3)'),
    code('fig("02_cost_quality_frontier.png")'),
    md("## Prédire puis optimiser vs classer directement\nLes classifieurs ont une meilleure précision de routage mais une utilité plus faible : ils ignorent l'ampleur des écarts de qualité."),
    code('tab("classifier_routers").round(3)'),
    code('tab("quality_prediction").round(3)'),
    md("## Décisions par tâche et requêtes en français"),
    code('tab("routing_by_task").round(3)'),
    code('fig("06_routing_by_task.png")'),
])
build(NB, "03_sensibilite_cout_latence.ipynb", [
    md("# 3. Sensibilité aux coefficients λ (coût) et γ (latence)"),
    code('s = tab("utility_sensitivity"); s.round(3)'),
    code('fig("03_lambda_sensitivity.png")'),
])
build(NB, "04_bandits_contextuels.ipynb", [
    md("# 4. Bandits contextuels (information partielle)\n\nÀ chaque requête, le routeur choisit un modèle et n'observe que la récompense de ce modèle. Flux = toutes les requêtes dans un ordre aléatoire (5 répétitions)."),
    code('tab("bandits").groupby(["family", "policy"]).mean(numeric_only=True).round(3)'),
    code('fig("04_bandits_regret.png")'),
    code('fig("05_bandit_nonstationary.png")'),
])
print("ok")
