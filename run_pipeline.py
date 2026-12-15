"""Pipeline Adaptive LLM Router sur les prédictions publiées par Stanford HELM Lite.

Usage : python run_pipeline.py [--fast]
1. télécharge (ou relit) les réponses de 2 familles de 3 LLM sur les mêmes requêtes ;
2. construit le jeu de routage (qualité, coût, latence par requête et par modèle) ;
3. compare références, routeurs appris, routeur binaire, bandits contextuels ; 4. analyses de sensibilité.
"""
import argparse
import json
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src import bandits as B
from src import config as C
from src import features as FE
from src import helm as H
from src import router as RT

warnings.filterwarnings("ignore")
PAL = ["#2a6f97", "#e07a5f", "#3d405b", "#81b29a", "#f2cc8f", "#9c6644", "#6d597a", "#b56576", "#577590", "#43aa8b"]
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3,
                     "font.size": 9.5, "axes.titleweight": "bold", "axes.prop_cycle": matplotlib.cycler(color=PAL)})
T0 = time.time()
R = {}
TIERS = RT.TIERS


def log(m):
    print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(C.FIG / name, bbox_inches="tight")
    plt.close(fig)


def tab(df, name):
    df.to_csv(C.TAB / f"{name}.csv", index=False)
    return df


def build_wide(long):
    """Une ligne par requête, colonnes qualité / coût / latence pour chaque taille de modèle."""
    long = long.copy()
    pin = long.model.map(lambda m: C.PRICES[m][0])
    pout = long.model.map(lambda m: C.PRICES[m][1])
    long["cost_usd"] = (long.prompt_tokens * pin + long.output_tokens * pout) / 1e6
    key = ["family", "scenario", "subset", "instance_id"]
    long = long.drop_duplicates(key + ["tier"])
    w = long.pivot_table(index=key, columns="tier", values=["quality", "cost_usd", "latency_s", "output_tokens", "prompt_tokens"], aggfunc="first")
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    q = long[long.tier == "small"].set_index(key)[["query"]]
    w = w.join(q).reset_index().dropna(subset=[f"quality_{t}" for t in TIERS] + [f"latency_s_{t}" for t in TIERS])
    return w


def matrices(w):
    return {"Q": w[[f"quality_{t}" for t in TIERS]].values.astype(float),
            "C": w[[f"cost_usd_{t}" for t in TIERS]].values.astype(float) * 1000,   # $ pour 1 000 requêtes
            "L": w[[f"latency_s_{t}" for t in TIERS]].values.astype(float)}


def sub(W, idx):
    return {k: v[idx] for k, v in W.items()}


def run_family(fam, w, fast):
    log(f"===== famille {fam} : {len(w)} requêtes =====")
    out = {}
    w = w.reset_index(drop=True)
    w["lang"] = [FE.lang(t) if s == "wmt_14" else "en" for t, s in zip(w["query"], w.scenario)]
    idx = np.arange(len(w))
    tr, te = train_test_split(idx, test_size=0.2, stratify=w.scenario, random_state=C.SEED)
    tr, va = train_test_split(tr, test_size=0.25, stratify=w.scenario.iloc[tr], random_state=C.SEED)
    W = matrices(w)
    fz = FE.PromptFeaturizer(use_task=True).fit(w["query"].iloc[tr].tolist(), w.scenario.iloc[tr].tolist())
    X = fz.transform(w["query"].tolist(), w.scenario.tolist(), w["lang"].tolist())
    fz_nt = FE.PromptFeaturizer(use_task=False).fit(w["query"].iloc[tr].tolist())
    X_nt = fz_nt.transform(w["query"].tolist(), None, w["lang"].tolist())
    Wtr, Wva, Wte = sub(W, tr), sub(W, va), sub(W, te)

    # ---------- Phase 1 : évaluation des modèles sans routeur ----------
    p1 = []
    for t_i, t in enumerate(TIERS):
        for s in sorted(w.scenario.unique()) + ["TOUS"]:
            m = (w.scenario == s).values if s != "TOUS" else np.ones(len(w), bool)
            p1.append({"family": fam, "tier": t, "scenario": s, "n": int(m.sum()), "quality": W["Q"][m, t_i].mean(), "cost_per_1k": W["C"][m, t_i].mean(),
                       "latency_s": W["L"][m, t_i].mean(), "latency_p95": np.quantile(W["L"][m, t_i], 0.95), "output_tokens": w.loc[m, f"output_tokens_{t}"].mean()})
    p1 = pd.DataFrame(p1)
    # Qui gagne ? part des requêtes où le petit modèle fait aussi bien que le grand
    out["share_small_ge_large"] = float((W["Q"][:, 0] >= W["Q"][:, 2] - 1e-9).mean())
    out["share_medium_ge_large"] = float((W["Q"][:, 1] >= W["Q"][:, 2] - 1e-9).mean())
    out["oracle_quality"] = float(W["Q"].max(1).mean())

    # ---------- Phases 2-4 : routeurs ----------
    rng = np.random.default_rng(C.SEED)
    qr = RT.QualityRouter("lgbm").fit(X.iloc[tr], Wtr)
    qr_lin = RT.QualityRouter("ridge").fit(X.iloc[tr], Wtr)
    qr_nt = RT.QualityRouter("lgbm").fit(X_nt.iloc[tr], Wtr)
    parts_va, parts_te = qr.predict_parts(X.iloc[va]), qr.predict_parts(X.iloc[te])
    parts_lin_va, parts_lin_te = qr_lin.predict_parts(X.iloc[va]), qr_lin.predict_parts(X.iloc[te])
    parts_nt_va, parts_nt_te = qr_nt.predict_parts(X_nt.iloc[va]), qr_nt.predict_parts(X_nt.iloc[te])
    from sklearn.metrics import mean_absolute_error, roc_auc_score
    qual_pred = [{"family": fam, "tier": t, "mae_quality": mean_absolute_error(Wte["Q"][:, k], parts_te[0][:, k]),
                  "mae_constant": mean_absolute_error(Wte["Q"][:, k], np.full(len(te), Wtr["Q"][:, k].mean())),
                  "auc_correct": roc_auc_score(Wte["Q"][:, k] >= 0.5, parts_te[0][:, k]) if 0 < (Wte["Q"][:, k] >= 0.5).mean() < 1 else np.nan}
                 for k, t in enumerate(TIERS)]
    curves, rows = [], []
    lam_grid = np.r_[0, np.logspace(-3, 1.5, 40)]
    for lam in lam_grid:
        for name, (pv, pt) in {"routeur qualité (LightGBM)": (parts_va, parts_te), "routeur qualité (ridge)": (parts_lin_va, parts_lin_te),
                               "routeur qualité sans catégorie": (parts_nt_va, parts_nt_te)}.items():
            ch = np.argmax(RT.utility(*pt, lam, 0.0), 1)
            curves.append({"family": fam, "strategy": name, "param": lam, **RT.evaluate_choice(ch, Wte)})
        ch_or = np.argmax(RT.utility(Wte["Q"], Wte["C"], Wte["L"], lam, 0.0), 1)
        curves.append({"family": fam, "strategy": "oracle", "param": lam, **RT.evaluate_choice(ch_or, Wte)})
    br = RT.BinaryRouter().fit(X.iloc[tr], Wtr)
    for thr in np.linspace(0, 1, 41):
        curves.append({"family": fam, "strategy": "routeur binaire petit/grand (style RouteLLM)", "param": thr, **RT.evaluate_choice(br.route(X.iloc[te], thr), Wte)})
    cuts = np.quantile([len(t) for t in w["query"].iloc[tr]], [0.33, 0.66])
    for name, ch in RT.baselines(Wte, w.scenario.iloc[te].values, rng).items():
        rows.append({"family": fam, "strategy": name, **RT.evaluate_choice(ch, Wte)})
    rows.append({"family": fam, "strategy": "Rule-based (longueur)", **RT.evaluate_choice(RT.rule_length(w["query"].iloc[te].tolist(), cuts), Wte)})
    curves = pd.DataFrame(curves)

    # Objectif expérimental : coût minimal sous contrainte de rétention ≥ 95 % (λ choisi sur la validation)
    op = {}
    for name, (pv, pt) in {"routeur qualité (LightGBM)": (parts_va, parts_te), "routeur qualité (ridge)": (parts_lin_va, parts_lin_te),
                           "routeur qualité sans catégorie": (parts_nt_va, parts_nt_te)}.items():
        best_lam = 0.0
        for lam in lam_grid:
            ev = RT.evaluate_choice(np.argmax(RT.utility(*pv, lam, 0.0), 1), Wva)
            if ev["quality_retention"] >= C.QUALITY_RETENTION:
                best_lam = lam
        ch = np.argmax(RT.utility(*pt, best_lam, 0.0), 1)
        op[name] = best_lam
        rows.append({"family": fam, "strategy": f"{name} @ rétention 95 %", "lambda": best_lam, **RT.evaluate_choice(ch, Wte)})
    best_thr = 1.0
    for thr in np.linspace(1, 0, 41):
        if RT.evaluate_choice(br.route(X.iloc[va], thr), Wva)["quality_retention"] >= C.QUALITY_RETENTION:
            best_thr = thr
            break
    rows.append({"family": fam, "strategy": "routeur binaire (style RouteLLM) @ rétention 95 %", "lambda": best_thr, **RT.evaluate_choice(br.route(X.iloc[te], best_thr), Wte)})

    # Classifieurs de la « meilleure utilité » (λ choisi ci-dessus pour le routeur LightGBM, γ = 0)
    lam_c = op["routeur qualité (LightGBM)"]
    best_tr = np.argmax(RT.utility(Wtr["Q"], Wtr["C"], Wtr["L"], lam_c, 0.0), 1)
    best_te = np.argmax(RT.utility(Wte["Q"], Wte["C"], Wte["L"], lam_c, 0.0), 1)
    clf_rows = []
    for name, clf in RT.classifiers().items():
        pred = RT.fit_classifier(clf, X.iloc[tr], best_tr)(X.iloc[te])
        ev = RT.evaluate_choice(pred, Wte)
        u = RT.utility(Wte["Q"], Wte["C"], Wte["L"], lam_c, 0.0)
        i = np.arange(len(te))
        clf_rows.append({"family": fam, "strategy": f"classifieur {name}", "lambda": lam_c, **ev, "routing_accuracy": float((pred == best_te).mean()),
                         "utility": float(u[i, pred].mean()), "utility_oracle": float(u.max(1).mean())})
        rows.append({"family": fam, "strategy": f"classifieur {name} (λ = {lam_c:.3g})", "lambda": lam_c, **ev})
    pred_q = np.argmax(RT.utility(*parts_te, lam_c, 0.0), 1)
    u = RT.utility(Wte["Q"], Wte["C"], Wte["L"], lam_c, 0.0)
    clf_rows.append({"family": fam, "strategy": "routeur qualité (LightGBM)", "lambda": lam_c, **RT.evaluate_choice(pred_q, Wte),
                     "routing_accuracy": float((pred_q == best_te).mean()), "utility": float(u[np.arange(len(te)), pred_q].mean()), "utility_oracle": float(u.max(1).mean())})
    rows.append({"family": fam, "strategy": "Oracle (borne supérieure)", **RT.evaluate_choice(np.argmax(Wte["Q"] - 1e-6 * Wte["C"], 1), Wte)})
    strat = pd.DataFrame(rows)

    # ---------- Sensibilité à (λ, γ) ----------
    sens = []
    for lam in C.LAMBDA_GRID:
        for gam in C.GAMMA_GRID:
            ch = np.argmax(RT.utility(*parts_te, lam / 100, gam), 1)
            sens.append({"family": fam, "lambda": lam / 100, "gamma": gam, **RT.evaluate_choice(ch, Wte)})
    sens = pd.DataFrame(sens)

    # ---------- Par catégorie et requêtes en français ----------
    ch = np.argmax(RT.utility(*parts_te, op["routeur qualité (LightGBM)"], 0.0), 1)
    per_task = []
    for s in sorted(w.scenario.unique()):
        m = (w.scenario.iloc[te] == s).values
        ev = RT.evaluate_choice(ch[m], sub(Wte, m))
        per_task.append({"family": fam, "scenario": s, "n_test": int(m.sum()), **ev, "q_small": Wte["Q"][m, 0].mean(), "q_large": Wte["Q"][m, 2].mean()})
    fr = (w["lang"].iloc[te] == "fr").values
    if fr.sum() > 10:
        ev = RT.evaluate_choice(ch[fr], sub(Wte, fr))
        per_task.append({"family": fam, "scenario": "requêtes en français (WMT fr→en)", "n_test": int(fr.sum()), **ev, "q_small": Wte["Q"][fr, 0].mean(), "q_large": Wte["Q"][fr, 2].mean()})
    per_task = pd.DataFrame(per_task)

    # ---------- Phase 5 : bandits contextuels ----------
    lam_b = op["routeur qualité (LightGBM)"]
    Rw = RT.utility(W["Q"], W["C"], W["L"], lam_b, 0.0)
    feats_b = X[[c for c in X.columns if not c.startswith("emb_")]].values
    emb_b = X[[c for c in X.columns if c.startswith("emb_")] + [c for c in X.columns if c.startswith("task_")]].values
    sc = StandardScaler().fit(feats_b[tr])
    Xb = np.c_[np.ones(len(X)), sc.transform(feats_b)]
    sc2 = StandardScaler().fit(emb_b[tr])
    Xe = np.c_[np.ones(len(X)), sc2.transform(emb_b)]
    stream = np.r_[tr, va, te]  # flux en ligne (ordre aléatoire répété)
    reps = 2 if fast else 5
    b_rows, curves_b = [], {}
    for rep in range(reps):
        r_ = np.random.default_rng(rep)
        order = r_.permutation(stream)
        pols = {"LinUCB (α = 0,5)": (B.LinUCB(Xb.shape[1], alpha=0.5), Xb), "LinUCB (α = 2)": (B.LinUCB(Xb.shape[1], alpha=2.0), Xb),
                "Thompson Sampling linéaire": (B.LinTS(Xb.shape[1], v=0.2), Xb), "ε-greedy (ε = 0,1)": (B.EpsGreedy(Xb.shape[1], eps=0.1), Xb),
                "LinUCB sur embeddings": (B.LinUCB(Xe.shape[1], alpha=0.5), Xe)}
        for name, (pol, Z) in pols.items():
            rew, reg, chs = B.simulate(pol, Z[order], Rw[order], r_)
            b_rows.append({"family": fam, "policy": name, "rep": rep, "mean_reward": rew.mean(), "mean_reward_last_25pct": rew[-len(rew) // 4:].mean(),
                           "cum_regret": reg.sum(), "share_large": (chs == 2).mean(), "quality": W["Q"][order, chs].mean(), "cost_per_1k": W["C"][order, chs].mean()})
            if rep == 0:
                curves_b[name] = np.cumsum(reg)
        for name, ch_fix in (("Always Large", np.full(len(order), 2)), ("Always Small", np.zeros(len(order), int))):
            reg = Rw[order].max(1) - Rw[order, ch_fix]
            b_rows.append({"family": fam, "policy": name, "rep": rep, "mean_reward": Rw[order, ch_fix].mean(), "mean_reward_last_25pct": Rw[order, ch_fix][-len(order) // 4:].mean(),
                           "cum_regret": reg.sum(), "share_large": float((ch_fix == 2).mean()), "quality": W["Q"][order, ch_fix].mean(), "cost_per_1k": W["C"][order, ch_fix].mean()})
            if rep == 0:
                curves_b[name] = np.cumsum(reg)
    # référence hors ligne (information complète sur l'entraînement)
    ch_off = np.argmax(RT.utility(*qr.predict_parts(X.iloc[te]), lam_b, 0.0), 1)
    b_rows.append({"family": fam, "policy": "routeur hors ligne (information complète, test)", "rep": 0, "mean_reward": Rw[te, ch_off].mean(),
                   "mean_reward_last_25pct": np.nan, "cum_regret": np.nan, "share_large": (ch_off == 2).mean(), "quality": Wte["Q"][np.arange(len(te)), ch_off].mean(), "cost_per_1k": Wte["C"][np.arange(len(te)), ch_off].mean()})
    bandit = pd.DataFrame(b_rows)
    # Non-stationnarité : la composition des requêtes change à mi-parcours (raisonnement → questions factuelles)
    hard = w.scenario.isin(["gsm", "math", "legalbench", "med_qa"]).values
    order2 = np.r_[np.random.default_rng(9).permutation(np.where(hard)[0]), np.random.default_rng(9).permutation(np.where(~hard)[0])]
    shift_curves = {}
    for name, pol, Z in (("LinUCB (α = 0,5)", B.LinUCB(Xb.shape[1], alpha=0.5), Xb), ("ε-greedy (ε = 0,1)", B.EpsGreedy(Xb.shape[1], eps=0.1), Xb)):
        rew, reg, chs = B.simulate(pol, Z[order2], Rw[order2], np.random.default_rng(0))
        shift_curves[name] = pd.Series(chs == 2).rolling(300, min_periods=50).mean().values

    out.update({"n_queries": len(w), "split": {"train": len(tr), "valid": len(va), "test": len(te)}, "lambda_retention95": op, "binary_thr_retention95": best_thr})
    plots = {"curves": curves, "strat": strat, "curves_b": curves_b, "shift_curves": shift_curves, "n_hard": int(hard.sum())}
    joblib.dump({"featurizer": fz, "router": qr, "lambda": op["routeur qualité (LightGBM)"], "tiers": TIERS, "models": C.FAMILIES[fam]["models"],
                 "prices": {t: C.PRICES[m] for t, m in C.FAMILIES[fam]["models"].items()}}, C.MODELS / f"router_{fam}.joblib", compress=3)
    w.iloc[te][["scenario", "subset", "instance_id", "query"] + [f"quality_{t}" for t in TIERS] + [f"cost_usd_{t}" for t in TIERS] + [f"latency_s_{t}" for t in TIERS]].assign(family=fam).to_parquet(C.PROC / f"test_queries_{fam}.parquet")
    return p1, strat, curves, pd.DataFrame(clf_rows), sens, per_task, bandit, pd.DataFrame(qual_pred), out, plots


def main(fast):
    pq = C.PROC / "helm_long.parquet"
    long = pd.read_parquet(pq) if pq.exists() else H.download_all()
    long = long[long.train_trial == 0]
    R["data"] = {"rows": len(long), "by_family_tier": long.groupby(["family", "tier", "model"]).size().reset_index().to_dict("records"),
                 "scenarios": long.groupby("scenario").instance_id.nunique().to_dict()}
    outs = {k: [] for k in ("p1", "strat", "curves", "clf", "sens", "task", "bandit", "qp")}
    plots = {}
    for fam in C.FAMILIES:
        w = build_wide(long[long.family == fam])
        res = run_family(fam, w, fast)
        for k, v in zip(outs, res[:8]):
            outs[k].append(v)
        R[fam] = res[8]
        plots[fam] = res[9]
    names = {"p1": "phase1_models_by_scenario", "strat": "strategies_test", "curves": "cost_quality_curves", "clf": "classifier_routers",
             "sens": "utility_sensitivity", "task": "routing_by_task", "bandit": "bandits", "qp": "quality_prediction"}
    T = {k: tab(pd.concat(v), names[k]) for k, v in outs.items()}
    R["strategies"] = T["strat"].round(4).to_dict("records")
    R["bandits"] = T["bandit"].groupby(["family", "policy"]).mean(numeric_only=True).round(4).reset_index().to_dict("records")
    R["classifiers"] = T["clf"].round(4).to_dict("records")

    # ---------- Figures ----------
    p1 = T["p1"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
    for a, fam in zip(ax, C.FAMILIES):
        d = p1[(p1.family == fam) & (p1.scenario != "TOUS")].pivot(index="scenario", columns="tier", values="quality")[TIERS]
        d.plot(kind="barh", ax=a, color=PAL[:3])
        tot = p1[(p1.family == fam) & (p1.scenario == "TOUS")].set_index("tier")
        a.set_title(f"{fam} — qualité par tâche (coût / 1 000 req. : " + ", ".join(f"{t} {tot.loc[t, 'cost_per_1k']:.2f} $" for t in TIERS) + ")", fontsize=8.5)
        a.set_xlabel("qualité (métrique officielle HELM)")
    save(fig, "01_models_by_task.png")

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for a, fam in zip(ax, C.FAMILIES):
        cv, st = plots[fam]["curves"], plots[fam]["strat"]
        for k, s in enumerate(["routeur qualité (LightGBM)", "routeur qualité sans catégorie", "routeur binaire petit/grand (style RouteLLM)", "oracle"]):
            d = cv[cv.strategy == s].sort_values("cost_per_1k")
            a.plot(d.cost_per_1k, d.quality, "-", lw=1.6, color=PAL[k], label=s, ls="--" if s == "oracle" else "-")
        for k, (_, r) in enumerate(st[st.strategy.isin(["Always Small", "Always Medium", "Always Large", "Random", "Rule-based (catégorie)", "Rule-based (longueur)"])].iterrows()):
            a.scatter(r.cost_per_1k, r.quality, s=45, marker="s", color=PAL[4 + k % 6], zorder=3, label=r.strategy)
        ql = st[st.strategy == "Always Large"].quality.iloc[0]
        a.axhline(0.95 * ql, color="grey", ls=":", lw=1, label="95 % de la qualité du grand modèle")
        a.set_xscale("log")
        a.set(xlabel="Coût moyen ($ pour 1 000 requêtes, échelle log)", ylabel="Qualité moyenne (test)", title=f"Frontière coût-qualité — {fam}")
        a.legend(fontsize=6.5, loc="lower right")
    save(fig, "02_cost_quality_frontier.png")

    sens = T["sens"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for a, fam in zip(ax, C.FAMILIES):
        d = sens[(sens.family == fam) & (sens.gamma == 0)]
        a.plot(d["lambda"], d.quality_retention, "o-", label="rétention de qualité")
        a.plot(d["lambda"], d.cost_saving, "s-", label="économie vs Always Large")
        a.plot(d["lambda"], d.share_large, "^-", label="part routée au grand modèle")
        a.set_xscale("symlog", linthresh=0.005)
        a.set(xlabel="λ (poids du coût)", title=f"Sensibilité à λ — {fam} (γ = 0)")
        a.legend(fontsize=7.5)
    save(fig, "03_lambda_sensitivity.png")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for a, fam in zip(ax, C.FAMILIES):
        for name, cr in plots[fam]["curves_b"].items():
            a.plot(cr, lw=1.3, label=name)
        a.set(xlabel="requêtes traitées (flux en ligne)", ylabel="regret cumulé (utilité)", title=f"Bandits contextuels — {fam}")
        a.legend(fontsize=7)
    save(fig, "04_bandits_regret.png")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    fam0 = list(C.FAMILIES)[0]
    for name, s in plots[fam0]["shift_curves"].items():
        ax.plot(s, label=name)
    ax.axvline(plots[fam0]["n_hard"], color="k", ls=":")
    ax.set(xlabel="requêtes", ylabel="part routée au grand modèle (moyenne mobile 300)", title=f"Adaptation à un changement de trafic — {fam0}")
    ax.text(plots[fam0]["n_hard"] * 1.02, 0.9, "raisonnement → questions\nfactuelles / traduction", fontsize=7.5)
    ax.legend(fontsize=8)
    save(fig, "05_bandit_nonstationary.png")

    rt = T["task"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4))
    for a, fam in zip(ax, C.FAMILIES):
        d = rt[rt.family == fam].set_index("scenario")
        d[["share_small", "share_medium", "share_large"]].plot(kind="barh", stacked=True, ax=a, color=PAL[:3])
        a.set(xlabel="répartition des requêtes (test)", title=f"Décisions du routeur par tâche — {fam} (rétention 95 %)")
        a.legend(["Small", "Medium", "Large"], fontsize=7)
    save(fig, "06_routing_by_task.png")
    R["runtime_s"] = round(time.time() - T0, 1)
    (C.ROOT / "reports" / "results.json").write_text(json.dumps(R, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log("Terminé")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    main(ap.parse_args().fast)
