# Adaptive LLM Router : choisir le bon modèle de langage pour chaque requête

Projet de portfolio IA / optimisation. Un routeur choisit, pour chaque prompt, le LLM qui offre le meilleur compromis **qualité − λ·coût − γ·latence**, au lieu d'envoyer toutes les requêtes au modèle le plus puissant.

## Données : de vraies réponses de LLM, sans appel d'API
Construire un benchmark impose d'exécuter chaque requête sur plusieurs modèles. Plutôt que de simuler des réponses, le projet réutilise les **prédictions par instance publiées par Stanford HELM Lite** (bucket public `crfm-helm-public`) : pour chaque requête, la réponse produite, la note officielle de la tâche, le nombre de tokens et le temps d'inférence, avec un protocole identique pour tous les modèles.

| Famille (version HELM) | Small | Medium | Large | Prix ($ / M tokens, entrée / sortie) |
|---|---|---|---|---|
| **Llama 3.1** (v1.7.0, via Together) | 8B Instruct Turbo | 70B Instruct Turbo | 405B Instruct Turbo | 0,18 / 0,18 · 0,88 / 0,88 · 3,50 / 3,50 |
| **Claude 3** (v1.3.0) | Haiku | Sonnet | Opus | 0,25 / 1,25 · 3 / 15 · 15 / 75 |

**13 021 requêtes × 6 modèles** issues de 9 tâches : GSM8K (1 000), MMLU (5 matières), MATH (7 sujets, chaîne de raisonnement), MedQA, LegalBench (5 sous-tâches), NarrativeQA, NaturalQuestions (2 modes), OpenBookQA et WMT14 (traduction cs/de/fr/hi/ru → en). La qualité est la métrique officielle HELM de chaque tâche (exact match, équivalence mathématique, F1, BLEU-4), dans [0, 1]. Le coût est calculé à partir des tokens réellement consommés et des prix publics de l'époque des évaluations.

*Pourquoi pas MT-Bench ?* Ses réponses ouvertes demandent un juge LLM, que le plan recommande de ne pas utiliser seul ; les tâches HELM ont des réponses vérifiables. Le prompt utilisé pour le routage est la requête de l'utilisateur (sans les exemples few-shot du protocole HELM), mais le coût inclut bien tout le contexte envoyé.

## Méthodologie
| Phase | Contenu |
|---|---|
| 1. Modèles sans routeur | qualité, coût, latence (moyenne et p95), tokens par tâche et par modèle |
| 2. Dataset de routage | une ligne par requête : Q, C, L pour les 3 modèles ; utilité U(q, m) = Q − λC − γL |
| 3. Références | Always Small / Medium / Large, aléatoire, règles (catégorie, longueur) |
| 4. Routeurs appris | (a) **prédire puis optimiser** : un modèle de qualité par LLM (LightGBM ou ridge) + coût et latence attendus, puis argmax de l'utilité prédite ; (b) classifieurs de la meilleure utilité (logistique multinomiale, RF, XGBoost, LightGBM, MLP) ; (c) routeur binaire petit/grand façon RouteLLM |
| 5. Bandits contextuels | LinUCB, Thompson Sampling linéaire, ε-greedy, LinUCB sur embeddings ; information partielle (seule la récompense du modèle choisi est observée) ; scénario non stationnaire |
| 6. Évaluation | qualité, coût, latence, économie vs Always Large, rétention de qualité, précision de routage, regret ; sensibilité à λ et γ |
| 7. Application | Streamlit (prompt → modèle choisi, justification, prédictions, choix des autres stratégies, mode comparatif) + API FastAPI |

Variables du prompt : longueur, nombre de phrases, nombres, symboles mathématiques, présence de code, indices de raisonnement (« how many », « calculate »…), langue (langdetect), catégorie de tâche (optionnelle) et une **représentation vectorielle LSA** (TF-IDF → SVD, 64 dimensions). Les modèles d'embeddings pré-entraînés (BERT) ne sont pas téléchargeables depuis l'environnement d'exécution ; la LSA en tient lieu. Découpage stratifié par tâche : 60 % entraînement, 20 % validation (choix de λ, seuils), 20 % test.

## Résultats (test, 2 605 requêtes par famille)
**Objectif expérimental** : coût minimal sous la contrainte de conserver au moins 95 % de la qualité du grand modèle (λ choisi sur la validation).

| Stratégie | Llama 3.1 : qualité / coût ($ / 1 000 req.) | rétention / économie | Claude 3 : qualité / coût | rétention / économie |
|---|---|---|---|---|
| Always Small | 0,348 / 0,15 | 67 % / 95 % | 0,311 / 0,27 | 67 % / 98 % |
| Always Medium | 0,519 / 0,74 | 99,6 % / 75 % | 0,339 / 3,04 | 73 % / 80 % |
| Always Large | 0,522 / 2,93 | 100 % / 0 % | 0,464 / 15,21 | 100 % / 0 % |
| Règle par catégorie | 0,475 / 0,84 | 91 % / 71 % | 0,359 / 4,06 | 77 % / 73 % |
| **Routeur « prédire puis optimiser » (LightGBM)** | **0,503 / 0,55** | **96,5 % / 81 %** | **0,450 / 3,57** | **96,9 % / 77 %** |
| Routeur binaire (style RouteLLM) | 0,498 / 2,03 | 95,5 % / 31 % | 0,442 / 8,93 | 95,1 % / 41 % |
| Meilleur classifieur direct | 0,436 / 0,38 | 84 % / 87 % | 0,379 / 1,35 | 82 % / 91 % |
| Oracle (borne supérieure) | 0,587 / 0,61 | 112 % / 79 % | 0,532 / 4,21 | 115 % / 72 % |

**Lecture**
- **Claude 3** : le routeur conserve 96,9 % de la qualité d'Opus pour 23 % de son coût. Aucune stratégie fixe n'y parvient (Sonnet seul : 73 % de rétention, parce qu'il est faible sur MATH dans cette évaluation : 0,09 contre 0,79 pour Opus).
- **Llama 3.1** : le 70B fait presque jeu égal avec le 405B (0,517 contre 0,528 sur toutes les requêtes) ; **« Always Medium » est donc une référence très forte**. Le routeur l'améliore d'environ 25 % en coût en envoyant 26 % des requêtes au 8B, au prix de 3 points de rétention. Avec un λ plus faible (0,01), il atteint 99,7 % de rétention pour 58 % d'économie (`utility_sensitivity.csv`).
- **Prédire puis optimiser > classer** : les classifieurs de la « meilleure utilité » ont une meilleure précision de routage (0,65 contre 0,45) mais une utilité plus faible (0,39 contre 0,44 pour Llama) : la classification traite toutes les erreurs de la même façon, alors que se tromper sur une question où le grand modèle est seul à réussir coûte beaucoup plus cher.
- **Où le routeur envoie les requêtes** : NarrativeQA presque entièrement au petit modèle (même qualité), MATH au grand modèle chez Claude, MedQA et LegalBench au modèle moyen chez Llama. Le routeur sans la catégorie de tâche fait presque aussi bien (rétention 97,0 % / 98,3 %) : les variables du texte suffisent à reconnaître le type de requête.
- **Latence** : chez Together, le 70B était plus lent que le 405B (3,0 s contre 1,6 s en moyenne). La latence dépend du déploiement, pas seulement de la taille ; γ > 0 permet d'en tenir compte (`03_lambda_sensitivity.png`).
- **Bandits** : en information partielle, LinUCB et Thompson Sampling atteignent 0,41 à 0,43 de récompense moyenne, proche du routeur appris hors ligne en information complète (0,42 à 0,44), et divisent le regret cumulé par 1,7 (Claude) à 3,5 (Llama) par rapport à Always Large. Dans le scénario non stationnaire (raisonnement puis questions factuelles), LinUCB réduit progressivement la part envoyée au grand modèle.
- **Requêtes en français** (WMT fr → en, 196 requêtes) : la traduction est la tâche où l'écart entre modèles est le plus faible ; le routeur y garde 98 % (Llama) et 94 % (Claude) de la qualité du grand modèle.

## Structure
```
llm_router/
├── data/raw/                 # fichiers HELM par run (display_predictions, instances, run_spec)
├── data/processed/           # table longue (78 126 lignes) et requêtes de test
├── src/
│   ├── config.py             # familles, prix, métriques HELM, grilles λ / γ
│   ├── helm.py               # téléchargement et analyse des runs HELM
│   ├── features.py           # variables du prompt + LSA
│   ├── router.py             # utilité, références, routeur qualité, classifieurs, routeur binaire
│   ├── bandits.py            # LinUCB, Thompson Sampling, ε-greedy
│   └── service.py            # décision de routage pour un prompt
├── run_pipeline.py           # tout le pipeline (≈ 3 min)
├── api/main.py               # POST /route (FastAPI)
├── dashboard/app.py          # application Streamlit
├── notebooks/                # 01 → 04, exécutés
├── reports/                  # rapport, figures, tables, results.json
└── models/                   # routeurs entraînés (joblib)
```

## Reproduire
```bash
pip install -r requirements.txt
python run_pipeline.py                 # télécharge HELM au premier lancement
streamlit run dashboard/app.py
uvicorn api.main:app --reload          # POST /route {"prompt": "..."}
```

## Limites et contribution
- Prix et latences datés (2024) et dépendants du fournisseur ; les résultats valent pour ces modèles et ces tâches, pas pour un trafic réel d'entreprise.
- Les requêtes HELM sont des benchmarks académiques ; un trafic réel contient plus de requêtes ouvertes, que seule une évaluation humaine ou un juge contrôlé permettrait de noter.
- Contribution par rapport à RouteLLM : routage à **trois** niveaux sous **contrainte explicite** de rétention de qualité, optimisation jointe coût-latence, comparaison prédire-puis-optimiser vs classification, bandits en information partielle et analyse des requêtes en français.
- L'application ne génère pas de réponse (aucune clé d'API requise) ; le point d'appel du modèle choisi est prévu dans `api/main.py`.

Sources : [HELM Lite](https://crfm.stanford.edu/helm/lite/latest/) · [RouteLLM](https://github.com/lm-sys/RouteLLM) · prix : pages tarifaires Anthropic et Together AI (2024).
