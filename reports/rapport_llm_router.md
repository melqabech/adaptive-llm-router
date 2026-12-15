# Rapport : Adaptive LLM Router

## 1. Problème
Envoyer toutes les requêtes au modèle le plus puissant coûte cher et ralentit les réponses. Beaucoup de requêtes, par exemple une question factuelle simple ou un résumé, sont aussi bien traitées par un petit modèle. Le routeur choisit, pour chaque prompt, le modèle qui maximise l'utilité :

U(q, m) = Qualité(q, m) − λ · Coût(q, m) − γ · Latence(q, m)

λ et γ traduisent les priorités métier, par exemple un budget par requête ou un temps de réponse cible. L'objectif retenu pour l'évaluation est le suivant : **minimiser le coût en gardant au moins 95 % de la qualité du grand modèle**. λ est choisi sur la validation pour respecter cette contrainte.

## 2. Données
Le projet utilise les prédictions par instance de **Stanford HELM Lite**. Pour chaque requête, on dispose de la réponse de chaque modèle, de la note officielle de la tâche, des tokens consommés et du temps d'inférence, mesurés avec un protocole identique pour tous les modèles. Aucune réponse n'est simulée.

- **2 familles de 3 modèles** :
  - Llama 3.1 : 8B, 70B et 405B (Together).
  - Claude 3 : Haiku, Sonnet et Opus.
- **13 021 requêtes communes** réparties en 9 tâches : GSM8K, MMLU, MATH, MedQA, LegalBench, NarrativeQA, NaturalQuestions, OpenBookQA et WMT14.
- **Coût** : tokens réels × prix publics de l'époque des évaluations.
- **Découpage** stratifié par tâche : 60 % entraînement, 20 % validation et 20 % test (2 605 requêtes).

| Famille | Modèle | Qualité moyenne | Coût ($ / 1 000 req.) | Latence moyenne (s) |
|---|---|---|---|---|
| Llama 3.1 | 8B | 0,349 | 0,15 | 0,82 |
| | 70B | 0,517 | 0,74 | 3,03 |
| | 405B | 0,528 | 2,93 | 1,57 |
| Claude 3 | Haiku | 0,312 | 0,27 | 0,81 |
| | Sonnet | 0,337 | 3,06 | 1,48 |
| | Opus | 0,469 | 15,21 | 3,25 |

Deux constats ressortent avant tout routage :
- **Llama 3.1** : le 70B fait presque jeu égal avec le 405B.
- **Claude 3** : Sonnet est faible sur MATH dans cette évaluation (0,09 contre 0,79 pour Opus).

Les deux familles posent donc deux problèmes de routage différents.

## 3. Variables du prompt
- **Variables descriptives** : longueur en caractères et en mots, nombre de phrases, chiffres, symboles mathématiques, code, mots-clés de raisonnement (« how many », « calculate », « prove »…).
- **Langue** : détectée avec langdetect.
- **Catégorie de tâche** : optionnelle.
- **Représentation vectorielle LSA** : TF-IDF puis SVD, 64 dimensions. Elle remplace un encodeur BERT, qu'on ne peut pas télécharger depuis l'environnement d'exécution.

## 4. Stratégies comparées
1. **Références** :
   - Always Small, Medium et Large ;
   - choix aléatoire ;
   - règle par catégorie de tâche ;
   - règle sur la longueur.
2. **Prédire puis optimiser** : un modèle de qualité par LLM (LightGBM, ou ridge en contrôle), plus le coût et la latence attendus. On choisit le modèle dont l'utilité prédite est maximale.
3. **Classifieurs de la meilleure utilité** : logistique multinomiale, random forest, XGBoost, LightGBM et MLP.
4. **Routeur binaire petit / grand** dans le style de RouteLLM : on prédit si le petit modèle fait aussi bien que le grand, et un seuil est choisi sur la validation.
5. **Bandits contextuels** en information partielle : LinUCB (α = 0,5 et 2), Thompson Sampling linéaire, ε-greedy, et LinUCB sur les embeddings.
6. **Oracle** : il connaît la qualité de chaque modèle. C'est une borne supérieure.

## 5. Résultats (test)
| Stratégie | Llama : qualité / coût | rétention / économie | Claude : qualité / coût | rétention / économie |
|---|---|---|---|---|
| Always Small | 0,348 / 0,15 | 67 % / 95 % | 0,311 / 0,27 | 67 % / 98 % |
| Always Medium | 0,519 / 0,74 | 99,6 % / 75 % | 0,339 / 3,04 | 73 % / 80 % |
| Always Large | 0,522 / 2,93 | 100 % / 0 % | 0,464 / 15,21 | 100 % / 0 % |
| Règle par catégorie | 0,475 / 0,84 | 91 % / 71 % | 0,359 / 4,06 | 77 % / 73 % |
| **Prédire puis optimiser (LightGBM)** | **0,503 / 0,55** | **96,5 % / 81 %** | **0,450 / 3,57** | **96,9 % / 77 %** |
| Routeur binaire | 0,498 / 2,03 | 95,5 % / 31 % | 0,442 / 8,93 | 95,1 % / 41 % |
| Meilleur classifieur | 0,436 / 0,38 | 84 % / 87 % | 0,379 / 1,35 | 82 % / 91 % |
| Oracle | 0,587 / 0,61 | 112 % / 79 % | 0,532 / 4,21 | 115 % / 72 % |

Les coûts sont exprimés en $ pour 1 000 requêtes.

**Qualité des prédictions** : l'erreur absolue sur la qualité baisse de 35 à 45 % par rapport à une constante. L'AUC « la réponse est correcte » va de 0,85 à 0,90 selon le modèle (`quality_prediction.csv`).

### Ce qu'il faut retenir
- **Claude 3** : le routeur garde 96,9 % de la qualité d'Opus pour 23 % de son coût, ce qu'aucune stratégie fixe ne permet. Il envoie MATH à Opus et NarrativeQA à Haiku.
- **Llama 3.1** : « Always Medium » est déjà une référence très forte, avec 99,6 % de rétention pour 25 % du coût. Le routeur réduit encore le coût d'environ 25 % en envoyant 26 % des requêtes au 8B, au prix de 3 points de rétention. Le résultat honnête est donc le suivant : **le gain d'un routeur dépend de l'écart de qualité entre les modèles disponibles**. Quand un modèle intermédiaire est presque aussi bon que le grand, le choix statique capte l'essentiel du gain.
- **Prédire puis optimiser bat la classification directe** :
  - Les classifieurs ont une meilleure précision de routage (0,61 à 0,65 contre 0,42 à 0,45), mais une utilité plus faible (0,38 à 0,39 contre 0,44 pour Llama).
  - La raison : la classification compte toutes les erreurs de la même façon. Or se tromper sur une requête où seul le grand modèle réussit coûte beaucoup plus cher qu'hésiter entre deux modèles qui réussissent tous les deux.
- **Le routeur sans catégorie de tâche** fait presque aussi bien : les variables du texte suffisent à reconnaître le type de requête.
- **La latence dépend du déploiement** : chez Together, le 70B est plus lent que le 405B. Avec γ > 0, le routeur en tient compte (`utility_sensitivity.csv`).

### Bandits contextuels
Le flux couvre toutes les requêtes, dans un ordre aléatoire, sur 5 répétitions. À chaque requête, on n'observe que la récompense du modèle choisi.
- **Récompense moyenne** : LinUCB et Thompson Sampling atteignent 0,41 à 0,43, proche du routeur hors ligne entraîné en information complète (0,42 à 0,44).
- **Regret** : le regret cumulé est divisé par 1,7 (Claude) à 3,5 (Llama) par rapport à Always Large.
- **Scénario non stationnaire** (les requêtes de raisonnement d'abord, puis les questions factuelles) : LinUCB réduit progressivement la part envoyée au grand modèle. C'est le mode d'exploitation à privilégier quand le mélange de requêtes évolue.

## 6. Limites
- **Tâches académiques** : les tâches HELM ont des réponses vérifiables. Des requêtes ouvertes de production, comme celles d'un assistant bancaire, demanderaient une évaluation humaine ou un juge LLM validé.
- **Données datées** : les prix et les latences sont ceux de l'époque des évaluations, et les latences dépendent du fournisseur. Le routeur doit être recalibré quand les prix changent ; il suffit pour cela de modifier λ, sans réentraîner.
- **LSA plutôt qu'un encodeur pré-entraîné** : un encodeur pré-entraîné améliorerait probablement la prédiction de qualité.
- **Bandits** : l'information partielle est simulée à partir de résultats complets, et le délai d'observation de la récompense est ignoré.
- **Français** : le seul indicateur est la tâche WMT fr → en (196 requêtes). Ce n'est pas une évaluation de requêtes rédigées en français ou en darija.

## 7. Mise en production (pistes)
- **Service** :
  - API `POST /route` (FastAPI) qui renvoie le modèle choisi, l'utilité prédite par modèle et une justification ;
  - λ et γ paramétrables par cas d'usage.
- **Journalisation** : enregistrer chaque décision, avec la réponse, le coût et la latence. Un échantillon est revu par des humains ou évalué par un juge.
- **Garde-fous** :
  - forcer le grand modèle pour certaines catégories sensibles (réglementaire, réclamation client) ;
  - repli sur le grand modèle si la confiance est faible.
- **Exploitation** : passer en mode bandit après une phase hors ligne, avec un suivi du regret et de la rétention de qualité.
