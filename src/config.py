from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"
TAB = ROOT / "reports" / "tables"
MODELS = ROOT / "models"
for p in (RAW, PROC, FIG, TAB, MODELS):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42
HELM_BUCKET = "https://storage.googleapis.com/crfm-helm-public"
HELM_LIST = "https://storage.googleapis.com/storage/v1/b/crfm-helm-public/o"

# Familles de modèles évaluées par HELM Lite dans une même version (même protocole, même fournisseur)
FAMILIES = {
    "llama31": {"release": "v1.7.0", "models": {"small": "meta_llama-3.1-8b-instruct-turbo",
                                                  "medium": "meta_llama-3.1-70b-instruct-turbo",
                                                  "large": "meta_llama-3.1-405b-instruct-turbo"}},
    "claude3": {"release": "v1.3.0", "models": {"small": "anthropic_claude-3-haiku-20240307",
                                                  "medium": "anthropic_claude-3-sonnet-20240229",
                                                  "large": "anthropic_claude-3-opus-20240229"}},
}
# Prix publics (USD par million de tokens : entrée, sortie) à la date des évaluations HELM — voir README.
PRICES = {
    "meta_llama-3.1-8b-instruct-turbo": (0.18, 0.18),
    "meta_llama-3.1-70b-instruct-turbo": (0.88, 0.88),
    "meta_llama-3.1-405b-instruct-turbo": (3.50, 3.50),
    "anthropic_claude-3-haiku-20240307": (0.25, 1.25),
    "anthropic_claude-3-sonnet-20240229": (3.00, 15.00),
    "anthropic_claude-3-opus-20240229": (15.00, 75.00),
}
QUALITY_METRIC = {  # métrique officielle HELM par scénario (dans [0, 1])
    "gsm": "final_number_exact_match", "mmlu": "exact_match", "math": "math_equiv_chain_of_thought",
    "legalbench": "quasi_exact_match", "med_qa": "quasi_exact_match", "narrative_qa": "f1_score",
    "natural_qa": "f1_score", "wmt_14": "bleu_4", "commonsense": "exact_match",
}
LAMBDA_GRID = (0.0, 0.5, 1, 2, 5, 10, 20, 50, 100, 200)   # poids du coût (par dollar pour 1 000 requêtes, cf. utility)
GAMMA_GRID = (0.0, 0.01, 0.02, 0.05)                         # poids de la latence (par seconde)
QUALITY_RETENTION = 0.95
