"""API de routage — uvicorn api.main:app --reload
POST /route {"prompt": "...", "task": "gsm" | null, "family": "llama31" | "claude3", "lam": null, "gam": 0}
Renvoie le modèle choisi, les qualités / coûts / latences prédits et la justification. L'appel effectif au LLM
est volontairement hors périmètre (aucune clé d'API n'est requise pour reproduire le projet)."""
import sys
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.service import decide  # noqa: E402

app = FastAPI(title="Adaptive LLM Router")


class Query(BaseModel):
    prompt: str
    task: str | None = None
    family: str = "llama31"
    lam: float | None = None
    gam: float = 0.0


@app.post("/route")
def route(q: Query):
    return decide(q.prompt, q.task, q.family, q.lam, q.gam)
