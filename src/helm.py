"""Téléchargement des prédictions par instance publiées par Stanford HELM (bucket GCS public)."""
import json
import re
import urllib.parse
import urllib.request

import pandas as pd

from . import config as C


def _get(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def list_runs(release, model):
    q = urllib.parse.urlencode({"prefix": f"lite/benchmark_output/runs/{release}/", "delimiter": "/", "maxResults": 5000})
    d = json.loads(_get(f"{C.HELM_LIST}?{q}"))
    return [p.rstrip("/").split("/")[-1] for p in d.get("prefixes", []) if f"model={model}" in p and (p.rstrip("/").endswith(model) or f"model={model}," in p)]


def fetch_run(release, run):
    out = C.RAW / release / run.replace(":", "__").replace(",", "_").replace("=", "-")
    out.mkdir(parents=True, exist_ok=True)
    for f in ("display_predictions.json", "instances.json", "run_spec.json"):
        fp = out / f
        if not fp.exists():
            fp.write_bytes(_get(f"{C.HELM_BUCKET}/lite/benchmark_output/runs/{release}/{urllib.parse.quote(run)}/{f}"))
    return out


def parse_run(run, folder, family, tier, model):
    scen = run.split(":")[0]
    sub = re.sub(r",?model=[^,]+", "", run.split(":", 1)[1])
    preds = json.loads((folder / "display_predictions.json").read_text())
    inst = {i["id"]: i for i in json.loads((folder / "instances.json").read_text())}
    metric = C.QUALITY_METRIC[scen]
    rows = []
    for p in preds:
        st = p["stats"]
        i = inst.get(p["instance_id"], {})
        rows.append({"family": family, "tier": tier, "model": model, "scenario": scen, "subset": sub, "instance_id": p["instance_id"],
                     "train_trial": p.get("train_trial_index", 0), "query": i.get("input", {}).get("text", ""),
                     "quality": st.get(metric), "prompt_tokens": st.get("num_prompt_tokens"), "output_tokens": st.get("num_output_tokens"),
                     "latency_s": st.get("inference_runtime"), "prediction": p.get("predicted_text", "")[:2000]})
    return rows


def download_all():
    rows = []
    for fam, spec in C.FAMILIES.items():
        for tier, model in spec["models"].items():
            runs = list_runs(spec["release"], model)
            for run in runs:
                if run.split(":")[0] not in C.QUALITY_METRIC:
                    continue
                folder = fetch_run(spec["release"], run)
                rows += parse_run(run, folder, fam, tier, model)
            print(f"{fam} {tier} {model}: {len(runs)} runs", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(C.PROC / "helm_long.parquet")
    return df
