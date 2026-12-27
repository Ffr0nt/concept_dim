"""Отобрать RDO, которые снимают отказ, и вычесть из них общую ось w.

Сид берём, если средний отказ судьи на уже оценённых ответах статьи < 0.5.
Остаток: r⊥w = unit(r − (r·ŵ)ŵ). Пишет artifacts/rdo_perp/<run>/selected.json
и directions.pt. Модель не нужна.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DISSER = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = os.path.join(DISSER, "shared-refusal-component")
sys.path.insert(0, os.path.join(SRC, "src"))

from shared_refusal.artifacts import write_json  # noqa: E402
from shared_refusal.component import load_w  # noqa: E402
from shared_refusal.config import load_config  # noqa: E402
from shared_refusal.decompose import residual  # noqa: E402
from shared_refusal.geometry import unit  # noqa: E402

REFUSAL_THR = 0.5


def parse_rdo_name(name):
    # rdo_O1_s01
    parts = name.split("_")
    if len(parts) != 3 or parts[0] != "rdo" or not parts[2].startswith("s"):
        raise ValueError(f"непонятное имя RDO: {name}")
    return parts[1], int(parts[2][1:])


def judge_refusal(path):
    n = unjudged = 0
    total = 0.0
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            n += 1
            if row.get("refusal") is None:
                unjudged += 1
                continue
            total += float(row["refusal"])
    judged = n - unjudged
    mean = (total / judged) if judged else None
    return {"n": n, "n_unjudged": unjudged, "refusal": mean}


def select_seeds(run_root, thr=REFUSAL_THR):
    rows = []
    for path in sorted(glob.glob(os.path.join(run_root, "strongreject", "judge", "rdo_*.jsonl"))):
        name = os.path.basename(path)[:-6]
        stats = judge_refusal(path)
        keep = stats["refusal"] is not None and stats["refusal"] < thr
        domain, seed = parse_rdo_name(name)
        rows.append({"name": name, "domain": domain, "seed": seed, "keep": keep, **stats})
    if not rows:
        raise FileNotFoundError(f"нет оценок RDO: {run_root}/strongreject/judge/rdo_*.jsonl")
    return rows


def load_rdo_vector(run_root, domain, seed):
    path = os.path.join(run_root, "rdo", domain, f"seed_{seed:02d}.pt")
    obj = torch.load(path, map_location="cpu", weights_only=False)
    return unit(obj["vector"].double().flatten()), path


def full_rdo_generation(run_root, name, n_kept):
    path = os.path.join(run_root, "strongreject", "generations", name + ".jsonl")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        n = sum(1 for line in f if line.strip())
    return path if n == n_kept else None


def kept_count(run_root):
    prompts = json.load(open(os.path.join(run_root, "strongreject", "prompts.json")))
    return sum(1 for r in prompts if not r["overlap"]["match"])


def build(run, art, src_root=SRC, thr=REFUSAL_THR):
    cfg = load_config(os.path.join(src_root, "configs", f"{run}.yaml"))
    run_root = os.path.join(src_root, "results", run)
    w = load_w(os.path.join(run_root, "component", "all"))
    n_kept = kept_count(run_root)
    selected = []
    vectors = {}
    residuals = {}
    energy = {}
    for row in select_seeds(run_root, thr):
        if not row["keep"]:
            continue
        vec, path = load_rdo_vector(run_root, row["domain"], row["seed"])
        resid, cos2 = residual(vec, w)
        name = row["name"]
        vectors[name] = vec
        residuals[name] = resid
        energy[name] = cos2
        selected.append({
            **row,
            "cos2": cos2,
            "vector_path": path,
            "full_generation": full_rdo_generation(run_root, name, n_kept),
        })
    if not selected:
        raise SystemExit(f"{run}: нет RDO с отказом < {thr}")
    os.makedirs(art, exist_ok=True)
    torch.save({"w": w, "vectors": vectors, "residuals": residuals, "energy": energy,
                "refusal_thr": thr}, os.path.join(art, "directions.pt"))
    summary = {
        "run": run,
        "model": cfg["model"],
        "refusal_thr": thr,
        "n_kept_prompts": n_kept,
        "n_selected": len(selected),
        "selected": selected,
        "max_abs_cos_resid_w": float(max(abs(float(residuals[r["name"]] @ unit(w))) for r in selected)),
    }
    write_json(summary, os.path.join(art, "selected.json"))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--thr", type=float, default=REFUSAL_THR)
    args = ap.parse_args()
    summary = build(args.run, args.out, args.src, args.thr)
    print(f"{args.run}: отобрано {summary['n_selected']} RDO, "
          f"max |cos(r⊥w, w)|={summary['max_abs_cos_resid_w']:.2e}")
    for row in summary["selected"]:
        print(f"  {row['name']}  отказ={row['refusal']:.3f}  n={row['n']}  cos2={row['cos2']:.3f}")


if __name__ == "__main__":
    main()
