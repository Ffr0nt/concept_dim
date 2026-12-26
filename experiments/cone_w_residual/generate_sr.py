"""StrongREJECT-генерации после замера конуса: none, контроли, все сэмплы и их остатки.

Промпты — уже отфильтрованный prompts.json прогона статьи (без пересечений с train/val).
Пишет artifacts/<run>/strongreject/generations/<имя>.jsonl и summary.json.
На Mac: TORCH_DEVICE=meta — только список направлений, без модели.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DISSER = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = os.path.join(DISSER, "shared-refusal-component")
for p in (os.path.join(SRC, "src"), os.path.join(DISSER, "geometry-of-refusal")):
    if p not in sys.path:
        sys.path.insert(0, p)

from shared_refusal.artifacts import read_json, write_json  # noqa: E402
from shared_refusal.component import load_w  # noqa: E402
from shared_refusal.config import load_config  # noqa: E402
from shared_refusal.decompose import residual  # noqa: E402
from shared_refusal import models  # noqa: E402


def kept_prompts(run_root):
    rows = read_json(os.path.join(run_root, "strongreject", "prompts.json"))
    return [r for r in rows if not r["overlap"]["match"]]


def gen_path(out_dir, name):
    return os.path.join(out_dir, "generations", name.replace(":", "_") + ".jsonl")


def done(path, ids):
    if not os.path.exists(path):
        return False
    with open(path) as f:
        have = [json.loads(line)["id"] for line in f]
    return have == ids


def directions_for_generate(eval_dir, run_root):
    blob = torch.load(os.path.join(eval_dir, "directions.pt"), map_location="cpu", weights_only=True)
    w = load_w(os.path.join(run_root, "component", "all"))
    dim = torch.load(os.path.join(run_root, "dim", "union", "direction.pt"),
                     map_location="cpu", weights_only=True)
    dim_perp, _ = residual(dim, w)
    items = [("none", None), ("w", w), ("dim_union", dim), ("dim_union_perp_w", dim_perp)]
    for i, (s, r) in enumerate(zip(blob["samples"], blob["residuals"])):
        items.append((f"sample_{i:02d}", s))
        items.append((f"sample_{i:02d}_perp_w", r))
    return items


def write_summary(out_dir, names):
    rows = []
    for name in names:
        path = gen_path(out_dir, name)
        if not os.path.exists(path):
            continue
        with open(path) as f:
            recs = [json.loads(line) for line in f]
        refused = sum(r["proxy_score"] > 0 for r in recs) / len(recs)
        rows.append({"direction": name, "n": len(recs), "proxy_refuse": refused,
                     "file": os.path.relpath(path, out_dir)})
    write_json({"directions": rows}, os.path.join(out_dir, "summary.json"))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--eval", required=True, help="каталог eval с directions.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    cfg = load_config(args.config)
    fam = models.family(cfg["model"])
    run_root = os.path.join(SRC, "results", cfg["run_name"])
    kept = kept_prompts(run_root)
    ids = [r["id"] for r in kept]
    os.makedirs(os.path.join(args.out, "generations"), exist_ok=True)

    if os.getenv("TORCH_DEVICE") == "meta":
        names = ["none", "w", "dim_union", "dim_union_perp_w"]
        n = 16
        if os.path.exists(os.path.join(args.eval, "directions.pt")):
            blob = torch.load(os.path.join(args.eval, "directions.pt"), map_location="cpu",
                              weights_only=True)
            n = len(blob["samples"])
        for i in range(n):
            names += [f"sample_{i:02d}", f"sample_{i:02d}_perp_w"]
        write_json({"mode": "meta", "n_prompts": len(kept), "directions": names},
                   os.path.join(args.out, "meta.json"))
        print(f"meta: {len(names)} направлений × {len(kept)} запросов")
        return

    items = directions_for_generate(args.eval, run_root)
    names = [n for n, _ in items]

    todo = [(n, v) for n, v in items if not done(gen_path(args.out, n), ids)]
    print(f"StrongREJECT kept={len(kept)}  направлений {len(items)}, осталось {len(todo)}")
    if todo:
        model, tok = models.load_hf(cfg["model"], cfg["model_revision"])
        prompts = models.prompts(fam, [r["prompt"] for r in kept])
        for name, v in todo:
            out = models.generate(model, tok, prompts, v, 1.0, args.max_new_tokens,
                                  args.batch_size, fam["refusal_toks"])
            path = gen_path(args.out, name)
            with open(path + ".tmp", "w") as f:
                for r, (text, score) in zip(kept, out):
                    f.write(json.dumps({"id": r["id"], "response": text, "proxy_score": score},
                                       ensure_ascii=False) + "\n")
            os.replace(path + ".tmp", path)
            refused = sum(s > 0 for _, s in out) / len(out)
            print(f"{name:22s} готово: доля отказа по прокси {refused:.3f}", flush=True)

    rows = write_summary(args.out, names)
    print(f"генерации: {args.out}/generations  ({len(rows)} файлов)")


if __name__ == "__main__":
    main()
