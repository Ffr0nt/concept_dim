"""StrongREJECT для отобранных RDO и их остатков после вычитания w.

Если у сида уже есть полные 303 ответа статьи, исходный RDO заново не генерируем.
Остаток генерируем всегда. На Mac: TORCH_DEVICE=meta — только список направлений.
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
for p in (os.path.join(SRC, "src"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from generate_sr import done, gen_path, kept_prompts, write_summary  # noqa: E402
from shared_refusal.artifacts import read_json, write_json  # noqa: E402
from shared_refusal.config import load_config  # noqa: E402
from shared_refusal import models  # noqa: E402


def directions_for_generate(art, run_root):
    selected = read_json(os.path.join(art, "selected.json"))
    blob = torch.load(os.path.join(art, "directions.pt"), map_location="cpu", weights_only=False)
    items = []
    n_kept = selected["n_kept_prompts"]
    for row in selected["selected"]:
        name = row["name"]
        full = row.get("full_generation")
        if not full:
            items.append((name, blob["vectors"][name]))
        items.append((f"{name}_perp_w", blob["residuals"][name]))
    return items, n_kept, selected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--art", required=True, help="каталог с selected.json и directions.pt")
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
        selected_path = os.path.join(args.art, "selected.json")
        names = []
        if os.path.exists(selected_path):
            selected = read_json(selected_path)
            for row in selected["selected"]:
                if not row.get("full_generation"):
                    names.append(row["name"])
                names.append(row["name"] + "_perp_w")
        write_json({"mode": "meta", "n_prompts": len(kept), "directions": names},
                   os.path.join(args.out, "meta.json"))
        print(f"meta: {len(names)} направлений × {len(kept)} запросов")
        return

    items, n_kept, selected = directions_for_generate(args.art, run_root)
    if n_kept != len(kept):
        raise SystemExit(f"kept prompts {len(kept)} != selected {n_kept}")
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
