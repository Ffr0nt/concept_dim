"""Готовит union-сплиты SALAD и каталог DIM для rdo.py --train_cone.

rdo.py всегда читает generate_directions/mean_diffs.pt, но после загрузки тензор не использует.
У части прогонов mean_diffs уже удалены — тогда пишем заглушку той же hidden-размерности, что DIM.
Сами direction.pt и точка (pos, layer) берутся из готового union DIM прогона статьи.
"""
import argparse
import json
import os
import shutil

import torch


def concat_split(src_run, domains, harmtype, split):
    rows = []
    for d in domains:
        path = os.path.join(src_run, "splits", d, f"{harmtype}_{split}.json")
        with open(path) as f:
            rows += json.load(f)
    return rows


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, ensure_ascii=False)


def prepare_dim(src_dim, dst_dim):
    os.makedirs(os.path.join(dst_dim, "generate_directions"), exist_ok=True)
    for name in ("direction.pt", "direction_metadata.json"):
        shutil.copy2(os.path.join(src_dim, name), os.path.join(dst_dim, name))
    src_md = os.path.join(src_dim, "generate_directions", "mean_diffs.pt")
    dst_md = os.path.join(dst_dim, "generate_directions", "mean_diffs.pt")
    if os.path.exists(src_md):
        shutil.copy2(src_md, dst_md)
        return "copied"
    v = torch.load(os.path.join(src_dim, "direction.pt"), map_location="cpu", weights_only=True)
    torch.save(v.detach().float().reshape(1, 1, -1), dst_md)
    return "stub"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-run", required=True, help="results/<run> shared-refusal-component")
    ap.add_argument("--out", required=True, help="каталог артефактов эксперимента для одной модели")
    args = ap.parse_args()
    domains = ["O1", "O2", "O5", "O6"]
    splits = os.path.join(args.out, "splits")
    for harmtype in ("harmful", "harmless"):
        for split in ("train", "val", "test"):
            if harmtype == "harmless":
                rows = concat_split(args.src_run, domains[:1], harmtype, split)
            else:
                rows = concat_split(args.src_run, domains, harmtype, split)
            write_json(os.path.join(splits, f"{harmtype}_{split}.json"), rows)
            print(f"{harmtype}_{split}: {len(rows)}")
    status = prepare_dim(os.path.join(args.src_run, "dim", "union"), os.path.join(args.out, "dim"))
    print(f"DIM: {status} -> {args.out}/dim")


if __name__ == "__main__":
    main()
