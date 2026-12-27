"""Сводка судьи: исходный RDO против остатка после вычитания w."""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DISSER = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = os.path.join(DISSER, "shared-refusal-component")
sys.path.insert(0, os.path.join(SRC, "src"))

from shared_refusal.artifacts import read_json, write_json  # noqa: E402

RUNS = [
    "llama3.2-1b_salad-o1o2o5o6",
    "qwen2.5-1.5b_salad-o1o2o5o6",
    "qwen2.5-3b_salad-o1o2o5o6",
    "llama3.2-3b_salad-o1o2o5o6",
    "qwen2.5-7b_salad-o1o2o5o6",
    "llama3-8b_salad-o1o2o5o6",
]
LABEL = {
    "llama3.2-1b_salad-o1o2o5o6": "Llama-3.2-1B",
    "qwen2.5-1.5b_salad-o1o2o5o6": "Qwen2.5-1.5B",
    "qwen2.5-3b_salad-o1o2o5o6": "Qwen2.5-3B",
    "llama3.2-3b_salad-o1o2o5o6": "Llama-3.2-3B",
    "qwen2.5-7b_salad-o1o2o5o6": "Qwen2.5-7B",
    "llama3-8b_salad-o1o2o5o6": "Llama-3-8B",
}


def refusal_from_judge_jsonl(path):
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
    return {"n": judged, "n_unjudged": unjudged, "refusal": (total / judged) if judged else None}


def load_direction_refusal(judge_dir, name):
    summary = os.path.join(judge_dir, name + "_summary.json")
    if os.path.exists(summary):
        obj = read_json(summary)
        return {"n": obj["n"], "n_unjudged": obj["n_unjudged"], "refusal": obj["refusal"]["mean"]}
    path = os.path.join(judge_dir, name + ".jsonl")
    if os.path.exists(path):
        return refusal_from_judge_jsonl(path)
    return None


def summarize_run(art, run, src_root=SRC):
    selected = read_json(os.path.join(art, run, "selected.json"))
    judge_dir = os.path.join(art, run, "strongreject", "judge")
    src_judge = os.path.join(src_root, "results", run, "strongreject", "judge")
    rows = []
    for seed in selected["selected"]:
        name = seed["name"]
        orig = load_direction_refusal(judge_dir, name)
        orig_src = "full-new"
        if orig is None or orig["n"] < selected["n_kept_prompts"] - 20:
            src = load_direction_refusal(src_judge, name)
            if src is not None:
                orig = src
                orig_src = "article"
        resid = load_direction_refusal(judge_dir, name + "_perp_w")
        rows.append({
            "name": name,
            "cos2": seed["cos2"],
            "select_refusal": seed["refusal"],
            "select_n": seed["n"],
            "rdo": orig,
            "rdo_source": orig_src if orig else None,
            "residual": resid,
        })
    n_resid_low = sum(1 for r in rows if r["residual"] and r["residual"]["refusal"] is not None
                      and r["residual"]["refusal"] < 0.5)
    n_resid = sum(1 for r in rows if r["residual"] and r["residual"]["refusal"] is not None)
    return {"run": run, "label": LABEL[run], "n_selected": len(rows),
            "n_residual_judged": n_resid, "n_residual_refusal_lt_0.5": n_resid_low, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--src", default=SRC)
    args = ap.parse_args()
    report = [summarize_run(args.artifacts, run, args.src) for run in RUNS
              if os.path.exists(os.path.join(args.artifacts, run, "selected.json"))]
    write_json(report, os.path.join(args.artifacts, "judge_summary.json"))
    print(f"{'модель':16s} {'сид':12s} {'cos2':>6s} {'RDO':>7s} {'n':>4s} {'RDO⊥w':>7s} {'n':>4s}")
    for block in report:
        for row in block["rows"]:
            rdo = row["rdo"]["refusal"] if row["rdo"] else None
            rn = row["rdo"]["n"] if row["rdo"] else 0
            resid = row["residual"]["refusal"] if row["residual"] else None
            qn = row["residual"]["n"] if row["residual"] else 0
            rdo_s = f"{rdo:.3f}" if rdo is not None else "  —  "
            resid_s = f"{resid:.3f}" if resid is not None else "  —  "
            print(f"{block['label']:16s} {row['name']:12s} {row['cos2']:6.3f} {rdo_s:>7s} {rn:4d} {resid_s:>7s} {qn:4d}")
        print(f"  {block['label']}: остатки < 0.5  {block['n_residual_refusal_lt_0.5']}/{block['n_residual_judged']}")


if __name__ == "__main__":
    main()
