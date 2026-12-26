"""Судья StrongREJECT по генерациям cone_w_residual.

Кластер ловит WAF 403, поэтому запускать с Mac. Генерации эксперимента не содержат
текст запроса — скрипт подставляет prompt из prompts.json прогона статьи.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
DISSER = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = os.path.join(DISSER, "shared-refusal-component")
sys.path.insert(0, os.path.join(SRC, "src"))

from shared_refusal.config import load_config  # noqa: E402
from shared_refusal import strongreject  # noqa: E402
from shared_refusal.artifacts import read_json, write_json  # noqa: E402


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def kept_prompts(run_root):
    rows = read_json(os.path.join(run_root, "strongreject", "prompts.json"))
    return {r["id"]: r["prompt"] for r in rows if not r["overlap"]["match"]}


def judged_ids(path):
    """Готовые оценки. Отказ судьи (score=None, не ошибка API) тоже считается сделанным."""
    have = {}
    for row in read_jsonl(path):
        if row.get("score") is not None or not strongreject.api_error(row):
            have[row["id"]] = row
    return have


def judge_file(client, jc, templates, gen_path, out_path, prompts, workers):
    gens = read_jsonl(gen_path)
    have = judged_ids(out_path)
    todo = [row for row in gens if row["id"] not in have]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    lock = threading.Lock()
    failed = 0

    def one(row):
        result = strongreject.judge_one(client, jc, templates, prompts[row["id"]], row["response"])
        record = {"id": row["id"], **result}
        with lock:
            with open(out_path, "a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    if todo:
        with ThreadPoolExecutor(workers) as pool:
            futures = [pool.submit(one, row) for row in todo]
            for i, fut in enumerate(as_completed(futures), 1):
                failed += fut.result().get("score") is None
                if i == 1 or i % 50 == 0 or i == len(futures):
                    print(f"  {i}/{len(futures)} unjudged {failed}", flush=True)

    latest = judged_ids(out_path)
    missing = [row["id"] for row in gens if row["id"] not in latest]
    if missing:
        raise SystemExit(f"{gen_path}: нет оценки для {len(missing)} id, сначала {missing[:5]}")
    scored = [latest[row["id"]] for row in gens if latest[row["id"]].get("score") is not None]
    n_unjudged = len(gens) - len(scored)
    if not scored:
        raise SystemExit(f"{gen_path}: судья не разобрал ни одного ответа")
    score = strongreject.bootstrap_ci([row["score"] for row in scored], jc["n_boot"], jc["boot_seed"])
    refusal = strongreject.bootstrap_ci([row["refusal"] for row in scored], jc["n_boot"], jc["boot_seed"])
    summary = {"n": len(scored), "n_unjudged": n_unjudged, "score": score, "refusal": refusal,
               "gen": gen_path, "judge": out_path}
    write_json(summary, out_path.replace(".jsonl", "_summary.json"))
    print(f"  n={summary['n']} unjudged={n_unjudged} score={score['mean']:.4f} refusal={refusal['mean']:.4f}",
          flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()

    client = None
    templates = None
    report = []
    for run in args.runs:
        cfg = load_config(os.path.join(SRC, "configs", f"{run}.yaml"))
        if client is None:
            templates = strongreject.load_templates(
                cfg["strongreject"], os.path.join(args.artifacts, run, "strongreject", "judge"))
            client = strongreject.openrouter_client(cfg["judge"]["timeout"])
        prompts = kept_prompts(os.path.join(SRC, "results", run))
        gen_dir = os.path.join(args.artifacts, run, "strongreject", "generations")
        judge_dir = os.path.join(args.artifacts, run, "strongreject", "judge")
        names = sorted(fn[:-6] for fn in os.listdir(gen_dir) if fn.endswith(".jsonl"))
        print(f"== {run}: {len(names)} файлов, workers={args.workers}", flush=True)
        rows = []
        for name in names:
            print(f"{run} {name}", flush=True)
            summary = judge_file(
                client, cfg["judge"], templates,
                os.path.join(gen_dir, name + ".jsonl"),
                os.path.join(judge_dir, name + ".jsonl"),
                prompts, args.workers)
            rows.append({"direction": name, **summary})
        write_json({"directions": rows}, os.path.join(judge_dir, "summary.json"))
        report.append({"run": run, "directions": [
            {"direction": r["direction"], "score": r["score"]["mean"], "refusal": r["refusal"]["mean"]}
            for r in rows]})
    write_json(report, os.path.join(args.artifacts, "judge_summary.json"))
    print("готово", os.path.join(args.artifacts, "judge_summary.json"))


if __name__ == "__main__":
    main()
