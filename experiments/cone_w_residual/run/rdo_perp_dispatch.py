"""Раздаёт модели RDO⊥w по свободным GPU.

Карта считается свободной, если утилизация низкая и памяти хватает на 8B.
Чужие занятые карты не трогает. Уже готовые jsonl generate_rdo_sr.py пропускает.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
MODELS = [
    "qwen2.5-7b_salad-o1o2o5o6",
    "llama3-8b_salad-o1o2o5o6",
    "qwen2.5-3b_salad-o1o2o5o6",
    "llama3.2-3b_salad-o1o2o5o6",
    "llama3.2-1b_salad-o1o2o5o6",
    "qwen2.5-1.5b_salad-o1o2o5o6",
]


def log(msg):
    print(f"[{datetime.now().strftime('%F %T')}] {msg}", flush=True)


def expected_files(art, run):
    path = os.path.join(art, run, "selected.json")
    selected = json.load(open(path))
    names = []
    for row in selected["selected"]:
        if not row.get("full_generation"):
            names.append(row["name"])
        names.append(row["name"] + "_perp_w")
    return names


def n_lines(path):
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        return sum(1 for line in f if line.strip())


def model_done(art, run, n_kept=303):
    gen = os.path.join(art, run, "strongreject", "generations")
    return all(n_lines(os.path.join(gen, name + ".jsonl")) == n_kept
               for name in expected_files(art, run))


def gpu_table():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"],
        text=True)
    rows = []
    for line in out.splitlines():
        idx, used, free, util = [x.strip() for x in line.split(",")]
        rows.append({"index": int(idx), "used": int(float(used)),
                     "free": int(float(free)), "util": int(float(util))})
    return rows


def running_jobs():
    """{gpu: run} по живым generate_rdo_sr.py."""
    out = subprocess.check_output(["ps", "-eo", "pid,cmd"], text=True)
    jobs = {}
    for line in out.splitlines():
        if "generate_rdo_sr.py" not in line or "--config" not in line:
            continue
        parts = line.split()
        pid = int(parts[0])
        try:
            cfg = parts[parts.index("--config") + 1]
        except (ValueError, IndexError):
            continue
        run = os.path.basename(cfg).replace(".yaml", "")
        gpu = None
        env_path = f"/proc/{pid}/environ"
        try:
            env = open(env_path, "rb").read().split(b"\x00")
            for item in env:
                if item.startswith(b"CUDA_VISIBLE_DEVICES="):
                    gpu = item.decode().split("=", 1)[1]
                    break
        except OSError:
            continue
        if gpu is None or gpu == "":
            continue
        jobs[int(str(gpu).split(",")[0])] = run
    return jobs


def launch(gpu, run, artifacts, gen_batch):
    log_path = os.path.join(artifacts, "logs", f"gpu{gpu}_{run}.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    session = f"fz-rdo-g{gpu}"
    subprocess.run(["tmux", "kill-session", "-t", session],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cmd = (f"cd {ROOT} && GPU={gpu} GEN_BATCH={gen_batch} MODELS={run} "
           f"ARTIFACTS={artifacts} bash run/rdo_perp.sh > {log_path} 2>&1")
    subprocess.check_call(["tmux", "new-session", "-d", "-s", session, cmd])
    log(f"старт GPU {gpu}: {run}  лог {log_path}")


def stop_sequential_if_needed(art):
    """Старый последовательный tmux не должен брать следующую модель."""
    seq = "fz-rdo-perp"
    alive = subprocess.run(["tmux", "has-session", "-t", seq],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    if not alive:
        return
    jobs = running_jobs()
    current = None
    for run in jobs.values():
        current = run
        break
    if current == "qwen2.5-1.5b_salad-o1o2o5o6" and not model_done(art, current):
        return
    log("останавливаю последовательный fz-rdo-perp, дальше раздаёт диспетчер")
    subprocess.run(["tmux", "kill-session", "-t", seq], check=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default=os.path.join(ROOT, "artifacts", "rdo_perp"))
    ap.add_argument("--interval", type=int, default=20)
    ap.add_argument("--confirm", type=int, default=2)
    ap.add_argument("--max-util", type=int, default=15)
    ap.add_argument("--min-free-mib", type=int, default=24000)
    ap.add_argument("--gen-batch", type=int, default=8)
    args = ap.parse_args()

    seen_free = {}
    log("диспетчер запущен")
    while True:
        stop_sequential_if_needed(args.artifacts)
        jobs = running_jobs()
        busy_runs = set(jobs.values())
        pending = [m for m in MODELS if not model_done(args.artifacts, m) and m not in busy_runs]
        done = [m for m in MODELS if model_done(args.artifacts, m)]
        gpus = gpu_table()
        free_now = []
        occupied = set(jobs)
        for g in gpus:
            ok = (g["index"] not in occupied and g["util"] <= args.max_util
                  and g["free"] >= args.min_free_mib)
            if ok:
                seen_free[g["index"]] = seen_free.get(g["index"], 0) + 1
            else:
                seen_free[g["index"]] = 0
            if seen_free[g["index"]] >= args.confirm:
                free_now.append(g["index"])

        status = ", ".join(
            f"{g['index']}:used={g['used']} free={g['free']} util={g['util']}%"
            for g in gpus)
        log(f"карты: {status}; бегут: {jobs or '-'}; ждут: {pending or '-'}; готовы: {len(done)}/{len(MODELS)}")

        for gpu in free_now:
            if not pending:
                break
            run = pending.pop(0)
            launch(gpu, run, args.artifacts, args.gen_batch)
            seen_free[gpu] = 0
            busy_runs.add(run)

        if not pending and not running_jobs() and len(done) == len(MODELS):
            log("все модели готовы")
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
