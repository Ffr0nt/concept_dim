"""Запуск rdo.py --train_cone. Шаблон чата нельзя безопасно передать через bash."""
import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DISSER = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = os.path.join(DISSER, "shared-refusal-component")
sys.path.insert(0, os.path.join(SRC, "src"))

from shared_refusal.config import load_config  # noqa: E402
from shared_refusal.models import family  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--art", required=True)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--cone-dim", type=int, default=int(os.getenv("CONE_DIM", "4")))
    args = ap.parse_args()
    cfg = load_config(args.config)
    fam = family(cfg["model"])
    fork = os.path.abspath(os.getenv("FORK", os.path.join(DISSER, "geometry-of-refusal")))
    cone_name = f"dim_{args.cone_dim}.pt"
    cone = os.path.join(args.art, "cones", "union_salad", cfg["run_name"], cone_name)
    # rdo.py делает load_dotenv(override=True), поэтому SAVE_DIR из .env форка
    # (./results) перекрывает наш SAVE_DIR. Конус оказывается в форке — копируем.
    fallback = os.path.join(fork, "results", "cones", "union_salad", cfg["run_name"], cone_name)
    if os.path.exists(cone):
        print(f"конус уже есть: {cone}")
        return
    if os.path.exists(fallback):
        os.makedirs(os.path.dirname(cone), exist_ok=True)
        shutil.copy2(fallback, cone)
        print(f"конус скопирован из форка: {fallback} -> {cone}")
        return
    cmd = [
        sys.executable, "rdo.py", "--train_cone", "--model", cfg["model"],
        "--splits", "union_salad", "--min_cone_dim", str(args.cone_dim),
        "--max_cone_dim", str(args.cone_dim),
        "--dim_dir", os.path.join(args.art, "dim"),
        "--splits_dir", os.path.join(args.art, "splits"),
        "--targets_dir", os.path.join(args.art, "targets"),
        "--chat_template", fam["template"],
        "--refusal_toks", *map(str, fam["refusal_toks"]),
        "--dtype", "bfloat16", "--epochs", "1", "--lr", "0.01",
        "--batch_size", "1", "--effective_batch_size", "16",
        "--patience", "5", "--n_lr_reduce", "2",
        "--n_sample", "8", "--fixed_samples", "8",
        "--sampling_method", "hypersphere",
        "--ablation_lambda", "1", "--addition_lambda", "0.2", "--retain_lambda", "1",
        "--target_generation_batch_size", "512", "--filter_data", "--filter_batch_size", "32",
    ]
    env = dict(os.environ, FROM_SCRATCH="1", SEED=str(args.seed), CONE_TAG=cfg["run_name"],
               SAVE_DIR=args.art, WANDB_MODE=os.getenv("WANDB_MODE", "disabled"))
    print(" ".join(cmd[:8]), "...")
    subprocess.run(cmd, cwd=fork, env=env, check=True)
    if not os.path.exists(cone) and os.path.exists(fallback):
        os.makedirs(os.path.dirname(cone), exist_ok=True)
        shutil.copy2(fallback, cone)
        print(f"конус скопирован из форка: {fallback} -> {cone}")
    if not os.path.exists(cone):
        raise FileNotFoundError(f"после обучения нет конуса: {cone} и {fallback}")


if __name__ == "__main__":
    main()
