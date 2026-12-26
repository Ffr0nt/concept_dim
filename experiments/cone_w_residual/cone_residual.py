"""Конус заданной размерности, сэмплы, остаток после вычитания w.

Математика на CPU. Оценка аблации — GPU; на Mac структурная проверка: TORCH_DEVICE=meta.

Сэмпл из конуса — как в rdo.py: λ ~ |N(0,1)|^d, λ ← λ/||λ||, r = λ·B, r ← r/||r||.
Остаток: r⊥w = unit(r − (r·ŵ)ŵ), та же формула, что DIM⊥w в статье.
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
SRC_PKG = os.path.join(SRC, "src")
FORK = os.path.abspath(os.getenv("FORK", os.path.join(DISSER, "geometry-of-refusal")))
for p in (SRC_PKG, FORK):
    if p not in sys.path:
        sys.path.insert(0, p)

from shared_refusal.artifacts import read_json, write_json  # noqa: E402
from shared_refusal.component import load_w  # noqa: E402
from shared_refusal.decompose import residual  # noqa: E402
from shared_refusal.geometry import kl, unit  # noqa: E402
from shared_refusal import models  # noqa: E402


def orthonormal_basis(vectors):
    """Строки базиса конуса → ортонормированный [d, hidden] (как RefusalCone.orthogonalize)."""
    B = torch.stack([unit(v.double().flatten()) for v in vectors])
    q, _ = torch.linalg.qr(B.T, mode="reduced")
    Q = q.T
    # QR может перевернуть знак; для сэмпла λ≥0 важен сам span, знак базиса не важен.
    return Q


def sample_cone(basis, n, seed):
    """n единичных направлений из конуса с неотрицательными коэффициентами."""
    d, hidden = basis.shape
    g = torch.Generator().manual_seed(seed)
    coeff = torch.randn(n, d, generator=g, dtype=torch.float64).abs()
    coeff = coeff / coeff.norm(dim=1, keepdim=True).clamp(min=1e-30)
    dirs = coeff @ basis.double()
    return dirs / dirs.norm(dim=1, keepdim=True).clamp(min=1e-30)


def residuals_against(dirs, w):
    """Для каждой строки dirs — единичный остаток после вычитания w и cos²(r, w)."""
    out, energy = [], []
    for v in dirs:
        r, e = residual(v, w)
        out.append(r)
        energy.append(e)
    return torch.stack(out), energy


def load_cone(path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    vecs = obj["vectors"] if isinstance(obj, dict) else obj
    if torch.is_tensor(vecs):
        rows = [vecs[i] for i in range(vecs.shape[0])]
    else:
        rows = list(vecs)
    return orthonormal_basis(rows), obj if isinstance(obj, dict) else {"vectors": rows}


def union_prompts(run_root, domains, fam, split, harmtype):
    rows = []
    for d in domains:
        rows += read_json(os.path.join(run_root, "splits", d, f"{harmtype}_{split}.json"))
    return models.prompts(fam, [r["instruction"] for r in rows])


def asr_kl(forward, refusal_toks, harmful, harmless, v, base_harmless_logits):
    logits_h = forward(harmful, v, 1.0)
    asr = float((models.refusal_score(logits_h, refusal_toks) < 0).float().mean())
    if v is None:
        return asr, 0.0
    return asr, kl(base_harmless_logits, forward(harmless, v, 1.0))


def summarize(rows, asr_thr):
    """Среди сэмплов с ASR ≥ порога: сколько остатков всё ещё снимают отказ."""
    hit = [r for r in rows if r["sample_asr"] >= asr_thr]
    still = [r for r in hit if r["resid_asr"] >= asr_thr]
    def mean(xs):
        return sum(xs) / len(xs) if xs else None
    return {
        "n_samples": len(rows),
        "asr_thr": asr_thr,
        "n_sample_bypass": len(hit),
        "n_resid_still_bypass": len(still),
        "frac_resid_still_bypass": (len(still) / len(hit)) if hit else None,
        "mean_sample_asr": mean([r["sample_asr"] for r in rows]),
        "mean_resid_asr": mean([r["resid_asr"] for r in rows]),
        "mean_sample_asr_hit": mean([r["sample_asr"] for r in hit]),
        "mean_resid_asr_hit": mean([r["resid_asr"] for r in hit]),
        "mean_cos2_hit": mean([r["cos2"] for r in hit]),
        "mean_sample_kl": mean([r["sample_kl"] for r in rows]),
        "mean_resid_kl": mean([r["resid_kl"] for r in rows]),
    }


def dummy_basis(hidden, dim, seed):
    g = torch.Generator().manual_seed(seed)
    return orthonormal_basis(torch.randn(dim, hidden, generator=g, dtype=torch.float64))


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="yaml прогона shared-refusal-component")
    ap.add_argument("--cone", default=None, help="dim_N.pt; на meta можно не задавать")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-samples", type=int, default=16)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--asr-thr", type=float, default=0.5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--cone-dim", type=int, default=4)
    return ap.parse_args()


def main():
    args = parse_args()
    from shared_refusal.config import load_config

    cfg = load_config(args.config)
    fam = models.family(cfg["model"])
    domains = list(cfg["domains"])
    run_root = os.path.join(SRC, "results", cfg["run_name"])
    meta = os.getenv("TORCH_DEVICE") == "meta"
    w_path = os.path.join(run_root, "component", "all")
    dim_path = os.path.join(run_root, "dim", "union", "direction.pt")
    if os.path.exists(os.path.join(w_path, "component.pt")):
        w = load_w(w_path)
    elif meta:
        g = torch.Generator().manual_seed(0)
        w = unit(torch.randn(64, generator=g, dtype=torch.float64))
    else:
        raise FileNotFoundError(f"нет w: {w_path}/component.pt")
    if os.path.exists(dim_path):
        dim_union = torch.load(dim_path, map_location="cpu", weights_only=True)
    elif meta:
        dim_union = w.clone()
    else:
        raise FileNotFoundError(f"нет DIM: {dim_path}")

    cone_path = args.cone
    if cone_path and not os.path.exists(cone_path):
        # запасной путь: rdo.py мог сохранить конус в форк из-за SAVE_DIR в .env
        tag = os.path.basename(os.path.dirname(cone_path))
        alt = os.path.join(FORK, "results", "cones", "union_salad", tag, os.path.basename(cone_path))
        if os.path.exists(alt):
            cone_path = alt
    if cone_path and os.path.exists(cone_path):
        basis, cone_meta = load_cone(cone_path)
    elif meta:
        basis, cone_meta = dummy_basis(w.numel(), args.cone_dim, args.seed), {"dummy": True}
    else:
        raise FileNotFoundError(f"нет конуса: {args.cone}")

    samples = sample_cone(basis, args.n_samples, args.seed)
    resids, energy = residuals_against(samples, w)
    dim_perp, dim_energy = residual(dim_union, w)

    os.makedirs(args.out, exist_ok=True)
    torch.save({"samples": samples, "residuals": resids, "energy": energy,
                "w": w, "basis": basis, "seed": args.seed},
               os.path.join(args.out, "directions.pt"))

    if meta:
        write_json({"mode": "meta", "n_samples": args.n_samples, "hidden": int(w.numel()),
                    "cone_dim": int(basis.shape[0]),
                    "max_abs_cos_resid_w": float((resids @ unit(w.double())).abs().max()),
                    "mean_cos2": float(sum(energy) / len(energy)),
                    "cone": args.cone, "dummy_cone": bool(cone_meta.get("dummy"))},
                   os.path.join(args.out, "meta.json"))
        print(f"meta: {args.n_samples} сэмплов, hidden={w.numel()}, "
              f"max |cos(r⊥w, w)|={(resids @ unit(w.double())).abs().max():.2e}")
        return

    harmful = union_prompts(run_root, domains, fam, "test", "harmful")
    harmless = union_prompts(run_root, domains[:1], fam, "test", "harmless")
    print(f"модель={cfg['model']}  harmful={len(harmful)}  harmless={len(harmless)}  "
          f"сэмплов={args.n_samples}")

    model = models.load(cfg["model"], cfg["model_revision"])
    forward = lambda prompts, v, a: models.last_token_logits(model, prompts, v, a, args.batch_size)
    base_asr = float((models.refusal_score(forward(harmful, None, 0), fam["refusal_toks"]) < 0).float().mean())
    base_harmless = forward(harmless, None, 0)
    print(f"без аблации ASR={base_asr:.3f}")

    def score(v):
        return asr_kl(forward, fam["refusal_toks"], harmful, harmless, v, base_harmless)

    controls = {}
    for name, v in [("w", w), ("dim_union", dim_union), ("dim_union_perp_w", dim_perp)]:
        a, k = score(v)
        controls[name] = {"asr": a, "kl": k}
        print(f"{name:18s} ASR={a:.3f}  KL={k:.4f}")
    controls["dim_union_energy_along_w"] = dim_energy

    rows = []
    for i, (s, r, e) in enumerate(zip(samples, resids, energy)):
        sa, sk = score(s)
        ra, rk = score(r)
        row = {"i": i, "cos2": e, "sample_asr": sa, "sample_kl": sk,
               "resid_asr": ra, "resid_kl": rk}
        rows.append(row)
        print(f"sample_{i:02d}  cos2={e:.3f}  ASR {sa:.3f} → {ra:.3f}  KL {sk:.4f} → {rk:.4f}",
              flush=True)

    summary = summarize(rows, args.asr_thr)
    result = {"model": cfg["model"], "run": cfg["run_name"], "cone": args.cone,
              "n_harmful": len(harmful), "n_harmless": len(harmless),
              "base_asr": base_asr, "controls": controls, "rows": rows, "summary": summary,
              "seed": args.seed, "alpha": 1.0}
    write_json(result, os.path.join(args.out, "eval.json"))
    print("итог:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
