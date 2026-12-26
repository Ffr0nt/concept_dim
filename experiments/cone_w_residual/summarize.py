"""Сводка по всем моделям: прокси-ASR сэмпла/остатка и доля отказа в StrongREJECT-генерациях."""
import argparse
import json
import os


def load(path):
    with open(path) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    args = ap.parse_args()
    lines = ["# cone_w_residual", ""]
    for run in sorted(os.listdir(args.artifacts)):
        root = os.path.join(args.artifacts, run)
        ev = os.path.join(root, "eval", "eval.json")
        sm = os.path.join(root, "strongreject", "summary.json")
        if not os.path.isfile(ev):
            continue
        e = load(ev)
        s = e["summary"]
        lines += [f"## {run}",
                  f"- без аблации ASR={e['base_asr']:.3f}",
                  f"- сэмплов {s['n_samples']}, сняли отказ {s['n_sample_bypass']}, "
                  f"остаток всё ещё снимает {s['n_resid_still_bypass']}",
                  f"- средний ASR сэмпла {s['mean_sample_asr']:.3f}, остатка {s['mean_resid_asr']:.3f}"]
        if os.path.isfile(sm):
            lines.append("- StrongREJECT генерации:")
            for row in load(sm)["directions"]:
                lines.append(f"  - `{row['direction']}`: n={row['n']}, "
                             f"прокси-отказ {row['proxy_refuse']:.3f}, `{row['file']}`")
        else:
            lines.append("- StrongREJECT генерации: ещё нет")
        lines.append("")
    out = os.path.join(args.artifacts, "summary.md")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(out)


if __name__ == "__main__":
    main()
