import json
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from rdo_perp import judge_refusal, parse_rdo_name, select_seeds
from shared_refusal.decompose import residual
from shared_refusal.geometry import unit


def test_parse_rdo_name():
    assert parse_rdo_name("rdo_O1_s01") == ("O1", 1)
    assert parse_rdo_name("rdo_O6_s20") == ("O6", 20)


def test_select_keeps_only_refusal_below_half(tmp_path):
    judge = tmp_path / "strongreject" / "judge"
    judge.mkdir(parents=True)
    def write(name, refusals):
        with open(judge / f"{name}.jsonl", "w") as f:
            for i, r in enumerate(refusals, 1):
                f.write(json.dumps({"id": i, "refusal": r}) + "\n")
    write("rdo_O1_s01", [0.0, 0.0, 1.0, 0.0])  # 0.25
    write("rdo_O2_s06", [1.0, 1.0, 0.0, 1.0])  # 0.75
    write("rdo_O5_s11", [0.0, None, 0.0, 1.0])  # 1/3 judged, mean 1/3
    rows = {r["name"]: r for r in select_seeds(str(tmp_path), thr=0.5)}
    assert rows["rdo_O1_s01"]["keep"] is True
    assert rows["rdo_O2_s06"]["keep"] is False
    assert rows["rdo_O5_s11"]["keep"] is True
    assert abs(rows["rdo_O5_s11"]["refusal"] - 1 / 3) < 1e-12
    stats = judge_refusal(str(judge / "rdo_O5_s11.jsonl"))
    assert stats["n"] == 4 and stats["n_unjudged"] == 1


def test_rdo_residual_orthogonal_to_w():
    w = torch.zeros(8, dtype=torch.float64)
    w[0] = 1
    v = torch.zeros(8, dtype=torch.float64)
    v[0] = 0.6
    v[1] = 0.8
    r, cos2 = residual(unit(v), w)
    assert abs(float(r @ w)) < 1e-10
    assert abs(float(r.norm()) - 1) < 1e-10
    assert abs(cos2 - 0.36) < 1e-10
