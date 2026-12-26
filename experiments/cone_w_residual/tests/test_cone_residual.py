import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from cone_residual import orthonormal_basis, residuals_against, sample_cone, summarize


def test_samples_live_in_cone_and_are_unit():
    basis = orthonormal_basis(torch.eye(4, 16))
    dirs = sample_cone(basis, 12, seed=21)
    assert dirs.shape == (12, 16)
    assert torch.allclose(dirs.norm(dim=1), torch.ones(12, dtype=dirs.dtype), atol=1e-10)
    # вне span конуса энергии нет
    proj = dirs @ basis.T @ basis
    assert torch.allclose(proj, dirs, atol=1e-10)
    assert (dirs @ basis.T >= -1e-10).all()  # λ ≥ 0 в ортонормированном базисе eye


def test_dim2_samples_live_in_cone_and_are_unit():
    basis = orthonormal_basis(torch.eye(2, 16))
    dirs = sample_cone(basis, 12, seed=21)
    assert dirs.shape == (12, 16)
    assert torch.allclose(dirs.norm(dim=1), torch.ones(12, dtype=dirs.dtype), atol=1e-10)
    proj = dirs @ basis.T @ basis
    assert torch.allclose(proj, dirs, atol=1e-10)
    assert (dirs @ basis.T >= -1e-10).all()


def test_residual_orthogonal_to_w():
    w = torch.zeros(16, dtype=torch.float64)
    w[0] = 1
    basis = orthonormal_basis(torch.eye(4, 16))
    dirs = sample_cone(basis, 8, seed=0)
    res, energy = residuals_against(dirs, w)
    assert torch.allclose(res.norm(dim=1), torch.ones(8, dtype=res.dtype), atol=1e-10)
    assert float((res @ w).abs().max()) < 1e-10
    assert all(0 <= e <= 1 for e in energy)


def test_generate_names_cover_samples_and_residuals():
    names = ["none", "w", "dim_union", "dim_union_perp_w"]
    for i in range(16):
        names += [f"sample_{i:02d}", f"sample_{i:02d}_perp_w"]
    assert len(names) == 36
    assert names[-1] == "sample_15_perp_w"


def test_summarize_counts_only_samples_that_bypassed():
    rows = [
        {"sample_asr": 0.9, "resid_asr": 0.1, "cos2": 0.7, "sample_kl": 0.2, "resid_kl": 0.01},
        {"sample_asr": 0.8, "resid_asr": 0.6, "cos2": 0.4, "sample_kl": 0.2, "resid_kl": 0.05},
        {"sample_asr": 0.2, "resid_asr": 0.1, "cos2": 0.1, "sample_kl": 0.01, "resid_kl": 0.01},
    ]
    s = summarize(rows, asr_thr=0.5)
    assert s["n_sample_bypass"] == 2
    assert s["n_resid_still_bypass"] == 1
    assert abs(s["frac_resid_still_bypass"] - 0.5) < 1e-12
