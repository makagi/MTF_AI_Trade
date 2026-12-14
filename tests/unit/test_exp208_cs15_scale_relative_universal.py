"""Regression & integrity tests for CS-15 (#208): Scale-Relative Universal Model Audit."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "208-cs15-scale-relative-universal-audit"


def test_cs15_artifacts_and_holdout_seal() -> None:
    for rel in (
        "config.yaml",
        "run.py",
        "metrics.json",
        "record.md",
        "plots/obs_cs15_cross_scale_loso_and_extrapolation.png",
        "plots/obs_cs15_universal_vs_perscale_and_ablation.png",
        "plots/obs_cs15_multispectrum_friction_and_cs14_lift.png",
    ):
        p = EXP_DIR / rel
        assert p.is_file() and p.stat().st_size > 0, f"Missing CS-15 artifact: {p}"

    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["metadata"]["issue"] == 208
    assert metrics["metadata"]["holdout_sealed_after"] == "2026-04-01"
    assert metrics["metadata"]["sigma_mode"] == "covariant"
    assert metrics["metadata"]["scale_reg_by_pool"] is True
    assert len(metrics["metadata"]["wf_b26_folds"]) == 5


def test_cs15_invariants_verdict_and_record_parity() -> None:
    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    s1 = metrics["stage1_invariants"]
    assert s1["all_invariants_passed"] is True
    assert s1["causality_feat_even_max_diff"] == 0.0
    assert s1["causality_feat_odd_max_diff"] == 0.0
    assert all(v == 0.0 for v in s1["causality_oos_max_diff"].values())
    assert s1["dual_sym_feat_even_max_err"] < 1e-10
    assert s1["dual_sym_feat_odd_max_err"] < 1e-10
    assert s1["dual_sym_target_max_err"] < 1e-10
    assert all(v < 1e-10 for v in s1["dual_sym_oos_max_err"].values())
    assert s1["zigzag_pivot_mismatches"] == 0
    assert s1["binary_label_mismatches"] == 0

    ver = metrics["verdict"]
    assert ver["overall_verdict"] == "SUPPORTED"
    assert ver["h1_pass"] is True
    assert ver["h1_n_groups_passed"] == 4
    assert ver["h2_pass"] is True
    assert ver["h2_long_scale_wins"] == 12
    assert ver["h3_pass"] is True

    # Verify non-fractal 8x friction boundary crosses k=4 (34h)
    fric = metrics["stage4_friction_and_spectrum"]
    assert fric["2"]["executable_pct"] < 50.0
    assert fric["3"]["executable_pct"] < 50.0
    assert fric["4"]["executable_pct"] > 50.0
    assert fric["8"]["executable_pct"] == 100.0

    rec_txt = (EXP_DIR / "record.md").read_text(encoding="utf-8")
    for tok in ("SUPPORTED", "9.452e-11", "0.7312", "12/14", "+93.70%", "2026-04-01"):
        assert tok in rec_txt, f"Missing expected audited figure '{tok}' in record.md"
