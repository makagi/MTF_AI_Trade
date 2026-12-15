"""Regression & integrity tests for CS-16 (#212): Universal Scale-Relative Portfolio Integration & Blind MOR."""

from __future__ import annotations

import json
from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "212-cs16-universal-spectrum-portfolio"


def test_cs16_artifacts_and_holdout_seal() -> None:
    for rel in (
        "config.yaml",
        "run.py",
        "metrics.json",
        "record.md",
        "plots/obs_cs16_portfolio_equity_and_blocks.png",
        "plots/obs_cs16_ablation_and_4x4_plateau.png",
        "plots/obs_cs16_universal_vs_fixed32_and_invariants.png",
        "review/gallery_stageA.md",
        "review/gallery_stageB.md",
        "review/answer_key.json",
        "review/observations.yaml",
    ):
        p = EXP_DIR / rel
        assert p.is_file() and p.stat().st_size > 0, f"Missing CS-16 artifact: {p}"

    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["issue"] == 212
    assert metrics["experiment_id"] == "CS-16"
    assert metrics["holdout_sealed_after"] == "2026-04-01"
    assert metrics["max_1m_mtm_align_err"] < 1e-4
    assert len(metrics["plateau_4x4"]) == 16
    assert len(metrics["strategies"]) == 15


def test_cs16_invariants_diagnostics_and_mor_completeness() -> None:
    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    inv = metrics["invariants"]
    assert inv["all_invariants_passed"] is True
    assert inv["u_z_causality_max_diff"] == 0.0
    assert inv["strategy_causality_max_diff"] == 0.0
    assert inv["u_z_dual_sym_max_err"] < 1e-10
    assert len(inv["strategy_dual_symmetry"]) == 5
    for name, info in inv["strategy_dual_symmetry"].items():
        assert info["exact_flip"] is True, f"Dual flip failed on {name}"
        assert info["max_weight_diff"] < 1e-10
        assert info["max_log_ret_diff"] < 1e-10

    pl = metrics["signal_diagnostics"]["pooled_vs_loso_b26"]
    for tgt in ("Y_I3_lvl_hold", "Y_I4_exhaust", "Y_I5_macro_trend"):
        assert pl[tgt]["b26_band_pearson_r"] > 0.99

    obs = yaml.safe_load((EXP_DIR / "review" / "observations.yaml").read_text(encoding="utf-8"))
    assert len(obs["cases"]) == 10
    for c in obs["cases"]:
        assert c["stage_a_call"] in ("long", "skip")
        assert c["revealed_label"] in ("M1", "C1", "C2")
    assert obs["summary"]["stage_a_accuracy_score"] == 0.8
    assert obs["summary"]["step2_escalated_accuracy_score"] == 1.0
    assert len(obs["summary"]["candidate_hypotheses"]) >= 3

    rec_txt = (EXP_DIR / "record.md").read_text(encoding="utf-8")
    for tok in ("CONSTRAINED", "5.14", "3.66", "0/16", "8/10", "2026-04-01"):
        assert tok in rec_txt, f"Missing expected audited figure '{tok}' in record.md"
