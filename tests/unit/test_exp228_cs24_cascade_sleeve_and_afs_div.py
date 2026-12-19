"""Regression & integrity tests for CS-24 (#228): Cascade/Pyramid/AFS Library, PyrMacroAlign, S4 & AFS Divergence."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "228-cs24-pyrmacro-4th-sleeve-cascade-lib-and-afs-divergence"


def test_cs24_artifacts_and_holdout_seal() -> None:
    for rel in (
        "config.yaml",
        "run.py",
        "metrics.json",
        "record.md",
        "plots/obs_cs24_pyrmacro_4x4_and_pure0.png",
        "plots/obs_cs24_s4_cascade_sleeve_and_blend.png",
        "plots/obs_cs24_afs_divergence_anatomy.png",
        "plots/obs_cs24_afs_i4_loso_and_trade_sep.png",
    ):
        p = EXP_DIR / rel
        assert p.is_file() and p.stat().st_size > 0, f"Missing CS-24 artifact: {p}"

    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["issue"] == 228
    assert metrics["experiment_id"] == "CS-24"
    assert metrics["holdout_sealed_after"] == "2026-04-01"
    assert len(metrics["h1_pyrmacro_align"]["plateau_4x4"]) == 16
    assert len(metrics["h4_portfolio"]["scorecard"]) == 17


def test_cs24_invariants_and_findings() -> None:
    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    inv = metrics["invariants"]
    assert inv["all_invariants_passed"] is True
    assert inv["f6_causality_max_diff"] == 0.0
    assert inv["pyr_causality_max_diff"] == 0.0
    assert inv["afs_causality_max_diff"] == 0.0
    assert inv["strategy_causality_max_diff"] == 0.0
    assert inv["f6_dual_even_max_err"] < 1e-10
    assert inv["pyr_dual_odd_max_err"] < 1e-10
    assert inv["afs_dual_odd_max_err"] < 1e-10
    assert inv["afs_dual_even_max_err"] < 1e-10
    assert inv["max_1m_mtm_align_err"] < 1e-4

    assert len(inv["strategy_dual_symmetry"]) == 9
    for name, info in inv["strategy_dual_symmetry"].items():
        assert info["exact_flip"] is True, f"Dual flip failed on {name}"
        assert info["max_w_err"] < 1e-10
        assert info["max_log_pnl_err"] < 1e-10

    # Benchmark parity + H1 + H2
    sc = {r["strategy"]: r for r in metrics["h4_portfolio"]["scorecard"]}
    assert sc["CS22_Base_Combo"]["calmar"] == 6.07
    assert sc["CS22_E4_Combo_M1ChopDamper"]["calmar"] == 6.21
    assert sc["CS22_E4_Combo_M1ChopDamper"]["b26_calmar"] == 4.72
    assert sc["CS22_Base_Pure0"]["calmar"] == 4.15
    assert sc["CS23_Pure0_E4_M1Chop"]["b26_calmar"] == 4.13
    assert metrics["h1_pyrmacro_align"]["plateau_summary"]["beats_cal"] >= 12
    assert sc["CS24_M4_E4_PyrHardVeto"]["pf_40"] > 3.0
    assert abs(metrics["h2_s4_cascswing"]["daily_corr_vs_cs22_e4"]["S4a_CascSw_Dual"]) < 0.20
    assert sc["CS24_B1_E4_Plus_S4a"]["calmar"] > sc["CS22_E4_Combo_M1ChopDamper"]["calmar"]
    assert sc["CS24_B1_E4_Plus_S4a"]["b26_calmar"] > sc["CS22_E4_Combo_M1ChopDamper"]["b26_calmar"]

    # H3: AFS lead -> Exhaust positive IC & OuterBand RegDiv > Confirm NewExt across all 7 scales
    ll_rows = metrics["h3_afs_price_divergence"]["anatomy"]["lead_lag"]
    assert len(ll_rows) == 7
    assert all(r["ic_lead_exhaust"] > 0.10 for r in ll_rows)
    div_rows = metrics["h3_afs_price_divergence"]["anatomy"]["peak_trough_divergence"]
    assert all(r["reg_div_outer_band"]["p_swrev_pct"] > r["confirm_new_ext"]["p_swrev_pct"] for r in div_rows)

    # F7_AFS_Div improves mean Pooled & LOSO on Y_I4_exhaust & Y_I4_swing_rev
    for tgt in ("Y_I4_exhaust", "Y_I4_swing_rev"):
        rows = metrics["h3_afs_price_divergence"]["f7_to_i4_audit"][tgt]
        assert statistics.mean(r["f7_pooled_auc"] for r in rows) > statistics.mean(r["base_pooled_auc"] for r in rows)
        assert statistics.mean(r["f7_loso_auc"] for r in rows) > statistics.mean(r["base_loso_auc"] for r in rows)

    rec_txt = (EXP_DIR / "record.md").read_text(encoding="utf-8")
    for tok in ("K-172", "K-173", "K-174", "K-175", "3.07", "4.79", "0.1763", "47.8%", "2026-04-01"):
        assert tok in rec_txt, f"Missing audited figure '{tok}' in CS-24 record.md"
