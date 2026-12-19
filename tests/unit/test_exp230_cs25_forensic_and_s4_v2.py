"""Integrity and regression checks for CS-25 (#230) experiment artifacts."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE/experiments/230-cs25-s4-plateau-r3-afs-longer-scale-loss-and-unused-features"
LINEAGE_PATH = REPO_ROOT / "03_KNOWLEDGE/knowledge-lineage.md"


def test_cs25_metrics_invariants_and_benchmark_parity() -> None:
    metrics_path = EXP_DIR / "metrics.json"
    assert metrics_path.exists()
    data = json.loads(metrics_path.read_text(encoding="utf-8"))

    assert data["issue"] == 230
    assert data["experiment_id"] == "CS-25"
    assert data["holdout_sealed_after"].startswith("2026-04-01")
    assert data["dataset"]["end_1h"] < "2026-04-01"

    inv = data["invariants"]
    assert inv["all_invariants_passed"] is True
    assert inv["cal_s1s5_causality_max_diff"] == 0.0
    assert inv["strategy_causality_max_diff"] == 0.0
    assert inv["cal_s1s5_dual_even_max_err"] < 1e-10
    assert inv["max_1m_mtm_align_err"] < 1e-4
    assert len(inv["strategy_dual_symmetry"]) == 14
    for sn, sd in inv["strategy_dual_symmetry"].items():
        assert sd["exact_flip"] is True, f"Dual flip missing for {sn}"
        assert sd["max_w_err"] < 1e-10
        assert sd["max_log_pnl_err"] < 1e-10

    # Benchmark parity against CS-22/CS-24
    e4 = data["strategies"]["CS22_E4_Combo_M1ChopDamper"]
    assert e4["full_40bps"]["n"] == 307
    assert round(e4["full_40bps"]["pf"], 2) == 2.60
    assert round(e4["mtm_calmar"], 2) == 6.21
    assert round(e4["b26_oos"]["calmar"], 2) == 4.72


def test_cs25_h1_to_h4_schema_and_record_lineage_sync() -> None:
    data = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))

    # H1 decoupled S4 solved N=0 across all 16+16 cells
    h1 = data["h1_decoupled_s4"]
    assert len(h1["s4a_grid"]) == 16
    assert len(h1["s4b_grid"]) == 16
    assert h1["s4a_active_cells_n20"] == 16
    assert h1["s4b_active_cells_n20"] == 16

    # H2c causal calibration eliminated S2 monopoly across all 7 focal scales
    sr = data["h2c_s1s5_calibration"]["state_shares_by_k"]
    assert len(sr) == 7
    for r in sr:
        assert r["cal_shares_pct"]["S2_MacroBox"] < r["raw_shares_pct"]["S2_MacroBox"]
        assert r["cal_shares_pct"]["S5_CounterTide"] > 15.0

    # H3 longer-scale audit covers k+0..k+4 for R3, 1D, S4a
    h3 = data["h3_longer_scale_loss_audit"]
    for grp in ("4H_R3", "1D_C1S1", "S4a_DecDual"):
        assert len(h3[grp]["by_delta"]) == 5

    # H4 unused feature scan
    h4 = data["h4_unused_feature_scan"]
    assert h4["n_unused_scanned"] >= 150
    assert len(h4["top10_discovery"]) == 10
    assert h4["top1_selected_from_disc"] is not None

    # 4 plots, record.md, config.yaml, lineage K-176..K-179
    for png in (
        "obs_cs25_h1_s4_decoupled_plateau.png",
        "obs_cs25_h2_r3_afs_shear_and_spectrum.png",
        "obs_cs25_h3_longer_scale_loss_counterfactual.png",
        "obs_cs25_h4_unused_feature_forensic_scan.png",
    ):
        p = EXP_DIR / "plots" / png
        assert p.exists() and p.stat().st_size > 10_000

    rec_txt = (EXP_DIR / "record.md").read_text(encoding="utf-8")
    for tok in ("K-176", "K-177", "K-178", "K-179", "pyr_logrv_lap12", "2026-04-01"):
        assert tok in rec_txt

    lin_txt = LINEAGE_PATH.read_text(encoding="utf-8")
    for tok in ("7.3.0", "CS-25 (#230)", "K-176", "K-177", "K-178", "K-179"):
        assert tok in lin_txt
