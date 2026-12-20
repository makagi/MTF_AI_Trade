"""Integrity and regression checks for CS-29 (#238) Independent Pure-ZLEMA S/R Physics."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE/experiments/238-cs29-zlema-independent-sr-physics-and-handoff"
LINEAGE_PATH = REPO_ROOT / "03_KNOWLEDGE/knowledge-lineage.md"


def test_cs29_real_data_invariants_and_holdout_seal() -> None:
    data = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert data["issue"] == 238
    assert data["experiment_id"] == "CS-29"
    assert data["holdout_sealed_after"].startswith("2026-04-01")
    assert data["dataset"]["end_1h"] < "2026-04-01"
    assert data["dataset"]["n_1h"] == 54767

    inv = data["invariants"]
    assert inv["all_invariants_passed"] is True
    assert inv["ladder_causality_max_diff"] == 0.0
    assert inv["active_sr_causality_max_diff"] == 0.0
    assert inv["causality_event_mismatches"] == 0
    assert inv["dual_even_max_err"] < 1e-10
    assert inv["dual_odd_max_err"] < 1e-10
    assert inv["dual_active_k_mismatches"] == 0
    assert inv["dual_touch_mismatches"] == 0
    assert inv["dual_handoff_mismatches"] == 0


def test_cs29_h1_h4_findings_plots_and_lineage_sync() -> None:
    data = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))

    # H1: Pure-ZLEMA holds > 50% across all 11 focal scales, close-break cliff, slope 5/5
    h1 = data["h1_sr_anatomy"]
    assert h1["pooled_b26"]["hold_pct"] > 55.0
    assert h1["pooled_b26"]["pflip_hold_pct"] > 55.0
    assert len(h1["per_k_b26"]) == 11
    for r in h1["per_k_b26"]:
        assert r["b26"]["hold_pct"] > 50.0
    assert h1["by_subtype"]["WICK_RECLAIM"]["b26"]["hold_pct"] - h1["by_subtype"]["CLOSE_BREAK"]["b26"]["hold_pct"] > 20.0
    assert h1["slope_with_beats_against_blocks"] == 5

    # H2: causal sr_health beats Q1 in 5/5 blocks & MFE/MAE increases monotonically Q1..Q5
    h2 = data["h2_active_scale"]
    assert h2["q5_beats_q1_blocks"] == 5
    mm = [q["b26"]["mfe_mae"] for q in h2["sr_health_quintiles"]]
    assert mm == sorted(mm) and mm[-1] > mm[0]

    # H3: wide_gap outperforms tight_gap on k+1 clean handoff in both Disc & Conf
    h3 = data["h3_handoff_mechanics"]
    assert h3["pooled_b26"]["n_resolved"] >= 5000
    d2 = {(r["parent_vel"], r["gap"]): r for r in h3["determinants_2x2_b26"]}
    assert d2[("vel_{k+1}>0", "wide_gap")]["disc"]["clean_handoff_kp1_pct"] > d2[("vel_{k+1}>0", "tight_gap")]["disc"]["clean_handoff_kp1_pct"]
    assert d2[("vel_{k+1}>0", "wide_gap")]["conf"]["clean_handoff_kp1_pct"] > d2[("vel_{k+1}>0", "tight_gap")]["conf"]["clean_handoff_kp1_pct"]

    for png in (
        "obs_cs29_h1_zlema_sr_hold_anatomy_by_k.png",
        "obs_cs29_h2_active_scale_k_distribution_and_resonance.png",
        "obs_cs29_h3_k_to_kp1_handoff_matrix_and_determinants.png",
        "obs_cs29_h4_real_chart_zlema_sr_and_handoff_cases.png",
    ):
        p = EXP_DIR / "plots" / png
        assert p.exists() and p.stat().st_size > 10_000

    rec_txt = (EXP_DIR / "record.md").read_text(encoding="utf-8")
    for tok in ("K-192", "K-193", "K-194", "K-195", "2026-04-01"):
        assert tok in rec_txt

    lin_txt = LINEAGE_PATH.read_text(encoding="utf-8")
    for tok in ("7.7.0", "CS-29 (#238)", "K-192", "K-193", "K-194", "K-195"):
        assert tok in lin_txt
