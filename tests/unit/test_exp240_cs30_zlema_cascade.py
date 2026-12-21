"""Integrity and regression checks for CS-30 (#240) Pure-ZLEMA Pair Kinematics & Cascade Chain."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE/experiments/240-cs30-zlema-pair-kinematics-and-cascade-chain"
LINEAGE_PATH = REPO_ROOT / "03_KNOWLEDGE/knowledge-lineage.md"


def test_cs30_real_data_invariants_and_holdout_seal() -> None:
    data = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert data["issue"] == 240
    assert data["experiment_id"] == "240-cs30-zlema-pair-kinematics-and-cascade-chain"
    assert data["holdout_sealed_after"].startswith("2026-04-01")

    inv = data["invariants_real_1h"]
    assert inv["all_passed"] is True
    assert inv["causality_max_abs_diff"] == 0.0
    assert inv["causality_discrete_mismatches"] == 0
    assert inv["dual_max_even_err"] < 1e-10
    assert inv["dual_max_odd_err"] < 1e-10
    assert inv["dual_discrete_mismatches"] == 0


def test_cs30_cross_tf_fractal_universality_and_h2_h5_sync() -> None:
    data = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))

    # H1 & H3: Universal across ALL 4 timeframes (1m / 1h / 4h / 1d)
    for tf in ("1m", "1h", "4h", "1d"):
        r = data["h1_h3_by_timeframe"][tf]
        assert r["gap_law"]["spread_wide_minus_tight_pt"] < -15.0
        assert r["overshoot_median_penalty_pt"] < -10.0

        c = r["cascade"]
        assert c["te_ratio_up_over_dn"] > 1.4
        brk_co_div = c["breakdown_by_align"]["co_aligned"]["DIVERGING_TREND"]
        brk_ct_x = c["breakdown_by_align"]["counter_aligned"]["COUNTER_CROSS_APPROACH"]
        assert (brk_ct_x - brk_co_div) > 65.0

        ign_co_div = c["ignition_by_align"]["co_aligned"]["DIVERGING_TREND"]
        ign_ct_cd = c["ignition_by_align"]["counter_aligned"]["COUNTER_DIVERGING"]
        assert (ign_co_div - ign_ct_cd) > 50.0

        tb = c["two_hop_breakdown"]
        assert tb["both_trend"]["b26_pct"] < tb["parent_conv_front"]["b26_pct"] < tb["both_broken"]["b26_pct"]
        assert tb["both_broken"]["b26_pct"] > 85.0

    # H2: 3x6 separation (INSIDE x COUNTER_DIVERGING negative vs INSIDE x CONVERGING positive in Disc & Conf)
    m36 = {(r["price_pos"], r["state"]): r for r in data["h2_1h_pair_kinematics"]["matrix_3x6"]}
    assert m36[("INSIDE_CORRIDOR", "COUNTER_DIVERGING")]["drift_disc"] < -0.08
    assert m36[("INSIDE_CORRIDOR", "COUNTER_DIVERGING")]["drift_conf"] < -0.08
    assert m36[("INSIDE_CORRIDOR", "CONVERGING_PULLBACK")]["drift_disc"] > 0.03
    assert m36[("INSIDE_CORRIDOR", "CONVERGING_PULLBACK")]["drift_conf"] > 0.03

    # H4: 6x6 handoff collapse separation (DIVxDIV << CTR_XxCONV)
    m66_h = {(r["child"], r["parent"]): r for r in data["h4_1h_6x6_coupled"]["handoff_collapse_6x6"]}
    assert m66_h[("COUNTER_CROSS_APPROACH", "CONVERGING_PULLBACK")]["collapse_b26_pct"] - m66_h[("DIVERGING_TREND", "DIVERGING_TREND")]["collapse_b26_pct"] > 25.0

    # H5: Honest standalone entry audit recorded (0.40% RT cost, U3 gross positive but net negative)
    h5 = data["h5_decision_utility"]
    assert h5["round_trip_cost_pct"] == 0.4
    u3_dyn = h5["cohorts"]["U3_Cascade_Ignition"]["dynamic_cascade_exit"]
    assert u3_dyn["gross_ev_pct"] > 0.25
    assert u3_dyn["net_ev_pct"] < 0.0

    # All 4 plots exist and are non-trivial PNGs
    for png in (
        "obs_cs30_h1h3_cross_tf_fractal_cascade_universality.png",
        "obs_cs30_h4_6x6_coupled_matrices.png",
        "obs_cs30_h5_pure_zlema_decision_utility.png",
        "obs_cs30_h3_spacetime_hovmoller_maps.png",
    ):
        p = EXP_DIR / "plots" / png
        assert p.exists() and p.stat().st_size > 10_000

    # Record & knowledge-lineage sync
    rec_txt = (EXP_DIR / "record.md").read_text(encoding="utf-8")
    for tok in ("K-196", "K-197", "K-198", "K-199", "2026-04-01"):
        assert tok in rec_txt

    lin_txt = LINEAGE_PATH.read_text(encoding="utf-8")
    for tok in ("7.8.0", "CS-30 (#240)", "K-196", "K-197", "K-198", "K-199"):
        assert tok in lin_txt
