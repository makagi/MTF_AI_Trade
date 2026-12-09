"""Unit & archived-invariant regression tests for CS-13 (Issue #198)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "198-cs13-structural-exit-replacement"


def _load_exp198():
    spec = importlib.util.spec_from_file_location("exp198_run", str(EXP_DIR / "run.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_archived_cs13_metrics_invariants_universality_and_plots() -> None:
    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["issue"] == 198
    assert metrics["holdout_sealed_after"] == "2026-04-01"
    assert metrics["max_1m_mtm_align_err"] < 1e-4

    inv = metrics["invariants"]
    assert inv["strategy_causality_max_diff"] == 0.0
    assert len(inv["strategy_dual_symmetry"]) == 12
    for nm, info in inv["strategy_dual_symmetry"].items():
        assert info["exact_flip"] is True, f"Dual-symmetry flip failed on {nm}"
        assert info["max_weight_diff"] < 1e-10, f"Dual-symmetry weight diff on {nm}"

    strats = metrics["strategies"]
    assert len(strats) == 14
    for nm, s in strats.items():
        assert s["align_err"] < 1e-4, f"1m MTM alignment error too large on {nm}"

    p2 = strats["CS13_P2_Clean_LSwingCurv"]
    assert p2["mtm_calmar"] >= 4.90
    assert p2["b26_oos"]["calmar"] >= 3.10
    assert p2["pos_blocks_purged"] == 6
    assert p2["bootstrap_p"] < 0.05

    r3_lswing = strats["CS13_R3_LSwing10_CurvRoll"]
    assert r3_lswing["full_40bps"]["tot"] > 85.0
    assert r3_lswing["full_60bps"]["tot"] > 50.0
    assert r3_lswing["b26_oos"]["calmar"] > 2.30

    r3_pyr = strats["CS13_R3_PyrStructFlip"]
    assert r3_pyr["long_40bps"]["tot"] > 30.0
    assert r3_pyr["short_40bps"]["tot"] > 15.0

    univ = metrics["universality"]
    assert len(univ) == 8
    assert univ["CS13_R3_PyrStructFlip"]["min_side_tot40"] > 0.0
    assert univ["CS13_R3_LSwing10_CurvRoll"]["short_tot40"] < 0.0

    fc = metrics["failure_conversion"]
    assert len(fc) == 8
    for nm, item in fc.items():
        arc_sum = sum(v["count"] for v in item["archetypes"].values())
        assert arc_sum == item["n_losers"], f"Archetype count mismatch on {nm}"
    assert (
        fc["CS13_R3_LSwing10_CurvRoll"]["archetypes"]["F_I2_NoiseShakeout"]["count"]
        < fc["CS13_R3_Ref_OppChop_SaFlip"]["archetypes"]["F_I2_NoiseShakeout"]["count"]
    )

    plat = metrics["plateau_4x4"]
    assert len(plat) == 16
    assert all(cell["r3_tot40"] > 0.0 for cell in plat)
    assert all(cell["p2_calmar"] > 4.2 for cell in plat)

    for fname in (
        "obs_cs13_structural_exit_ablation_and_symmetry.png",
        "obs_cs13_failure_taxonomy_before_after.png",
        "obs_cs13_portfolio_frontier_and_plateau.png",
    ):
        assert (EXP_DIR / "plots" / fname).is_file(), f"Missing plot {fname}"


def test_scan_1m_chand_and_lswing_dual_log_symmetry() -> None:
    mod = _load_exp198()
    p0 = 40000.0
    lp0 = float(np.log(p0))
    ts_1m = np.arange(0, 600, 60, dtype=np.int64)

    # Synthetic 1m trajectory that first drifts up slightly, crosses l_stop_log at t=240, and hits Chandelier later at t=420
    l_open = lp0 + np.array([0.000, 0.003, 0.004, 0.002, -0.004, -0.015, -0.018, -0.058, -0.012, -0.010])
    l_high = l_open + 0.002
    l_low = l_open - np.array([0.001, 0.001, 0.002, 0.005, 0.012, 0.004, 0.003, 0.004, 0.002, 0.002])

    o_long = np.exp(l_open)
    # Mirror in log space around lp0: lh_inv = 2*lp0 - l_low, ll_inv = 2*lp0 - l_high
    o_short = np.exp(2.0 * lp0 - l_open)
    lh_short = 2.0 * lp0 - l_low
    ll_short = 2.0 * lp0 - l_high

    entry_atr = 0.010
    k_chand = 5.5
    l_stop_long = lp0 - 0.010
    l_stop_short = 2.0 * lp0 - l_stop_long

    st_l, sec_l, px_l, ext_l, rsn_l = mod._scan_1m_chand_and_lswing(
        ts_1m, o_long, l_high, l_low, 0, 600, 1, lp0, k_chand, entry_atr, l_stop_long
    )
    st_s, sec_s, px_s, ext_s, rsn_s = mod._scan_1m_chand_and_lswing(
        ts_1m, o_short, lh_short, ll_short, 0, 600, -1, lp0, k_chand, entry_atr, l_stop_short
    )

    assert st_l is True and st_s is True
    assert sec_l == sec_s == 240 + 60
    assert rsn_l == rsn_s == "1m_lswing_inv"
    assert abs((np.log(px_l) + np.log(px_s)) - 2.0 * lp0) < 1e-12
    assert abs((ext_l + ext_s) - 2.0 * lp0) < 1e-12

    # When L_swing is disabled (None), Chandelier stop catches the drop later at k_chand * entry_atr
    st_c, sec_c, _, _, rsn_c = mod._scan_1m_chand_and_lswing(
        ts_1m, o_long, l_high, l_low, 0, 600, 1, lp0, k_chand, entry_atr, None
    )
    assert st_c is True
    assert rsn_c == "1m_chand"
    assert sec_c >= sec_l
