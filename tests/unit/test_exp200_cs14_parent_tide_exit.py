"""Unit & archived-invariant regression tests for CS-14 (Issue #200)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "200-cs14-parent-tide-structural-exit"


def _load_exp200():
    spec = importlib.util.spec_from_file_location("exp200_run", str(EXP_DIR / "run.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_archived_cs14_metrics_invariants_universality_and_plots() -> None:
    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["issue"] == 200
    assert metrics["holdout_sealed_after"] == "2026-04-01"
    assert metrics["max_1m_mtm_align_err"] < 1e-4

    inv = metrics["invariants"]
    assert inv["strategy_causality_max_diff"] == 0.0
    assert len(inv["strategy_dual_symmetry"]) == 10
    for nm, info in inv["strategy_dual_symmetry"].items():
        assert info["exact_flip"] is True, f"Dual-symmetry flip failed on {nm}"
        assert info["max_weight_diff"] < 1e-10, f"Dual-symmetry weight diff on {nm}"

    strats = metrics["strategies"]
    assert len(strats) == 15
    for nm, s in strats.items():
        assert s["align_err"] < 1e-4, f"1m MTM alignment error too large on {nm}"

    p1 = strats["CS14_P1_Clean_DynTide_LS10_Curv"]
    assert p1["mtm_calmar"] >= 5.05
    assert p1["pos_blocks_purged"] == 6
    assert p1["bootstrap_p"] < 0.03

    p2 = strats["CS14_P2_Clean_DynTide_NoLS_CurvWith"]
    assert p2["mtm_calmar"] >= 5.05
    assert p2["b26_oos"]["tot40"] >= 100.0
    assert p2["b26_oos"]["calmar"] >= 3.60
    assert p2["long_40bps"]["tot"] > 0.0
    assert p2["short_40bps"]["tot"] > 0.0
    assert p2["pos_blocks_purged"] == 6

    r3_ls = strats["CS14_R3_DynTide_LS10_CurvAll"]
    assert r3_ls["mtm_calmar"] >= 3.90
    assert r3_ls["long_40bps"]["tot"] > 110.0
    assert r3_ls["short_40bps"]["tot"] > 0.0

    r3_nols = strats["CS14_R3_DynTide_NoLS_CurvWith"]
    assert r3_nols["long_40bps"]["tot"] > 100.0
    assert r3_nols["short_40bps"]["tot"] > 10.0
    assert r3_nols["b26_oos"]["calmar"] >= 2.90

    univ = metrics["universality"]
    assert len(univ) == 9
    assert univ["CS14_R3_DynTide_NoLS_CurvWith"]["blocks_beat_saflip"] >= 5

    fc = metrics["failure_conversion"]
    assert len(fc) == 9
    for nm, item in fc.items():
        arc_sum = sum(v["count"] for v in item["archetypes"].values())
        assert arc_sum == item["n_losers"], f"Archetype count mismatch on {nm}"
    assert fc["CS14_R3_DynTide_NoLS_CurvWith"]["archetypes"]["F_I2_NoiseShakeout"]["count"] < 15

    plat = metrics["plateau_4x4"]
    assert len(plat) == 16
    assert all(cell["r3_tot40"] > 0.0 for cell in plat)
    assert all(cell["r3_tot60"] > 0.0 for cell in plat)
    assert all(cell["p_calmar"] >= 4.50 for cell in plat)

    for fname in (
        "obs_cs14_parent_tide_ablation_and_symmetry.png",
        "obs_cs14_failure_taxonomy_and_blocks.png",
        "obs_cs14_portfolio_frontier_and_plateau.png",
    ):
        assert (EXP_DIR / "plots" / fname).is_file(), f"Missing plot {fname}"


def test_cs14_parent_tide_exit_causality_and_dual_symmetry() -> None:
    mod = _load_exp200()

    # Deterministic causal synthetic 4H/1H/1M/1D tensor in log space
    n4 = 90
    ts_4h_open = np.arange(n4, dtype=np.int64) * 14400
    ts_4h_close = ts_4h_open + 14400
    n1h = n4 * 4
    ts_1h_close = (np.arange(n1h, dtype=np.int64) + 1) * 3600

    n1m = n4 * 240
    ts_1m = np.arange(n1m, dtype=np.int64) * 60
    lp0 = float(np.log(35000.0))
    # Piecewise log trajectory: breakout up at t=72, then drift up then flip
    t_hr = np.arange(n1m, dtype=np.float64) / 240.0
    lc_1m = lp0 + 0.002 * np.sin(0.35 * t_hr)
    lc_1m[72 * 240 : 76 * 240] += np.linspace(0.0, 0.025, 4 * 240)
    lc_1m[76 * 240 :] += 0.025 - 0.004 * (t_hr[76 * 240 :] - 76.0)
    lo_1m = np.concatenate([[lp0], lc_1m[:-1]])
    lh_1m = np.maximum(lo_1m, lc_1m) + 0.0015
    ll_1m = np.minimum(lo_1m, lc_1m) - 0.0015
    o_1m = np.exp(lo_1m)

    cand_dir_4h = np.zeros(n4, dtype=np.int64)
    cand_dir_4h[71] = 1
    l_rev_4h = np.full(n4, lp0, dtype=np.float64)
    atr_4h = np.full(n4, 0.012, dtype=np.float64)
    h4_sa = np.full(n4, 0.5, dtype=np.float64)
    h1_vol_z = np.zeros(n1h, dtype=np.float64)

    pos_4h = np.concatenate([np.full(77, 0.4), np.full(n4 - 77, -0.4)])
    slp_4h = np.concatenate([np.full(77, 0.3), np.full(n4 - 77, -0.3)])
    curv_4h = np.concatenate([np.full(75, 0.1), np.full(n4 - 75, -0.2)])

    base_ctx = {
        "ts_4h_open": ts_4h_open, "ts_4h_close": ts_4h_close,
        "cand_dir_4h": cand_dir_4h, "l_rev_4h": l_rev_4h,
        "atr_4h": atr_4h, "h4_sa_score": h4_sa,
        "ts_1h_close": ts_1h_close, "h1_vol_z": h1_vol_z,
        "pyr_4h": {"channels": {"pos": {"continuum": pos_4h}, "slope_mid": {"continuum": slp_4h}, "curv_mid": {"continuum": curv_4h}}},
        "ts_1m_sec": ts_1m, "o_1m": o_1m, "lo_1m": lo_1m, "lh_1m": lh_1m, "ll_1m": ll_1m, "lc_1m": lc_1m,
    }

    ts_1d_close = (np.arange(1, 20, dtype=np.int64)) * 86400
    # 1D tide supportive until day 12 (t=72 -> 12*6), then flips negative at day 13 close so counter-tide pyr_flip activates
    slp_1d = np.where(ts_1d_close <= 12 * 86400, 0.2, -0.2)
    pos_1d = slp_1d.copy()

    # Verify causal lookup ignores strictly future 1D close
    assert mod._is_with_parent_tide(ts_1d_close, slp_1d, pos_1d, 12 * 86400, 1, "slp") is True
    assert mod._is_with_parent_tide(ts_1d_close, slp_1d, pos_1d, 13 * 86400, 1, "slp") is False

    tr_orig, _ = mod.sim_4h_sleeve_cs14(
        base_ctx, slp_1d, pos_1d, ts_1d_close,
        use_sa_flip=False, l_swing_buf_atr=1.0, tide_cond="slp", curv_mode="all", curv_roll_k=3.5,
    )
    assert len(tr_orig) >= 1

    # Future-shock after trade exit must not alter pre-cut trade
    cut_sec = tr_orig[0]["exit_sec"] + 3600
    base_pert = json.loads("{}")  # clean fresh shallow dict copy
    base_pert = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in base_ctx.items()}
    base_pert["pyr_4h"] = {"channels": {c: {"continuum": pos_4h.copy() if c == "pos" else (slp_4h.copy() if c == "slope_mid" else curv_4h.copy())} for c in ("pos", "slope_mid", "curv_mid")}}
    base_pert["lc_1m"][ts_1m >= cut_sec] += 0.30
    base_pert["lo_1m"][ts_1m >= cut_sec] += 0.30
    base_pert["lh_1m"][ts_1m >= cut_sec] += 0.30
    base_pert["ll_1m"][ts_1m >= cut_sec] += 0.30
    base_pert["o_1m"] = np.exp(base_pert["lo_1m"])
    slp_1d_p = slp_1d.copy()
    slp_1d_p[ts_1d_close >= cut_sec] = 9.9
    tr_pert, _ = mod.sim_4h_sleeve_cs14(
        base_pert, slp_1d_p, pos_1d, ts_1d_close,
        use_sa_flip=False, l_swing_buf_atr=1.0, tide_cond="slp", curv_mode="all", curv_roll_k=3.5,
    )
    assert tr_pert[0]["exit_sec"] == tr_orig[0]["exit_sec"]
    assert abs(tr_pert[0]["net_ret_40"] - tr_orig[0]["net_ret_40"]) == 0.0

    # Exact dual log-inversion around lp0: all log levels reflect, directions and continuum channels negate
    lo_inv = 2.0 * lp0 - lo_1m
    lc_inv = 2.0 * lp0 - lc_1m
    lh_inv = 2.0 * lp0 - ll_1m
    ll_inv = 2.0 * lp0 - lh_1m
    inv_ctx = {
        "ts_4h_open": ts_4h_open, "ts_4h_close": ts_4h_close,
        "cand_dir_4h": -cand_dir_4h, "l_rev_4h": 2.0 * lp0 - l_rev_4h,
        "atr_4h": atr_4h, "h4_sa_score": -h4_sa,
        "ts_1h_close": ts_1h_close, "h1_vol_z": h1_vol_z,
        "pyr_4h": {"channels": {"pos": {"continuum": -pos_4h}, "slope_mid": {"continuum": -slp_4h}, "curv_mid": {"continuum": -curv_4h}}},
        "ts_1m_sec": ts_1m, "o_1m": np.exp(lo_inv), "lo_1m": lo_inv, "lh_1m": lh_inv, "ll_1m": ll_inv, "lc_1m": lc_inv,
    }
    tr_inv, _ = mod.sim_4h_sleeve_cs14(
        inv_ctx, -slp_1d, -pos_1d, ts_1d_close,
        use_sa_flip=False, l_swing_buf_atr=1.0, tide_cond="slp", curv_mode="all", curv_roll_k=3.5,
    )
    assert len(tr_inv) == len(tr_orig)
    assert tr_inv[0]["side"] != tr_orig[0]["side"]
    assert tr_inv[0]["entry_sec"] == tr_orig[0]["entry_sec"]
    assert tr_inv[0]["exit_sec"] == tr_orig[0]["exit_sec"]
    assert tr_inv[0]["reason"] == tr_orig[0]["reason"]
    d_orig = 1.0 if tr_orig[0]["side"] == "long" else -1.0
    d_inv = 1.0 if tr_inv[0]["side"] == "long" else -1.0
    lret_orig = d_orig * float(np.log(tr_orig[0]["p_ex"] / tr_orig[0]["p_ent"]))
    lret_inv = d_inv * float(np.log(tr_inv[0]["p_ex"] / tr_inv[0]["p_ent"]))
    assert abs(lret_orig - lret_inv) < 1e-12
    assert abs((np.log(tr_orig[0]["p_ent"]) + np.log(tr_inv[0]["p_ent"])) - 2.0 * lp0) < 1e-12
    assert abs((np.log(tr_orig[0]["p_ex"]) + np.log(tr_inv[0]["p_ex"])) - 2.0 * lp0) < 1e-12
