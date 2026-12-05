"""Unit tests for CS-05D (#177): Dynamic Trail-Retrace Grid & Compact 4-Layer Brake."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP177_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "177-cs05d-dynamic-trail-retrace-and-compact-4layer"
RUN_PATH = EXP177_DIR / "run.py"
CONFIG_PATH = EXP177_DIR / "config.yaml"
METRICS_PATH = EXP177_DIR / "metrics.json"
RECORD_PATH = EXP177_DIR / "record.md"
PLOTS_DIR = EXP177_DIR / "plots"

_spec = importlib.util.spec_from_file_location("exp177_cs05d_mod", str(RUN_PATH))
assert _spec is not None and _spec.loader is not None
exp177 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp177)


def test_simulate_trail_retrace_unpinning_causality_and_dual_symmetry():
    # Construct synthetic 1M log path breaking L_rev = 0.0 with atr4 = 0.01:
    n = 60
    lo = np.full(n, -0.002, dtype=float)
    lh = np.full(n, -0.001, dtype=float)
    ll = np.full(n, -0.003, dtype=float)

    atr4 = 0.01
    l_rev = 0.0
    # Bar 6 reaches 0.30 ATR -> breaks dc=0.25 (< dc=0.75); Bar 7 retraces below L_rev=0.0 -> pinned fill!
    lh[6] = 0.0030
    lo[6] = 0.0020
    ll[6] = 0.0010
    ll[7] = -0.0002
    # Bar 10 rises to 0.90 ATR -> confirms dc=0.75; stays above 0.55 ATR until Bar 14 dips to 0.30 ATR -> unpinned fill at +0.40 ATR!
    lo[10:14] = 0.0060
    lh[10] = 0.0090
    lh[11:14] = 0.0065
    ll[10:14] = 0.0055
    lo[14] = 0.0045
    lh[14] = 0.0050
    ll[14] = 0.0030

    # At dc=0.25, d_trail=0.50: confirms at bar 6 and pins at L_rev = 0.0 on bar 7
    r_pin = exp177.simulate_trail_retrace_1m(lh, ll, lo, l_rev, atr4, d_val=1, delta_conf=0.25, d_trail=0.50, i0=0, i_brk_lim=20, max_ret_bars=30)
    assert r_pin["broken"] and r_pin["filled"] and (not r_pin["unpinned"])
    assert r_pin["j_brk"] == 6 and r_pin["u_fill"] == 7
    assert abs(r_pin["trail_lift_atr"]) < 1e-12

    # At dc=0.75, d_trail=0.50: confirms at bar 10 and fills unpinned strictly above L_rev (+0.40 ATR) at bar 14
    r_unp = exp177.simulate_trail_retrace_1m(lh, ll, lo, l_rev, atr4, d_val=1, delta_conf=0.75, d_trail=0.50, i0=0, i_brk_lim=20, max_ret_bars=30)
    assert r_unp["broken"] and r_unp["filled"] and r_unp["unpinned"]
    assert r_unp["j_brk"] == 10 and r_unp["u_fill"] == 14
    assert abs(r_unp["trail_lift_atr"] - 0.40) < 1e-12

    # Strict causality: perturbing bars strictly after u_fill has zero effect
    lh_shock, ll_shock, lo_shock = lh.copy(), ll.copy(), lo.copy()
    lh_shock[15:] += 0.5
    ll_shock[15:] -= 0.5
    lo_shock[15:] += 0.2
    r_caus = exp177.simulate_trail_retrace_1m(lh_shock, ll_shock, lo_shock, l_rev, atr4, d_val=1, delta_conf=0.75, d_trail=0.50, i0=0, i_brk_lim=20, max_ret_bars=30)
    assert r_caus["u_fill"] == r_unp["u_fill"]
    assert r_caus["px_fill"] == r_unp["px_fill"]
    assert r_caus["entry_improv"] == r_unp["entry_improv"]

    # Exact dual log-inversion around log(p0) = 0 -> lo=-lo, lh=-ll, ll=-lh, l_rev=-l_rev, d_val=-1
    r_dual = exp177.simulate_trail_retrace_1m(-ll, -lh, -lo, -l_rev, atr4, d_val=-1, delta_conf=0.75, d_trail=0.50, i0=0, i_brk_lim=20, max_ret_bars=30)
    assert r_dual["j_brk"] == r_unp["j_brk"]
    assert r_dual["u_fill"] == r_unp["u_fill"]
    assert r_dual["unpinned"] == r_unp["unpinned"]
    assert abs(r_dual["entry_improv"] - r_unp["entry_improv"]) < 1e-12
    assert abs(r_dual["trail_lift_atr"] - r_unp["trail_lift_atr"]) < 1e-12


def test_compact_4layer_matrix_and_logreg_determinism():
    rng = np.random.default_rng(1771)
    n_tr, n_te = 180, 60
    x_m1 = rng.normal(size=(n_tr + n_te, 14))
    x_h4 = rng.normal(size=(n_tr + n_te, 4))
    vz = rng.normal(size=n_tr + n_te)
    bd = rng.normal(size=n_tr + n_te)

    x19 = exp177.build_compact_4layer_matrix(x_m1, x_h4, vz)
    x20 = exp177.build_compact_4layer_matrix(x_m1, x_h4, vz, bd)
    assert x19.shape == (n_tr + n_te, 19)
    assert x20.shape == (n_tr + n_te, 20)

    y_tr = (x20[:n_tr, 0] - 0.5 * x20[:n_tr, 18] > 0.0).astype(float)
    p1, w1 = exp177.fit_predict_logreg_even_with_w(x20[:n_tr], y_tr, x20[n_tr:], l2=16.0)
    p2, w2 = exp177.fit_predict_logreg_even_with_w(x20[:n_tr], y_tr, x20[n_tr:], l2=16.0)
    assert np.all((p1 > 0.0) & (p1 < 1.0))
    assert np.max(np.abs(p1 - p2)) == 0.0
    assert np.max(np.abs(w1 - w2)) == 0.0


def test_exp177_archived_artifacts_and_audited_metrics():
    assert CONFIG_PATH.exists() and METRICS_PATH.exists() and RECORD_PATH.exists() and RUN_PATH.exists()

    for pname in (
        "obs_cs05d_trail_retrace_grid_heatmaps.png",
        "obs_cs05d_compact_4layer_1m_ablation.png",
        "obs_cs05d_unpinned_trail_anatomy_and_gate_cases.png",
    ):
        p = PLOTS_DIR / pname
        assert p.exists() and p.stat().st_size > 10000

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["issue"] == 177
    assert cfg["experiment_id"] == "CS-05D"
    assert cfg["holdout_partition"].startswith("Final Holdout (>= 2026-04-01)")
    assert len(cfg["hypotheses"]) == 2

    verified = exp177.verify_archived_metrics(METRICS_PATH)
    assert verified["status"] == "OK"

    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    grid = m["part1_trail_retrace_grid"]
    assert grid["N55_L_swing_dc25_dt50"]["n_breaks"] == 503
    assert grid["N55_L_swing_dc25_dt50"]["sa_aligned"]["fp15_win_pct"] == 56.74
    assert grid["N55_L_swing_dc100_dt75"]["unpinned_fill_pct"] == 100.0
    assert grid["N55_L_swing_dc100_dt75"]["sa_aligned"]["fp15_win_pct"] == 59.23
    assert grid["N55_L_swing_dc100_dt75"]["sa_aligned"]["mfe_mae"] == 1.354

    p2a = m["part2_compact_4layer_ablation"]["pool_2a_cs05c_baseline"]
    assert p2a["n_oos"] == 779
    assert p2a["models"]["Unified_H4_Plus_M1"]["auroc"] == 0.5838
    assert p2a["models"]["Unified_H4_M1_Plus_VolZ"]["auroc"] == 0.5939
    assert p2a["models"]["Unified_H4_M1_Plus_VolZ_Blend"]["auroc"] == 0.5947
    assert p2a["cascade_gates"]["Gate4b_Plus_19f_ge_Q60"]["hold_rate_pct"] == 52.07
