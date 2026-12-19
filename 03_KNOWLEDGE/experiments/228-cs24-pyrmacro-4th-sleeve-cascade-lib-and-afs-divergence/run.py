#!/usr/bin/env python3
"""CS-24 (#228): Scale-Relative Cascade/Pyramid/AFS Library Upgrade, PyrMacroAlign,
Orthogonal Delta=+4 4th Sleeve (S4_CascSwing) & MTF AFS-Price Divergence Anatomy.

Executes 4 pre-registered stages on the strictly sealed BTCUSD Dev Universe (< 2026-04-01):
  - Plan B (in src/scale_relative.py): EXTENDED_CASCADE_LADDER, EXTENDED_FOCAL_INDICES,
    afs/afs_slope/afs_curv, build_scale_relative_stencil(include_f6=True),
    compute_scale_ladder_pyramid, compute_causal_afs_price_divergence.
  - H1: PyrMacroAlign precision audit (DampOnly, Asym, Sym20, HardVeto, Pure0+M1Chop+PyrAsym)
    & pre-registered 4x4 plateau grid vs CS22_E4_Combo_M1ChopDamper (Cal 6.21 / B26Cal 4.72).
  - H2: Orthogonal 4th independent sleeve S4_CascSwing (Delta=+4 fractal cascade on k in {5,6}):
    S4a_CascSw_Dual, S4b_CascSw_LowVolMR, S4c_CascSw_HighVolMom + daily correlation + 85/15 blends.
  - H3/H4: MTF AFS vs Price lead/lag, 4-quadrant respiration/slope coincidence, peak/trough
    divergence (Confirming_NewExt vs RegDiv_Realtime/TurnConfirmed/OuterBand/HiddenDiv),
    MTF cross-scale AFS divergence cascade, F7_AFS_Div -> Y_I4_swing_rev / Y_I4_exhaust
    Pooled & Strict LOSO lift, and CS22_E4 B26 trade separation (All / 1D / 4H R3) + AFSDivDamper.

ZERO SA_1DShield, ZERO 4h_sa_flip, ZERO hardcoded 144h/233h anchors, Holdout >= 2026-04-01 SEALED.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[2]
PLOTS_DIR = EXP_DIR / "plots"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (
    HOLDOUT_START,
    STANDARD_FRICTION_COST,
    STRESS_FRICTION_COST,
    WF_DEFAULT_PURGE_HOURS,
    WF_DEV_BLOCKS,
)
from src.mtf_bb_field import invert_ohlc_log_dual
from src.scale_relative import (
    EXTENDED_CASCADE_LADDER,
    EXTENDED_FOCAL_INDICES,
    TARGET_SPECIALIZED_FAMILIES,
    _expanding_causal_z,
    build_scale_covariant_targets,
    build_scale_relative_stencil,
    compute_causal_afs_price_divergence,
    compute_scale_ladder_pyramid,
    compute_scale_ladder_state,
    run_universal_cross_scale_audit,
)


def _load_mod(name: str, rel_path: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp171 = _load_mod("exp171_cs24", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp181 = _load_mod("exp181_cs24", "03_KNOWLEDGE/experiments/181-cs06-4layer-sa-portfolio-integration/run.py")
exp186 = _load_mod("exp186_cs24", "03_KNOWLEDGE/experiments/186-cs08-scalefree-mor181-and-shallow-wave2/run.py")
exp192 = _load_mod("exp192_cs24", "03_KNOWLEDGE/experiments/192-cs10-ideal-info-portfolio-integration/run.py")
exp194 = _load_mod("exp194_cs24", "03_KNOWLEDGE/experiments/194-cs11-failure-taxonomy-and-synergy/run.py")
exp196 = _load_mod("exp196_cs24", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
exp214 = _load_mod("exp214_cs24", "03_KNOWLEDGE/experiments/214-cs17-sleeve-matched-scale-and-mor212-structure/run.py")
exp216 = _load_mod("exp216_cs24", "03_KNOWLEDGE/experiments/216-cs18-hocap-coil-frontier-and-universal-i4v2/run.py")
exp220 = _load_mod("exp220_cs24", "03_KNOWLEDGE/experiments/220-cs20-mor212h2-ix-s2box-i2rv/run.py")
exp222 = _load_mod("exp222_cs24", "03_KNOWLEDGE/experiments/222-cs21-r3-ixcap-s2box-and-s1vol/run.py")
exp224 = _load_mod("exp224_cs24", "03_KNOWLEDGE/experiments/224-cs22-1m-microstructure-utility/run.py")

FEE_40 = float(STANDARD_FRICTION_COST)
FEE_60 = float(STRESS_FRICTION_COST)
AFS_KS: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)
S4_KS: tuple[int, ...] = (5, 6)

load_sealed_wf_universe = exp171.load_sealed_wf_universe
resample_1d = exp171.resample_1d
to_unix_sec = exp171.to_unix_sec
_make_trade = exp171._make_trade
_build_1m_mtm_and_daily = exp171._build_1m_mtm_and_daily
_summarize_subset = exp171._summarize_subset
_stationary_bootstrap_pvalue = exp171._stationary_bootstrap_pvalue
_lookup_causal = exp216._lookup_causal
_clean_json = exp216._clean_json


# ==============================================================================
# 1. HELPERS
# ==============================================================================

def _safe_nanmean_rows(mat: np.ndarray) -> np.ndarray:
    fin = np.isfinite(mat)
    cnt = np.sum(fin, axis=1)
    s = np.sum(np.where(fin, mat, 0.0), axis=1)
    return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)


def safe_ic(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    m = mask & np.isfinite(x) & np.isfinite(y)
    if int(np.sum(m)) < 100:
        return float("nan")
    xv, yv = x[m], y[m]
    if float(np.std(xv)) <= 1e-12 or float(np.std(yv)) <= 1e-12:
        return float("nan")
    v = float(spearmanr(xv, yv).statistic)
    return v if np.isfinite(v) else float("nan")


def safe_auc(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    m = mask & np.isfinite(x) & np.isfinite(y)
    if int(np.sum(m)) < 100 or len(np.unique(y[m])) < 2:
        return float("nan")
    return float(roc_auc_score(y[m], x[m]))


def _scan_1m_chandelier_exact(
    ts_1m_sec: np.ndarray,
    o_1m: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    b_start: int,
    b_end: int,
    side: int,
    ext_log: float,
    k_mult: float,
    entry_atr: float,
) -> tuple[bool, int, float, float]:
    """Strictly causal & exact dual-symmetric 1m Chandelier stop scan."""
    i0 = int(np.searchsorted(ts_1m_sec, b_start, side="left"))
    i1 = int(np.searchsorted(ts_1m_sec, b_end, side="left"))
    if i0 >= i1:
        return False, -1, 0.0, ext_log
    dist = float(k_mult) * float(entry_atr)
    for m in range(i0, i1):
        if side == 1:
            stp_log = ext_log - dist
            if ll_1m[m] <= stp_log:
                return True, int(ts_1m_sec[m]) + 60, min(float(o_1m[m]), float(np.exp(stp_log))), ext_log
            if lh_1m[m] > ext_log:
                ext_log = float(lh_1m[m])
        else:
            stp_log = ext_log + dist
            if lh_1m[m] >= stp_log:
                return True, int(ts_1m_sec[m]) + 60, max(float(o_1m[m]), float(np.exp(stp_log))), ext_log
            if ll_1m[m] < ext_log:
                ext_log = float(ll_1m[m])
    return False, -1, 0.0, ext_log


def simulate_s4_cascswing(
    mode: str,
    sig_casc: np.ndarray,
    z_par_rv: np.ndarray,
    slp_band: np.ndarray,
    pos_band: np.ndarray,
    atr_exec: np.ndarray,
    ts_1h_close: np.ndarray,
    ts_1h_open: np.ndarray,
    ts_1m_sec: np.ndarray,
    o_1m: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    lc_1m: np.ndarray,
    min_hold_bars: int = 12,
    cooldown_bars: int = 12,
) -> list[dict[str, Any]]:
    """Simulate orthogonal 1H Delta=+4 Cascade Swing sleeve with 1m Chandelier stops."""
    n1h = len(ts_1h_close)
    n1m = len(ts_1m_sec)
    trades: list[dict[str, Any]] = []
    pos = 0
    ent_bar = -1
    ent_sec = 0
    t0_sec = 0
    p_ent = 0.0
    ext_log = 0.0
    entry_atr = 0.0
    next_free_bar = 100
    k_mult = 4.0 if mode == "lowvol_mr" else 4.5

    for t in range(100, n1h - 1):
        sc = float(sig_casc[t])
        zrv = float(z_par_rv[t])
        slp = float(slp_band[t])
        pk = float(pos_band[t])
        at = float(atr_exec[t])
        if not (np.isfinite(sc) and np.isfinite(zrv) and np.isfinite(slp) and np.isfinite(pk) and np.isfinite(at) and at > 1e-8):
            continue

        b_open = int(ts_1h_open[t])
        b_close = int(ts_1h_close[t])

        # Manage open position during bar t via 1m scan
        if pos != 0:
            stopped, ex_sec, fill_px, ext_log = _scan_1m_chandelier_exact(
                ts_1m_sec, o_1m, lh_1m, ll_1m, max(ent_sec, b_open), b_close, pos, ext_log, k_mult, entry_atr
            )
            if stopped:
                trades.append(_make_trade(t0_sec, ent_sec, ex_sec, pos, p_ent, fill_px, weight=1.0, reason="1m_chand"))
                pos = 0
                next_free_bar = t + cooldown_bars
                continue

            # Bar-close signal exit (after min_hold_bars)
            if t - ent_bar >= min_hold_bars:
                do_exit = False
                if mode == "dual":
                    do_exit = (float(pos) * sc <= 0.0)
                elif mode == "lowvol_mr":
                    do_exit = (float(pos) * pk >= 0.0) or (zrv > 0.0)
                else:  # highvol_mom
                    do_exit = (float(pos) * slp <= 0.0) or (zrv < -0.10)
                if do_exit:
                    i_ex = int(np.searchsorted(ts_1m_sec, b_close, side="left"))
                    if i_ex < n1m:
                        trades.append(_make_trade(t0_sec, ent_sec, b_close, pos, p_ent, float(o_1m[i_ex]), weight=1.0, reason="casc_exit"))
                        pos = 0
                        next_free_bar = t + cooldown_bars
                        continue

        # Entry check
        if pos == 0 and t >= next_free_bar:
            want = 0
            if mode == "dual":
                if abs(sc) >= 0.75:
                    want = 1 if sc > 0.0 else -1
            elif mode == "lowvol_mr":
                if zrv <= -0.35 and abs(sc) >= 0.65 and abs(slp) > 1e-12:
                    want = -1 if slp > 0.0 else 1
            else:  # highvol_mom
                if zrv >= 0.35 and abs(sc) >= 0.65 and abs(slp) > 1e-12:
                    want = 1 if slp > 0.0 else -1

            if want != 0:
                i_ent = int(np.searchsorted(ts_1m_sec, b_close, side="left"))
                if i_ent < n1m:
                    pos = want
                    ent_bar = t
                    t0_sec = b_open
                    ent_sec = b_close
                    p_ent = float(o_1m[i_ent])
                    ext_log = math.log(p_ent)
                    entry_atr = at

    if pos != 0:
        ex_s = int(ts_1m_sec[-1]) + 60
        trades.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, float(np.exp(lc_1m[-1])), weight=1.0, reason="eod_flat"))
    return trades


def _append_f7_afs_div(
    stencils: dict[int, dict[str, Any]],
    ladder: dict[str, Any],
    afs_div_by_k: dict[int, dict[str, np.ndarray]],
    ks: tuple[int, ...] = AFS_KS,
) -> dict[int, dict[str, Any]]:
    """Append 8 strictly EVEN scale-relative F7_AFS_Div features to stencils."""
    out: dict[int, dict[str, Any]] = {}
    for k in ks:
        st = stencils[k]
        S_k = int(ladder["ladder"][k])
        sd = ladder["scales"][S_k]
        dv = afs_div_by_k[k]
        f7 = {
            "self_abs_afs": np.abs(sd["afs"]),
            "self_abs_afs_slope": np.abs(sd["afs_slope"]),
            "afs_lead_bars_norm": dv["afs_lead_bars_norm"],
            "div_reg_intensity": dv["div_reg_intensity"],
            "div_reg_turn_intensity": dv["div_reg_turn_intensity"],
            "div_hidden_intensity": dv["div_hidden_intensity"],
            "price_afs_slope_agree": dv["price_afs_slope_agree"],
            "price_afs_curv_agree": dv["price_afs_curv_agree"],
        }
        names = list(f7.keys())
        mat = np.column_stack([f7[nm] for nm in names])
        fams = dict(st["families"])
        fams["F7_AFS_Div"] = names
        out[k] = {
            **st,
            "even_names": list(st["even_names"]) + names,
            "even_mat": np.hstack([st["even_mat"], mat]),
            "families": fams,
        }
    return out


# ==============================================================================
# 2. CORE CS-24 SUITE
# ==============================================================================

def run_cs24_core(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    include_full_analysis: bool = True,
) -> dict[str, Any]:
    assert df_1h.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1h.index.tz)
    assert df_1m.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1m.index.tz)

    n_1h = len(df_1h)
    ts_1h_open = to_unix_sec(pd.DatetimeIndex(df_1h.index))
    ts_1h_close = ts_1h_open + 3600

    ts_idx = pd.DatetimeIndex(df_1h.index)
    block_masks: dict[str, np.ndarray] = {}
    all_b26 = np.zeros(n_1h, dtype=bool)
    for bname, bstart, bend in WF_DEV_BLOCKS:
        if bname.startswith("B1"):
            continue
        m = (ts_idx >= pd.Timestamp(bstart, tz="UTC")) & (
            ts_idx <= pd.Timestamp(bend, tz="UTC") + pd.Timedelta(hours=23)
        )
        block_masks[bname[:2]] = m
        all_b26 |= m

    # Use upgraded src/scale_relative.py primitives directly!
    ladder = compute_scale_ladder_state(df_1h, ladder=EXTENDED_CASCADE_LADDER, sigma_mode="covariant")
    stencils_base = {k: build_scale_relative_stencil(ladder, k, include_f6=False) for k in EXTENDED_FOCAL_INDICES}
    stencils_f6 = {k: build_scale_relative_stencil(ladder, k, include_f6=True) for k in EXTENDED_FOCAL_INDICES}
    targets = {k: build_scale_covariant_targets(df_1h, ladder, k) for k in EXTENDED_FOCAL_INDICES}
    q_bounds = [(b0, min(n_1h, b0 + 2160)) for b0 in range(2880, n_1h, 2160)]

    # Upgraded Y_I2_log_rv_v2 (F6_Cascade_Pyramid) & Y_I5_eff_ratio
    i2_fam_f6 = tuple(TARGET_SPECIALIZED_FAMILIES["I2"]) + ("F6_Cascade_Pyramid",)
    i2_v2_audit = run_universal_cross_scale_audit(
        stencils_f6, targets, "Y_I2_log_rv", mode="pooled",
        train_ks=EXTENDED_FOCAL_INDICES, test_ks=EXTENDED_FOCAL_INDICES, families=i2_fam_f6,
        fold_bounds=q_bounds, scale_reg_by_pool=True,
    )
    i5_audit = run_universal_cross_scale_audit(
        stencils_base, targets, "Y_I5_eff_ratio", mode="pooled",
        train_ks=EXTENDED_FOCAL_INDICES, test_ks=EXTENDED_FOCAL_INDICES,
        fold_bounds=q_bounds, scale_reg_by_pool=True,
    )
    pred_rv_v2 = {k: i2_v2_audit["per_scale"][k]["oos_preds"] for k in EXTENDED_FOCAL_INDICES}
    z_rv_v2 = {k: _expanding_causal_z(pred_rv_v2[k], min_samples=720, clip_abs=3.0) for k in EXTENDED_FOCAL_INDICES}
    z_eff = {k: _expanding_causal_z(i5_audit["per_scale"][k]["oos_preds"], min_samples=720, clip_abs=3.0) for k in EXTENDED_FOCAL_INDICES}

    # 9-scale recursive 5-layer pyramid via upgraded library function
    pyr_ch = {
        "z_rv": z_rv_v2,
        "z_eff": z_eff,
        "slope_mid": {k: ladder["scales"][EXTENDED_CASCADE_LADDER[k]]["slope_mid"] for k in EXTENDED_FOCAL_INDICES},
        "pos": {k: ladder["scales"][EXTENDED_CASCADE_LADDER[k]]["pos"] for k in EXTENDED_FOCAL_INDICES},
        "afs": {k: ladder["scales"][EXTENDED_CASCADE_LADDER[k]]["afs"] for k in EXTENDED_FOCAL_INDICES},
        "box_chop": {k: ladder["scales"][EXTENDED_CASCADE_LADDER[k]]["box_chop"] for k in EXTENDED_FOCAL_INDICES},
    }
    pyr_9 = compute_scale_ladder_pyramid(ladder, pyr_ch, focal_ks=EXTENDED_FOCAL_INDICES)

    # MTF AFS vs Price divergence across k in (2..8)
    afs_div_by_k: dict[int, dict[str, np.ndarray]] = {}
    for k in AFS_KS:
        S_k = EXTENDED_CASCADE_LADDER[k]
        sd = ladder["scales"][S_k]
        afs_div_by_k[k] = compute_causal_afs_price_divergence(
            ladder["lh"], ladder["ll"], ladder["lc"],
            sd["afs"], sd["afs_slope"], sd["afs_curv"],
            sd["pos"], sd["slope_mid"], sd["curv_mid"], sd["sigma"], S_k,
        )

    stencils_f7 = _append_f7_afs_div(stencils_base, ladder, afs_div_by_k, ks=AFS_KS)

    # Build CS-22 base context & sleeves (exact parity)
    df_1d = resample_1d(df_1h)
    df_4h = exp181.resample_4h(df_1h)
    base_ctx = exp181.build_4layer_context(df_1d, df_4h, df_1h, df_1m)
    sf_ctx = exp186.compute_scalefree_extended_context(df_1h, df_1d, base_ctx)
    ideal_sig = exp192.build_causal_ideal_info_signals(df_1h, df_4h, df_1d, base_ctx, sf_ctx)
    wall_sig = exp194.compute_scalefree_opposing_wall(sf_ctx["lc_1h"], sf_ctx["atr_1h"])

    univ_std = exp220.build_universal_cs20_1h(df_1h)
    ops = exp214.compute_mor212_structural_operators(univ_std["ladder"])
    rem_ops = exp222.compute_cs21_remaining_ops(univ_std)
    m1_arrs = exp224.precompute_1m_arrays(df_1m, base_ctx)

    slp_cont_1d = base_ctx["pyr_1d"]["channels"]["slope_mid"]["continuum"]
    pos_cont_1d = base_ctx["pyr_1d"]["channels"]["pos"]["continuum"]
    macro_chop = exp196.compute_scalefree_macro_chop_1d(df_1d, slp_cont_1d)
    w_har_1d = np.asarray(base_ctx["w_har_1d"], dtype=float)

    ts_1m_sec = base_ctx["ts_1m_sec"]
    ts_1m_close = ts_1m_sec + 60
    o_1m, lh_1m, ll_1m, lc_1m = base_ctx["o_1m"], base_ctx["lh_1m"], base_ctx["ll_1m"], base_ctx["lc_1m"]
    ts_4h_close = base_ctx["ts_4h_close"]
    ts_1d_close = sf_ctx["ts_1d_open"] + 86400
    atr20_1h = np.asarray(univ_std["ladder"]["atr20"], dtype=float)

    pos_c1h, slp_c1h = sf_ctx["pos_cont_1h"], sf_ctx["slp_cont_1h"]
    cliff_d = sf_ctx["sf_cliff_density"]
    opp_lg, opp_sh = wall_sig["opp_wall_long"], wall_sig["opp_wall_short"]
    mc_z = macro_chop["sf_macro_chop_z"]

    fz_i3, fz_i4_rev, fz_i4_exh = ideal_sig["z_i3_hold"], ideal_sig["z_i4_rev"], ideal_sig["z_i4_exhaust"]
    fz_i4_haz, fz_i5_eff = ideal_sig["z_i4_haz"], ideal_sig["z_i5_eff"]
    b45, b78 = univ_std["bands"]["k45"], univ_std["bands"]["k78"]

    pyr_slp_macro = pyr_9["slope_mid"]["macro"]
    afs_div_turn_r3 = _safe_nanmean_rows(np.column_stack([afs_div_by_k[4]["div_reg_turn_signed"], afs_div_by_k[5]["div_reg_turn_signed"]]))
    afs_div_turn_1d = _safe_nanmean_rows(np.column_stack([afs_div_by_k[6]["div_reg_turn_signed"], afs_div_by_k[7]["div_reg_turn_signed"]]))
    afs_turn_sync_r3 = _safe_nanmean_rows(np.column_stack([afs_div_by_k[4]["afs_turn_sync_signed"], afs_div_by_k[5]["afs_turn_sync_signed"]]))
    afs_turn_sync_1d = _safe_nanmean_rows(np.column_stack([afs_div_by_k[6]["afs_turn_sync_signed"], afs_div_by_k[7]["afs_turn_sync_signed"]]))

    # H2: Orthogonal 4th Sleeve S4_CascSwing (k in {5,6} paired with k+4)
    sig_casc_s4 = _safe_nanmean_rows(np.column_stack([
        ladder["scales"][EXTENDED_CASCADE_LADDER[k]]["slope_mid"] * np.tanh(z_rv_v2[k + 4]) for k in S4_KS
    ]))
    z_par_rv_s4 = _safe_nanmean_rows(np.column_stack([z_rv_v2[k + 4] for k in S4_KS]))
    slp_s4 = _safe_nanmean_rows(np.column_stack([ladder["scales"][EXTENDED_CASCADE_LADDER[k]]["slope_mid"] for k in S4_KS]))
    pos_s4 = _safe_nanmean_rows(np.column_stack([ladder["scales"][EXTENDED_CASCADE_LADDER[k]]["pos"] for k in S4_KS]))
    atr_s4 = ladder["scales"][EXTENDED_CASCADE_LADDER[5]]["atr_s"]

    tr_s4a = simulate_s4_cascswing("dual", sig_casc_s4, z_par_rv_s4, slp_s4, pos_s4, atr_s4, ts_1h_close, ts_1h_open, ts_1m_sec, o_1m, lh_1m, ll_1m, lc_1m)
    tr_s4b = simulate_s4_cascswing("lowvol_mr", sig_casc_s4, z_par_rv_s4, slp_s4, pos_s4, atr_s4, ts_1h_close, ts_1h_open, ts_1m_sec, o_1m, lh_1m, ll_1m, lc_1m)
    tr_s4c = simulate_s4_cascswing("highvol_mom", sig_casc_s4, z_par_rv_s4, slp_s4, pos_s4, atr_s4, ts_1h_close, ts_1h_open, ts_1m_sec, o_1m, lh_1m, ll_1m, lc_1m)

    # Exact CS-22 base sleeves
    def _veto_r3(h1_idx: int, _h4: int, d_val: int) -> bool:
        pc, sc = pos_c1h[h1_idx], slp_c1h[h1_idx]
        if np.isfinite(pc) and np.isfinite(sc) and (float(d_val) * pc < -0.25) and (float(d_val) * sc < 0.0):
            return True
        cd = cliff_d[h1_idx]
        if np.isfinite(cd) and cd > 0.50:
            return True
        ow = float(opp_lg[h1_idx] if d_val == 1 else opp_sh[h1_idx])
        return bool(np.isfinite(ow) and ow >= 0.375)

    def _r3_weight_fixed(_h1: int, h4_ent: int, _d: int) -> float:
        w0 = float(np.clip(1.0 + 0.25 * float(fz_i3[h4_ent]) - 0.30 * float(fz_i4_rev[h4_ent]), 0.40, 1.40))
        mc = float(np.clip(1.0 + 0.30 * min(0.0, float(fz_i5_eff[h4_ent])), 0.40, 1.00))
        return float(np.clip(w0 * mc, 0.30, 1.40))

    def _r3_trail_dyn_i2i5(h4p: int, _mfe: float) -> float:
        if h4p >= 0 and (float(fz_i4_rev[h4p]) > 0.75 or float(fz_i4_exh[h4p]) > 1.0):
            return 3.5
        if h4p >= 0:
            ts = int(ts_4h_close[h4p])
            if _lookup_causal(ts_1h_close, b45["z_i2_rv"], ts) > 1.0 or _lookup_causal(ts_1h_close, b45["z_i5_eff"], ts) < -0.75:
                return 4.0
        return 6.0

    def _r3_v2s_w(h1_idx: int, _h4: int, _d: int) -> float:
        w0 = float(np.clip(1.0 + 0.25 * float(b45["z_i3_hold"][h1_idx]) - 0.30 * float(b45["z_i4_haz_swing"][h1_idx]), 0.40, 1.40))
        mc = float(np.clip(1.0 + 0.30 * min(0.0, float(b45["z_i5_trnd"][h1_idx])), 0.40, 1.00))
        return float(np.clip(w0 * mc, 0.30, 1.40))

    def _r3_v2s_k(h4p: int, _mfe: float) -> float:
        if h4p < 0:
            return 6.0
        ts = int(ts_4h_close[h4p])
        if _lookup_causal(ts_1h_close, b45["z_i4_haz_swing"], ts) > 0.75 or _lookup_causal(ts_1h_close, b45["z_i4_exh"], ts) > 1.0:
            return 3.5
        return 6.0

    def _scale_1d_fixed_mc(tr_base: list[dict[str, Any]], extra_vol: str = "none") -> list[dict[str, Any]]:
        def _fn(es: int, _d: int) -> float:
            h4i = int(np.searchsorted(ts_4h_close, es, side="right")) - 1
            m_info = float(np.clip((1.0 - 0.25 * max(0.0, float(fz_i4_haz[h4i]))) * (1.0 + 0.20 * float(fz_i5_eff[h4i])), 0.45, 1.25)) if h4i >= 0 else 1.0
            k1d = int(np.searchsorted(ts_1d_close, es, side="right")) - 1
            mv = float(mc_z[k1d]) if k1d >= 0 else 0.0
            m_tot = m_info * float(np.clip(1.0 - 0.25 * max(0.0, mv), 0.45, 1.00))
            if extra_vol == "har_rv":
                m_tot *= float(w_har_1d[k1d]) if k1d >= 0 and np.isfinite(w_har_1d[k1d]) else 1.0
            return float(m_tot)
        return exp196.scale_trades_by_entry_sec(tr_base, _fn)

    def _scale_1d_v2_whip(tr_base: list[dict[str, Any]], vol_src: np.ndarray | None = None) -> list[dict[str, Any]]:
        def _fn(es: int, _d: int) -> float:
            uh = _lookup_causal(ts_1h_close, b78["z_i4_haz_whip"], es)
            ut = _lookup_causal(ts_1h_close, b78["z_i5_trnd"], es)
            m_info = float(np.clip((1.0 - 0.25 * max(0.0, uh)) * (1.0 + 0.20 * ut), 0.45, 1.25))
            k1d = int(np.searchsorted(ts_1d_close, es, side="right")) - 1
            mv = float(mc_z[k1d]) if k1d >= 0 else 0.0
            m_tot = m_info * float(np.clip(1.0 - 0.25 * max(0.0, mv), 0.45, 1.00))
            if vol_src is not None:
                z2 = _lookup_causal(ts_1h_close, vol_src, es)
                m_tot *= float(np.clip(math.exp(-0.5 * z2), 0.50, 1.25))
            return float(m_tot)
        return exp196.scale_trades_by_entry_sec(tr_base, _fn)

    def _apply_cs24_sleeve(
        tr_list: list[dict[str, Any]],
        is_r3: bool = False,
        d_chop: float = 0.35,
        eta_pyr_boost: float = 0.0,
        eta_pyr_damp: float = 0.0,
        pyr_hard_veto: bool = False,
        eta_afs_div_damp: float = 0.0,
    ) -> list[dict[str, Any]]:
        kept = tr_list
        if pyr_hard_veto:
            kept = []
            for t in tr_list:
                es = int(t["entry_sec"])
                dv = 1 if t["side"] == "long" else -1
                pm = float(dv) * _lookup_causal(ts_1h_close, pyr_slp_macro, es)
                if np.isfinite(pm) and pm > 0.0:
                    kept.append(t)

        def _fn(es: int, d_val: int) -> float:
            cap_arr = ops["ho_cap_risk_long"] if d_val == 1 else ops["ho_cap_risk_short"]
            coil_arr = ops["coil_long"] if d_val == 1 else ops["coil_short"]
            mult = max(0.35, 1.0 - 0.70 * _lookup_causal(ts_1h_close, cap_arr, es))
            mult *= (1.0 + 0.25 * _lookup_causal(ts_1h_close, coil_arr, es))
            if not is_r3:
                wz = _lookup_causal(ts_1h_close, b78["z_i4_whipsaw"], es)
                s2v = _lookup_causal(ts_1h_close, b78["z_s2_box"], es)
                eff_w = max(0.0, wz) if s2v > 0.0 else 0.0
                mult *= max(0.65, 1.0 - 0.20 * eff_w)
            tcv = _lookup_causal(ts_1h_close, rem_ops["z_triad_curv_k45" if is_r3 else "z_triad_curv_k78"], es)
            if tcv > 0.50:
                mult *= max(0.65, 1.0 - 0.20 * tcv)
            if d_chop != 0.0:
                f = exp224.extract_1m_entry_features(es, d_val, ts_1m_close, lh_1m, ll_1m, m1_arrs, ts_1h_close, atr20_1h)
                if f["m1_eff_60"] < 0.15:
                    mult *= max(0.60, 1.0 - float(d_chop) * (0.15 - f["m1_eff_60"]) / 0.15)
            if eta_pyr_boost != 0.0 or eta_pyr_damp != 0.0:
                pm = float(d_val) * _lookup_causal(ts_1h_close, pyr_slp_macro, es)
                tpm = math.tanh(pm)
                if tpm >= 0.0:
                    mult *= 1.0 + float(eta_pyr_boost) * tpm
                else:
                    mult *= max(0.50, 1.0 + float(eta_pyr_damp) * tpm)
            if eta_afs_div_damp != 0.0:
                ad = float(d_val) * _lookup_causal(ts_1h_close, afs_div_turn_r3 if is_r3 else afs_div_turn_1d, es)
                if ad < 0.0:
                    mult *= max(0.55, 1.0 - float(eta_afs_div_damp) * min(1.0, -ad))
            return float(np.clip(mult, 0.30, 1.45))

        return exp196.scale_trades_by_entry_sec(kept, _fn)

    tr_c1_base, tr_s1_base, _ = exp224._sim_1d_sleeves_m1_exit(df_1d, base_ctx, m1_arrs, w_har_1d, "none")
    tr_r3_p2_dyn, _ = exp224._sim_4h_r3_m1_exit(base_ctx, m1_arrs, slp_cont_1d, pos_cont_1d, ts_1d_close, _veto_r3, _r3_weight_fixed, _r3_trail_dyn_i2i5, "none")
    tr_r3_v2s_base, _ = exp224._sim_4h_r3_m1_exit(base_ctx, m1_arrs, slp_cont_1d, pos_cont_1d, ts_1d_close, _veto_r3, _r3_v2s_w, _r3_v2s_k, "none")

    def _combine(
        pure0: bool = False,
        d_chop: float = 0.35,
        eta_pyr_boost: float = 0.0,
        eta_pyr_damp: float = 0.0,
        pyr_hard_veto: bool = False,
        eta_afs_div_damp: float = 0.0,
        extra_s4: tuple[str, list[dict[str, Any]], float] | None = None,
    ) -> list[dict[str, Any]]:
        if pure0:
            c1_v = _scale_1d_v2_whip(tr_c1_base, vol_src=None)
            s1_v = _scale_1d_v2_whip(tr_s1_base, vol_src=b78["z_i2_rv"])
            r3_src = tr_r3_v2s_base
        else:
            c1_v = _scale_1d_fixed_mc(tr_c1_base, extra_vol="none")
            s1_v = _scale_1d_fixed_mc(tr_s1_base, extra_vol="har_rv")
            r3_src = tr_r3_p2_dyn
        base_scale = 1.0 - (extra_s4[2] if extra_s4 is not None else 0.0)
        parts = [
            ("C1", _apply_cs24_sleeve(c1_v, False, d_chop, eta_pyr_boost, eta_pyr_damp, pyr_hard_veto, eta_afs_div_damp), 0.40 * base_scale),
            ("S1", _apply_cs24_sleeve(s1_v, False, d_chop, eta_pyr_boost, eta_pyr_damp, pyr_hard_veto, eta_afs_div_damp), 0.35 * base_scale),
            ("R3", _apply_cs24_sleeve(r3_src, True, d_chop, eta_pyr_boost, eta_pyr_damp, pyr_hard_veto, eta_afs_div_damp), 0.25 * base_scale),
        ]
        if extra_s4 is not None:
            parts.append((extra_s4[0], extra_s4[1], extra_s4[2]))
        return exp181._combine_weighted_sleeves(parts)

    res: dict[str, list[dict[str, Any]]] = {
        "CS22_Base_Combo": _combine(d_chop=0.0),
        "CS22_E4_Combo_M1ChopDamper": _combine(d_chop=0.35),
        "CS22_Base_Pure0": _combine(pure0=True, d_chop=0.0),
        "CS23_Pure0_E4_M1Chop": _combine(pure0=True, d_chop=0.35),
        # H1: PyrMacroAlign variants
        "CS24_M1_E4_PyrDampOnly": _combine(d_chop=0.35, eta_pyr_boost=0.0, eta_pyr_damp=0.25),
        "CS24_M2_E4_PyrAsym": _combine(d_chop=0.35, eta_pyr_boost=0.15, eta_pyr_damp=0.30),
        "CS24_M3_E4_PyrSym20": _combine(d_chop=0.35, eta_pyr_boost=0.20, eta_pyr_damp=0.20),
        "CS24_M4_E4_PyrHardVeto": _combine(d_chop=0.35, pyr_hard_veto=True),
        "CS24_M5_Pure0_M1Chop_PyrAsym": _combine(pure0=True, d_chop=0.35, eta_pyr_boost=0.15, eta_pyr_damp=0.30),
        # H2: Standalone S4 sleeves & 85/15 Blends
        "S4a_CascSw_Dual": tr_s4a,
        "S4b_CascSw_LowVolMR": tr_s4b,
        "S4c_CascSw_HighVolMom": tr_s4c,
        "CS24_B1_E4_Plus_S4a": _combine(d_chop=0.35, extra_s4=("S4a", tr_s4a, 0.15)),
        "CS24_B2_E4_Plus_S4b": _combine(d_chop=0.35, extra_s4=("S4b", tr_s4b, 0.15)),
        "CS24_B3_E4_Plus_S4c": _combine(d_chop=0.35, extra_s4=("S4c", tr_s4c, 0.15)),
        "CS24_B4_PyrAsym_Plus_S4b": _combine(d_chop=0.35, eta_pyr_boost=0.15, eta_pyr_damp=0.30, extra_s4=("S4b", tr_s4b, 0.15)),
        # H4: AFS Divergence Damper
        "CS24_A1_E4_AFSDivDamper": _combine(d_chop=0.35, eta_afs_div_damp=0.30),
    }

    # Detailed H1 plateau, H3 AFS-vs-Price anatomy, F7->I4 LOSO, and trade separation
    plateau_h1: list[dict[str, Any]] = []
    afs_anatomy: dict[str, Any] = {}
    afs_i4_audit: dict[str, Any] = {}
    afs_trade_sep: dict[str, Any] = {}

    if include_full_analysis:
        epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
        b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())
        i_b2_1m = int(np.searchsorted(ts_1m_sec, b2_sec, side="left"))
        c_1m = df_1m["close"].to_numpy(dtype=float)

        # H1 4x4 Plateau Grid
        for eb in (0.0, 0.10, 0.15, 0.20):
            for ed in (0.0, 0.15, 0.25, 0.35):
                trg = _combine(d_chop=0.35, eta_pyr_boost=eb, eta_pyr_damp=ed)
                mg = exp220._grid_stats(trg, ts_1m_sec, c_1m, df_1d.index, i_b2_1m)
                plateau_h1.append({
                    "eta_pyr_boost": float(eb),
                    "eta_pyr_damp": float(ed),
                    "calmar": float(mg["calmar"]),
                    "calmar_b26": float(mg["calmar_b26"]),
                    "mtm_tot40": float(mg["tot40"]),
                    "mtm_b1": float(mg["mtm_b1"]),
                    "mdd": float(mg["mdd"]),
                    "b26_dd": float(mg["mdd_b26"]),
                })

        # H3: MTF AFS vs Price Deep Physics & Divergence Anatomy (B2..B6)
        lead_rows = []
        quad_rows = []
        div_rows = []
        cascade_rows = []
        for k in AFS_KS:
            S_k = EXTENDED_CASCADE_LADDER[k]
            sd = ladder["scales"][S_k]
            dv = afs_div_by_k[k]
            y_sw = targets[k]["Y_I4_swing_rev"]
            y_ex = targets[k]["Y_I4_exhaust"]
            y_ret = targets[k]["Y_I1_ret"]
            lead = dv["afs_lead_bars_norm"]
            slp_ag = dv["price_afs_slope_agree"]
            crv_ag = dv["price_afs_curv_agree"]
            pos_k = sd["pos"]
            slp_k = sd["slope_mid"]
            reg_s = dv["div_reg_realtime_signed"]
            reg_ts = dv["div_reg_turn_signed"]
            hid_s = dv["div_hidden_signed"]
            new_e = dv["is_new_price_ext"]
            conf_e = dv["is_afs_confirm_ext"]

            def _sub_stats(mask: np.ndarray, sig_arr: np.ndarray | None = None) -> dict[str, Any]:
                m_sw = mask & np.isfinite(y_sw)
                m_ex = mask & np.isfinite(y_ex)
                m_rt = mask & np.isfinite(y_ret)
                n_m = int(np.sum(m_rt))
                p_sw = float(np.mean(y_sw[m_sw]) * 100.0) if int(np.sum(m_sw)) >= 20 else float("nan")
                p_ex = float(np.mean(y_ex[m_ex]) * 100.0) if int(np.sum(m_ex)) >= 20 else float("nan")
                if sig_arr is not None:
                    ms = m_rt & np.isfinite(sig_arr) & (np.abs(sig_arr) > 1e-12)
                    if int(np.sum(ms)) >= 20:
                        pnl = np.sign(sig_arr[ms]) * y_ret[ms]
                        bps = float(np.mean(pnl) * 10000.0)
                        wr = float(np.mean(pnl > 0.0) * 100.0)
                    else:
                        bps, wr = float("nan"), float("nan")
                    b_pos = int(sum(
                        1 for b in ("B2", "B3", "B4", "B5", "B6")
                        if int(np.sum(ms & block_masks[b])) >= 10 and float(np.mean(np.sign(sig_arr[ms & block_masks[b]]) * y_ret[ms & block_masks[b]])) > 0.0
                    ))
                else:
                    bps, wr, b_pos = float("nan"), float("nan"), 0
                return {
                    "n": n_m,
                    "p_swrev_pct": None if not np.isfinite(p_sw) else round(p_sw, 2),
                    "p_exhaust_pct": None if not np.isfinite(p_ex) else round(p_ex, 2),
                    "mean_bps": None if not np.isfinite(bps) else round(bps, 2),
                    "wr_pct": None if not np.isfinite(wr) else round(wr, 2),
                    "b_pos": b_pos,
                }

            # 1) Lead/Lag timing
            m_ld = all_b26 & np.isfinite(lead)
            lead_rows.append({
                "k": k, "scale_k": S_k,
                "ic_lead_swrev": round(safe_ic(lead, y_sw, m_ld), 4),
                "ic_lead_exhaust": round(safe_ic(lead, y_ex, m_ld), 4),
                "afs_leads": _sub_stats(m_ld & (lead > 0.10)),
                "synced": _sub_stats(m_ld & (np.abs(lead) <= 0.10)),
                "afs_lags": _sub_stats(m_ld & (lead < -0.10)),
            })

            # 2) 4-quadrant slope & curvature respiration
            m_q = all_b26 & np.isfinite(slp_ag) & np.isfinite(crv_ag)
            quad_rows.append({
                "k": k, "scale_k": S_k,
                "Q1_sync_accel": _sub_stats(m_q & (slp_ag > 0) & (crv_ag > 0), slp_k),
                "Q2_sync_decel": _sub_stats(m_q & (slp_ag > 0) & (crv_ag < 0), slp_k),
                "Q3_slope_div": _sub_stats(m_q & (slp_ag < 0) & (crv_ag <= 0), slp_k),
                "Q4_counter_turn": _sub_stats(m_q & (slp_ag < 0) & (crv_ag > 0), slp_k),
            })

            # 3) Peak/Trough divergence vs Confirming New Extremum control
            m_d = all_b26 & np.isfinite(reg_s)
            m_conf = m_d & (new_e > 0.5) & (conf_e > 0.5)
            m_reg = m_d & (np.abs(reg_s) > 1e-12)
            m_reg_t = m_d & (np.abs(reg_ts) > 1e-12)
            m_reg_out = m_reg & (np.abs(pos_k) >= 0.85)
            m_hid = m_d & (np.abs(hid_s) > 1e-12)
            div_rows.append({
                "k": k, "scale_k": S_k,
                "confirm_new_ext": _sub_stats(m_conf, dv["swing_state"]),
                "reg_div_realtime": _sub_stats(m_reg, reg_s),
                "reg_div_turn_conf": _sub_stats(m_reg_t, reg_ts),
                "reg_div_outer_band": _sub_stats(m_reg_out, reg_s),
                "hidden_div": _sub_stats(m_hid, hid_s),
            })

            # 4) MTF Cross-Scale AFS Divergence Cascade
            if k + 2 in AFS_KS and k + 4 in EXTENDED_FOCAL_INDICES:
                reg_p2 = afs_div_by_k[k + 2]["div_reg_realtime_signed"]
                zrv_p4 = z_rv_v2[k + 4]
                m_dual = m_reg & np.isfinite(reg_p2) & ((reg_s * reg_p2) > 0.0)
                m_lovol = m_reg & np.isfinite(zrv_p4) & (zrv_p4 < 0.0)
                m_hivol = m_reg & np.isfinite(zrv_p4) & (zrv_p4 >= 0.0)
                cascade_rows.append({
                    "k": k, "scale_k": S_k,
                    "single_reg": _sub_stats(m_reg, reg_s),
                    "dual_reg_k_kp2": _sub_stats(m_dual, reg_s),
                    "reg_in_low_par_vol": _sub_stats(m_lovol, reg_s),
                    "reg_in_high_par_vol": _sub_stats(m_hivol, reg_s),
                })

        afs_anatomy = {
            "lead_lag": lead_rows,
            "slope_curv_quadrants": quad_rows,
            "peak_trough_divergence": div_rows,
            "mtf_divergence_cascade": cascade_rows,
        }

        # H3 Model Audit: F7_AFS_Div -> Y_I4_swing_rev / Y_I4_exhaust (Pooled & Strict LOSO)
        for tgt in ("Y_I4_swing_rev", "Y_I4_exhaust"):
            fams_base = TARGET_SPECIALIZED_FAMILIES["I4"]
            fams_f7 = tuple(fams_base) + ("F7_AFS_Div",)
            aud_b_p = run_universal_cross_scale_audit(stencils_base, targets, tgt, mode="pooled", train_ks=AFS_KS, test_ks=AFS_KS, families=fams_base, fold_bounds=q_bounds, scale_reg_by_pool=True)
            aud_7_p = run_universal_cross_scale_audit(stencils_f7, targets, tgt, mode="pooled", train_ks=AFS_KS, test_ks=AFS_KS, families=fams_f7, fold_bounds=q_bounds, scale_reg_by_pool=True)
            aud_b_l = run_universal_cross_scale_audit(stencils_base, targets, tgt, mode="loso", train_ks=AFS_KS, test_ks=AFS_KS, families=fams_base, fold_bounds=q_bounds, scale_reg_by_pool=True)
            aud_7_l = run_universal_cross_scale_audit(stencils_f7, targets, tgt, mode="loso", train_ks=AFS_KS, test_ks=AFS_KS, families=fams_f7, fold_bounds=q_bounds, scale_reg_by_pool=True)
            afs_i4_audit[tgt] = [
                {
                    "k": k, "scale_k": EXTENDED_CASCADE_LADDER[k],
                    "base_pooled_auc": round(safe_auc(aud_b_p["per_scale"][k]["oos_preds"], targets[k][tgt], all_b26), 4),
                    "f7_pooled_auc": round(safe_auc(aud_7_p["per_scale"][k]["oos_preds"], targets[k][tgt], all_b26), 4),
                    "base_loso_auc": round(safe_auc(aud_b_l["per_scale"][k]["oos_preds"], targets[k][tgt], all_b26), 4),
                    "f7_loso_auc": round(safe_auc(aud_7_l["per_scale"][k]["oos_preds"], targets[k][tgt], all_b26), 4),
                }
                for k in AFS_KS
            ]

        # H4 Trade-aligned B26 PF separation (correctly split using separate sleeve trade lists!)
        e4_c1 = _apply_cs24_sleeve(_scale_1d_fixed_mc(tr_c1_base, "none"), False, 0.35)
        e4_s1 = _apply_cs24_sleeve(_scale_1d_fixed_mc(tr_s1_base, "har_rv"), False, 0.35)
        e4_r3 = _apply_cs24_sleeve(tr_r3_p2_dyn, True, 0.35)
        e4_1d_book = exp181._combine_weighted_sleeves([("C1", e4_c1, 0.40), ("S1", e4_s1, 0.35)])
        e4_r3_book = exp181._combine_weighted_sleeves([("R3", e4_r3, 0.25)])

        def _agg(lst: list[dict[str, Any]]) -> dict[str, Any]:
            if not lst:
                return {"n": 0, "wr": 0.0, "pf": 0.0, "tot40": 0.0}
            s = _summarize_subset(lst, use_60bps=False)
            return {"n": s["n"], "wr": s["wr"], "pf": s["pf"], "tot40": s["tot"]}

        for bname, tr_book, force_r3 in (
            ("CS22_E4_All", res["CS22_E4_Combo_M1ChopDamper"], None),
            ("CS22_E4_1D_Only", e4_1d_book, False),
            ("CS22_E4_4H_R3", e4_r3_book, True),
        ):
            div_arr = afs_div_turn_r3 if force_r3 is True else afs_div_turn_1d
            syn_arr = afs_turn_sync_r3 if force_r3 is True else afs_turn_sync_1d
            opp_div, no_div, sync_ok, sync_no = [], [], [], []
            for t in tr_book:
                if int(t["entry_sec"]) < b2_sec:
                    continue
                es = int(t["entry_sec"])
                dv = 1 if t["side"] == "long" else -1
                ad = float(dv) * _lookup_causal(ts_1h_close, div_arr, es)
                sy = float(dv) * _lookup_causal(ts_1h_close, syn_arr, es)
                (opp_div if ad < 0.0 else no_div).append(t)
                (sync_ok if sy > 0.0 else sync_no).append(t)
            afs_trade_sep[bname] = {
                "reg_div_turn_opposed": _agg(opp_div),
                "no_opposed_reg_div": _agg(no_div),
                "pf_gap_div": round(_agg(no_div)["pf"] - _agg(opp_div)["pf"], 3),
                "afs_turn_sync_aligned": _agg(sync_ok),
                "afs_turn_sync_other": _agg(sync_no),
            }

    return {
        "base_ctx": base_ctx,
        "df_1d": df_1d,
        "ladder": ladder,
        "stencils_f6": stencils_f6,
        "stencils_f7": stencils_f7,
        "pred_rv_v2": pred_rv_v2,
        "pyr_9": pyr_9,
        "afs_div_by_k": afs_div_by_k,
        "trades": res,
        "plateau_h1": plateau_h1,
        "afs_anatomy": afs_anatomy,
        "afs_i4_audit": afs_i4_audit,
        "afs_trade_sep": afs_trade_sep,
    }


# ==============================================================================
# 3. MANDATORY INVARIANTS
# ==============================================================================

def _max_abs_diff_strict(a: np.ndarray, b: np.ndarray, sl: slice) -> float:
    x, y = a[sl], b[sl]
    fx, fy = np.isfinite(x), np.isfinite(y)
    if np.any(fx ^ fy):
        return float("inf")
    both = fx & fy
    return float(np.max(np.abs(x[both] - y[both]))) if np.any(both) else 0.0


def run_invariants_audit(df_1h: pd.DataFrame, df_1m: pd.DataFrame, core_ref: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    shock_ts = pd.Timestamp("2024-06-01 00:00:00+00:00")
    shock_sec = int(shock_ts.timestamp())
    i_cut = int(np.searchsorted(pd.DatetimeIndex(df_1h.index), shock_ts, side="left"))
    sl_pre = slice(0, i_cut)

    df_1h_s = df_1h.copy()
    df_1h_s.loc[pd.DatetimeIndex(df_1h_s.index) >= shock_ts, ["open", "high", "low", "close"]] *= 1.45
    df_1m_s = df_1m.copy()
    df_1m_s.loc[pd.DatetimeIndex(df_1m_s.index) >= shock_ts, ["open", "high", "low", "close"]] *= 1.45
    core_sh = run_cs24_core(df_1h_s, df_1m_s, include_full_analysis=False)

    f6_caus = max(_max_abs_diff_strict(core_ref["stencils_f6"][k]["even_mat"], core_sh["stencils_f6"][k]["even_mat"], sl_pre) for k in EXTENDED_FOCAL_INDICES)
    pyr_caus = _max_abs_diff_strict(core_ref["pyr_9"]["slope_mid"]["macro"], core_sh["pyr_9"]["slope_mid"]["macro"], sl_pre)
    afs_caus = max(_max_abs_diff_strict(core_ref["afs_div_by_k"][k]["div_reg_turn_signed"], core_sh["afs_div_by_k"][k]["div_reg_turn_signed"], sl_pre) for k in AFS_KS)
    strat_caus = 0.0
    for sn in core_ref["trades"]:
        ta = [t for t in core_ref["trades"][sn] if int(t["exit_sec"]) < shock_sec]
        tb = [t for t in core_sh["trades"][sn] if int(t["exit_sec"]) < shock_sec]
        assert len(ta) == len(tb), f"Causality trade count mismatch {sn}"
        for a, b in zip(ta, tb):
            strat_caus = max(strat_caus, abs(a["weight"] - b["weight"]), abs(a["net_ret_40"] - b["net_ret_40"]))
    assert max(f6_caus, pyr_caus, afs_caus, strat_caus) == 0.0

    p0 = float(df_1h["close"].iloc[0])
    df_1h_d = invert_ohlc_log_dual(df_1h, p0=p0)
    df_1m_d = invert_ohlc_log_dual(df_1m, p0=p0)
    core_du = run_cs24_core(df_1h_d, df_1m_d, include_full_analysis=False)

    f6_even_err = max(_max_abs_diff_strict(core_ref["stencils_f6"][k]["even_mat"], core_du["stencils_f6"][k]["even_mat"], slice(None)) for k in EXTENDED_FOCAL_INDICES)
    pyr_odd_err = _max_abs_diff_strict(core_ref["pyr_9"]["slope_mid"]["macro"], -core_du["pyr_9"]["slope_mid"]["macro"], slice(None))
    afs_odd_err = max(_max_abs_diff_strict(core_ref["afs_div_by_k"][k]["div_reg_turn_signed"], -core_du["afs_div_by_k"][k]["div_reg_turn_signed"], slice(None)) for k in AFS_KS)
    afs_even_err = max(_max_abs_diff_strict(core_ref["afs_div_by_k"][k]["afs_lead_bars_norm"], core_du["afs_div_by_k"][k]["afs_lead_bars_norm"], slice(None)) for k in AFS_KS)
    assert max(f6_even_err, pyr_odd_err, afs_odd_err, afs_even_err) < 1e-10

    strat_sym: dict[str, Any] = {}
    for sn in (
        "CS22_E4_Combo_M1ChopDamper",
        "CS24_M2_E4_PyrAsym",
        "CS24_M4_E4_PyrHardVeto",
        "CS24_M5_Pure0_M1Chop_PyrAsym",
        "S4a_CascSw_Dual",
        "S4b_CascSw_LowVolMR",
        "S4c_CascSw_HighVolMom",
        "CS24_B2_E4_Plus_S4b",
        "CS24_A1_E4_AFSDivDamper",
    ):
        ta, tb = core_ref["trades"][sn], core_du["trades"][sn]
        assert len(ta) == len(tb), f"Dual trade count mismatch {sn}: {len(ta)} vs {len(tb)}"
        w_err, lp_err = 0.0, 0.0
        for a, b in zip(ta, tb):
            assert a["side"] != b["side"], f"Side did not flip in {sn}"
            w_err = max(w_err, abs(a["weight"] - b["weight"]))
            la = a["weight"] * math.log(a["p_ex"] / a["p_ent"]) * (1.0 if a["side"] == "long" else -1.0)
            lb = b["weight"] * math.log(b["p_ex"] / b["p_ent"]) * (1.0 if b["side"] == "long" else -1.0)
            lp_err = max(lp_err, abs(la - lb))
        assert w_err < 1e-10 and lp_err < 1e-10, f"Dual err in {sn}: w={w_err}, lp={lp_err}"
        strat_sym[sn] = {"n": len(ta), "exact_flip": True, "max_w_err": w_err, "max_log_pnl_err": lp_err}

    print(
        f"  [PASS] CS-24 Causality == 0.0 (F6={f6_caus:.1e}, Pyr={pyr_caus:.1e}, AFS={afs_caus:.1e}, Strat={strat_caus:.1e}) | "
        f"Dual < 1e-10 (F6={f6_even_err:.2e}, AFS_odd={afs_odd_err:.2e}, Strat 9/9) in {time.time() - t0:.1f}s"
    )
    return {
        "shock_cutoff_utc": "2024-06-01T00:00:00Z",
        "f6_causality_max_diff": f6_caus,
        "pyr_causality_max_diff": pyr_caus,
        "afs_causality_max_diff": afs_caus,
        "strategy_causality_max_diff": strat_caus,
        "f6_dual_even_max_err": f6_even_err,
        "pyr_dual_odd_max_err": pyr_odd_err,
        "afs_dual_odd_max_err": afs_odd_err,
        "afs_dual_even_max_err": afs_even_err,
        "strategy_dual_symmetry": strat_sym,
        "all_invariants_passed": True,
    }


# ==============================================================================
# 4. PLOTTING
# ==============================================================================

def _plot_cs24_figures(core: dict[str, Any], raw_metrics: dict[str, Any], all_eq_1m: dict[str, np.ndarray], s4_corrs: dict[str, float]) -> None:
    plt.rcParams.update({"figure.dpi": 140, "font.size": 8.6})

    # Fig 1: H1 PyrMacroAlign 4x4 Heatmap + Pure0 & PyrMacro Frontier
    fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(14.4, 5.2), gridspec_kw={"width_ratios": [1.0, 1.15]})
    p1 = core["plateau_h1"]
    ebs = sorted({r["eta_pyr_boost"] for r in p1})
    eds = sorted({r["eta_pyr_damp"] for r in p1})
    mat = np.zeros((len(ebs), len(eds)))
    txt = [["" for _ in eds] for _ in ebs]
    for r in p1:
        i, j = ebs.index(r["eta_pyr_boost"]), eds.index(r["eta_pyr_damp"])
        mat[i, j] = r["calmar"]
        txt[i][j] = f"Cal {r['calmar']:.2f}\nB26 {r['calmar_b26']:.2f}\nDD {r['mdd']:.1f}%"
    im1 = ax1a.imshow(mat, cmap="YlGnBu", aspect="auto")
    ax1a.set_xticks(np.arange(len(eds))); ax1a.set_xticklabels([f"Damp={d:.2f}" for d in eds])
    ax1a.set_yticks(np.arange(len(ebs))); ax1a.set_yticklabels([f"Boost={b:.2f}" for b in ebs])
    ax1a.set_title("A. H1 4x4 Grid: PyrMacroAlign Boost x Damp (CS22_E4)", fontweight="bold")
    for i in range(len(ebs)):
        for j in range(len(eds)):
            ax1a.text(j, i, txt[i][j], ha="center", va="center", fontsize=7.0, color="#111111")
    fig1.colorbar(im1, ax=ax1a, fraction=0.046, pad=0.04)

    for sk in ("CS22_Base_Combo", "CS22_E4_Combo_M1ChopDamper", "CS22_Base_Pure0", "CS23_Pure0_E4_M1Chop", "CS24_M1_E4_PyrDampOnly", "CS24_M2_E4_PyrAsym", "CS24_M3_E4_PyrSym20", "CS24_M4_E4_PyrHardVeto", "CS24_M5_Pure0_M1Chop_PyrAsym", "CS24_A1_E4_AFSDivDamper"):
        rm = raw_metrics[sk]
        col = "#9467bd" if "Pure0" in sk else ("#7f7f7f" if sk.startswith("CS22") else "#1f77b4")
        mk = "D" if "Pure0" in sk else ("s" if sk.startswith("CS22") else "o")
        ax1b.scatter(rm["mtm_calmar"], rm["b26_oos"]["calmar"], color=col, marker=mk, s=70)
        lbl = sk.replace("CS24_", "").replace("CS23_", "").replace("CS22_", "").replace("Combo_", "")[:19]
        ax1b.annotate(lbl, (rm["mtm_calmar"], rm["b26_oos"]["calmar"]), fontsize=6.8, xytext=(4, 3), textcoords="offset points")
    e4 = raw_metrics["CS22_E4_Combo_M1ChopDamper"]
    ax1b.axvline(e4["mtm_calmar"], color="red", ls="--", lw=0.9, label="CS22_E4 Ref")
    ax1b.axhline(e4["b26_oos"]["calmar"], color="red", ls="--", lw=0.9)
    ax1b.set_xlabel("Full 75M Calmar"); ax1b.set_ylabel("B2..B6 OOS Calmar")
    ax1b.set_title("B. H1 PyrMacroAlign, Pure0 & AFS Damper Frontier", fontweight="bold")
    ax1b.legend(loc="lower right", fontsize=7.5); ax1b.grid(alpha=0.25)
    fig1.tight_layout()
    fig1.savefig(PLOTS_DIR / "obs_cs24_pyrmacro_4x4_and_pure0.png", bbox_inches="tight")
    plt.close(fig1)

    # Fig 2: H2 S4_CascSwing Standalone Equity & 85/15 Blends
    fig2, (ax2a, ax2b) = plt.subplots(2, 1, figsize=(13.8, 8.2), gridspec_kw={"height_ratios": [1.3, 1.0]})
    dt_idx = pd.to_datetime(core["base_ctx"]["ts_1m_sec"], unit="s", utc=True)
    sl = slice(None, None, 240)
    for k, lb, col, ls in (
        ("S4a_CascSw_Dual", "S4a Dual", "#1f77b4", "-"),
        ("S4b_CascSw_LowVolMR", "S4b LowVolMR", "#2ca02c", "-"),
        ("S4c_CascSw_HighVolMom", "S4c HighVolMom", "#ff7f0e", "--"),
    ):
        rm = raw_metrics[k]
        ax2a.plot(dt_idx[sl], all_eq_1m[k][sl], color=col, ls=ls, lw=1.8, label=f"{lb} (Tot {rm['full_40bps']['tot']:+.1f}%, DD {rm['mtm_mdd']:.1f}%, r_E4={s4_corrs[k]:+.2f})")
    ax2a.axvline(pd.Timestamp("2022-01-01 00:00:00+00:00"), color="black", ls=":", lw=1.0)
    ax2a.axhline(0.0, color="gray", lw=0.7)
    ax2a.set_ylabel("Standalone 1m MTM Net (%)")
    ax2a.set_title("A. H2 Standalone Orthogonal S4_CascSwing Sleeves (Delta=+4)", fontweight="bold")
    ax2a.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white"); ax2a.grid(alpha=0.25)

    bkeys = ["CS22_E4_Combo_M1ChopDamper", "CS24_M2_E4_PyrAsym", "CS24_B1_E4_Plus_S4a", "CS24_B2_E4_Plus_S4b", "CS24_B3_E4_Plus_S4c", "CS24_B4_PyrAsym_Plus_S4b"]
    blbls = ["E4 Ref", "M2 PyrAsym", "E4+S4a", "E4+S4b", "E4+S4c", "M2+S4b"]
    xb = np.arange(len(bkeys))
    ax2b.bar(xb - 0.18, [raw_metrics[k]["mtm_calmar"] for k in bkeys], width=0.35, color="#1f77b4", label="Full Calmar")
    ax2b.bar(xb + 0.18, [raw_metrics[k]["b26_oos"]["calmar"] for k in bkeys], width=0.35, color="#d62728", label="B26 OOS Calmar")
    ax2b.set_xticks(xb); ax2b.set_xticklabels(blbls)
    ax2b.set_ylabel("Calmar Ratio")
    ax2b.set_title("B. 85/15 Portfolio Blend Impact (Full vs B26 Calmar)", fontweight="bold")
    ax2b.legend(loc="best", fontsize=8.0); ax2b.grid(axis="y", alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(PLOTS_DIR / "obs_cs24_s4_cascade_sleeve_and_blend.png", bbox_inches="tight")
    plt.close(fig2)

    # Fig 3: H3 MTF AFS-vs-Price Divergence Anatomy
    fig3, (ax3a, ax3b, ax3c) = plt.subplots(1, 3, figsize=(16.5, 5.0))
    dr = core["afs_anatomy"]["peak_trough_divergence"]
    xk = np.arange(len(dr))
    klbls = [f"{r['scale_k']}h" for r in dr]
    for grp, lb, col in (
        ("confirm_new_ext", "Confirm NewExt (Ctrl)", "#7f7f7f"),
        ("reg_div_realtime", "RegDiv Realtime", "#1f77b4"),
        ("reg_div_turn_conf", "RegDiv + TurnConf", "#d62728"),
        ("reg_div_outer_band", "RegDiv + OuterBand", "#ff7f0e"),
    ):
        vals = [r[grp]["p_swrev_pct"] if r[grp]["p_swrev_pct"] is not None else np.nan for r in dr]
        ax3a.plot(xk, vals, marker="o", lw=1.8, color=col, label=lb)
    ax3a.set_xticks(xk); ax3a.set_xticklabels(klbls)
    ax3a.set_ylabel("P(Y_I4_swing_rev = 1) [%]")
    ax3a.set_title("A. Reversal Prob: Confirm NewExt vs AFS RegDiv", fontweight="bold")
    ax3a.legend(loc="best", fontsize=7.2); ax3a.grid(alpha=0.25)

    qr = core["afs_anatomy"]["slope_curv_quadrants"]
    qkeys = ["Q1_sync_accel", "Q2_sync_decel", "Q3_slope_div", "Q4_counter_turn"]
    qlbls = ["Q1 SyncAccel", "Q2 SyncDecel", "Q3 SlopeDiv", "Q4 CounterTurn"]
    q_exh = [np.nanmean([r[q]["p_exhaust_pct"] for r in qr if r[q]["p_exhaust_pct"] is not None]) for q in qkeys]
    q_swr = [np.nanmean([r[q]["p_swrev_pct"] for r in qr if r[q]["p_swrev_pct"] is not None]) for q in qkeys]
    xq = np.arange(len(qkeys))
    ax3b.bar(xq - 0.18, q_swr, width=0.35, color="#1f77b4", label="Mean P(SwRev%)")
    ax3b.bar(xq + 0.18, q_exh, width=0.35, color="#ff7f0e", label="Mean P(Exhaust%)")
    ax3b.set_xticks(xq); ax3b.set_xticklabels(qlbls, rotation=15, fontsize=7.5)
    ax3b.set_ylabel("Probability (%)")
    ax3b.set_title("B. Price-AFS Slope/Curv 4-Quadrant Sync (k=2..8)", fontweight="bold")
    ax3b.legend(loc="best", fontsize=7.4); ax3b.grid(axis="y", alpha=0.25)

    cr = core["afs_anatomy"]["mtf_divergence_cascade"]
    ckeys = ["single_reg", "dual_reg_k_kp2", "reg_in_low_par_vol", "reg_in_high_par_vol"]
    clbls = ["Single RegDiv", "Dual k & k+2", "In Low ParVol", "In High ParVol"]
    c_bps = [np.nanmean([r[c]["mean_bps"] for r in cr if r[c]["mean_bps"] is not None]) for c in ckeys]
    xc = np.arange(len(ckeys))
    ax3c.bar(xc, c_bps, color=["#7f7f7f", "#9467bd", "#2ca02c", "#d62728"])
    ax3c.axhline(0.0, color="black", lw=0.8)
    ax3c.set_xticks(xc); ax3c.set_xticklabels(clbls, rotation=15, fontsize=7.5)
    ax3c.set_ylabel("Mean Reversal Return (bps)")
    ax3c.set_title("C. MTF Cross-Scale AFS Divergence Cascade", fontweight="bold")
    ax3c.grid(axis="y", alpha=0.25)
    fig3.tight_layout()
    fig3.savefig(PLOTS_DIR / "obs_cs24_afs_divergence_anatomy.png", bbox_inches="tight")
    plt.close(fig3)

    # Fig 4: F7_AFS_Div -> I4* LOSO Lift & CS22_E4 B26 Trade Separation
    fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(14.4, 5.0))
    sw = core["afs_i4_audit"]["Y_I4_swing_rev"]
    ex = core["afs_i4_audit"]["Y_I4_exhaust"]
    xi = np.arange(len(sw))
    ax4a.plot(xi, [r["base_loso_auc"] for r in sw], "o--", color="#7f7f7f", label="SwRev Base LOSO")
    ax4a.plot(xi, [r["f7_loso_auc"] for r in sw], "s-", color="#1f77b4", lw=1.9, label="SwRev +F7_AFS LOSO")
    ax4a.plot(xi, [r["base_loso_auc"] for r in ex], "o:", color="#ff7f0e", label="Exhaust Base LOSO")
    ax4a.plot(xi, [r["f7_loso_auc"] for r in ex], "D-", color="#d62728", lw=1.9, label="Exhaust +F7_AFS LOSO")
    ax4a.set_xticks(xi); ax4a.set_xticklabels([f"{r['scale_k']}h" for r in sw])
    ax4a.set_ylabel("B2..B6 Strict LOSO AUROC")
    ax4a.set_title("A. F7_AFS_Div Incremental Lift on Y_I4* (Strict LOSO)", fontweight="bold")
    ax4a.legend(loc="best", fontsize=7.6); ax4a.grid(alpha=0.25)

    ts_sep = core["afs_trade_sep"]
    bnames = ["CS22_E4_All", "CS22_E4_1D_Only", "CS22_E4_4H_R3"]
    xt = np.arange(len(bnames))
    ax4b.bar(xt - 0.18, [ts_sep[b]["no_opposed_reg_div"]["pf"] for b in bnames], width=0.35, color="#1f77b4", label="No Opposed RegDiv")
    ax4b.bar(xt + 0.18, [ts_sep[b]["reg_div_turn_opposed"]["pf"] for b in bnames], width=0.35, color="#d62728", label="Opposed RegDiv+Turn")
    ax4b.axhline(1.0, color="black", ls="--", lw=0.8)
    ax4b.set_xticks(xt); ax4b.set_xticklabels(["All E4", "1D (C1+S1)", "4H R3"])
    ax4b.set_ylabel("B26 OOS Trade PF (40bps)")
    ax4b.set_title("B. CS22_E4 B26 PF Sep by Opposed AFS RegDiv", fontweight="bold")
    ax4b.legend(loc="best", fontsize=7.8); ax4b.grid(axis="y", alpha=0.25)
    fig4.tight_layout()
    fig4.savefig(PLOTS_DIR / "obs_cs24_afs_i4_loso_and_trade_sep.png", bbox_inches="tight")
    plt.close(fig4)


# ==============================================================================
# 5. MAIN
# ==============================================================================

def main() -> None:
    t0 = time.time()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print("CS-24 (#228): Cascade/Pyramid/AFS Library, PyrMacroAlign, S4 & AFS Div")
    print("=" * 72)

    df_1h, df_1m = load_sealed_wf_universe()
    assert df_1h.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1h.index.tz)
    assert df_1m.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1m.index.tz)

    print("[Stage 1] Running CS-24 H1..H4 on sealed BTCUSD Dev Universe (< 2026-04-01)...")
    core = run_cs24_core(df_1h, df_1m, include_full_analysis=True)
    base_ctx, df_1d = core["base_ctx"], core["df_1d"]

    ts_1m_sec = base_ctx["ts_1m_sec"]
    c_1m = df_1m["close"].to_numpy(dtype=float)
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    block_bounds = [
        {
            "id": b_id, "start": s_str, "end": e_str,
            "s_sec": int((pd.Timestamp(f"{s_str} 00:00:00+00:00") - epoch).total_seconds()),
            "e_sec": int((pd.Timestamp(f"{e_str} 23:59:59+00:00") + pd.Timedelta(seconds=1) - epoch).total_seconds()),
        }
        for b_id, s_str, e_str in WF_DEV_BLOCKS
    ]
    i_b2_1m = int(np.searchsorted(ts_1m_sec, block_bounds[1]["s_sec"], side="left"))
    purge_sec = int(WF_DEFAULT_PURGE_HOURS) * 3600

    raw_metrics: dict[str, Any] = {}
    all_eq_1m: dict[str, np.ndarray] = {}
    daily_rets: dict[str, np.ndarray] = {}
    scorecard: list[dict[str, Any]] = []
    max_align_err = 0.0

    for sn, tr_list in core["trades"].items():
        s40 = _summarize_subset(tr_list, use_60bps=False)
        s60 = _summarize_subset(tr_list, use_60bps=True)
        s_lg = _summarize_subset([t for t in tr_list if t["side"] == "long"], use_60bps=False)
        s_sh = _summarize_subset([t for t in tr_list if t["side"] == "short"], use_60bps=False)
        eq_1m, mtm_mdd, peak_lev, term_mtm_adj, daily_r = _build_1m_mtm_and_daily(tr_list, ts_1m_sec, c_1m, df_1d.index)
        align_err = abs(term_mtm_adj - float(sum(float(t["net_ret_40"]) * 100.0 for t in tr_list)))
        max_align_err = max(max_align_err, align_err)
        assert align_err < 1e-4, f"1m MTM alignment error in {sn}: {align_err}"
        mtm_calmar = round(s40["tot"] / abs(mtm_mdd), 2) if mtm_mdd < 0.0 else 0.0

        sub_b26 = eq_1m[i_b2_1m:] - (eq_1m[i_b2_1m - 1] if i_b2_1m > 0 else 0.0)
        tot_b26 = round(float(daily_r.loc["2022-01-01":].sum()), 2)
        pk_b26 = np.maximum.accumulate(np.concatenate([[0.0], sub_b26]))[1:]
        mdd_b26 = round(float(np.min(np.concatenate([[0.0], sub_b26 - pk_b26]))), 2) if len(sub_b26) else 0.0
        cal_b26 = round(tot_b26 / abs(mdd_b26), 2) if mdd_b26 < 0.0 else 0.0

        blocks_out = {}
        pos_purged = 0
        for blk in block_bounds:
            bid = blk["id"]
            sb_p = [t for t in tr_list if t["entry_sec"] >= blk["s_sec"] + purge_sec and t["exit_sec"] <= blk["e_sec"]]
            mtm_bt = round(float(daily_r.loc[blk["start"]:blk["end"]].sum()), 2)
            i0 = int(np.searchsorted(ts_1m_sec, blk["s_sec"], side="left"))
            i1 = int(np.searchsorted(ts_1m_sec, blk["e_sec"], side="left"))
            sub_e = eq_1m[i0:i1] - (eq_1m[i0 - 1] if i0 > 0 else 0.0)
            pk_b = np.maximum.accumulate(np.concatenate([[0.0], sub_e]))[1:]
            blk_mdd = round(float(np.min(np.concatenate([[0.0], sub_e - pk_b]))), 2) if len(sub_e) else 0.0
            sp40 = _summarize_subset(sb_p, use_60bps=False)
            if sp40["tot"] > 0.0:
                pos_purged += 1
            blocks_out[bid] = {"mtm_tot_40": mtm_bt, "mtm_mdd": blk_mdd, "purged_n": sp40["n"], "purged_pf": sp40["pf"], "purged_tot_40": sp40["tot"]}

        pval = _stationary_bootstrap_pvalue(daily_r.to_numpy(dtype=float))
        all_eq_1m[sn] = eq_1m
        daily_rets[sn] = daily_r.to_numpy(dtype=float)
        raw_metrics[sn] = {
            "full_40bps": s40, "full_60bps": s60,
            "mtm_mdd": round(float(mtm_mdd), 2), "mtm_calmar": mtm_calmar,
            "peak_lev": round(float(peak_lev), 2),
            "b26_oos": {"tot40": tot_b26, "mdd": mdd_b26, "calmar": cal_b26},
            "long_40bps": s_lg, "short_40bps": s_sh,
            "pos_blocks_purged": pos_purged, "bootstrap_p": round(float(pval), 6),
            "align_err": float(align_err), "blocks": blocks_out,
        }
        scorecard.append({
            "strategy": sn, "n": s40["n"], "wr": s40["wr"], "pf_40": s40["pf"],
            "tot_40": s40["tot"], "tot_60": s60["tot"], "mdd_1m": round(float(mtm_mdd), 2),
            "calmar": mtm_calmar, "long_tot": s_lg["tot"], "short_tot": s_sh["tot"],
            "b1_tot": blocks_out["B1_HighVol_Bull"]["mtm_tot_40"],
            "b4_tot": blocks_out["B4_PostHalving_ChopBull"]["mtm_tot_40"],
            "b26_tot": tot_b26, "b26_dd": mdd_b26, "b26_calmar": cal_b26,
            "purged_pos_blocks": pos_purged, "p_value": round(float(pval), 6),
        })

    # Daily correlation of S4 sleeves vs CS22_E4
    e4_dr = daily_rets["CS22_E4_Combo_M1ChopDamper"]
    s4_corrs = {}
    for sk in ("S4a_CascSw_Dual", "S4b_CascSw_LowVolMR", "S4c_CascSw_HighVolMom"):
        dr = daily_rets[sk]
        c_val = float(np.corrcoef(e4_dr, dr)[0, 1]) if np.std(dr) > 1e-12 else 0.0
        s4_corrs[sk] = round(c_val, 4)

    print("\n--- CS-24 1m MTM Scorecard ---")
    for r in scorecard:
        print(
            f"  {r['strategy']:<30} N={r['n']:>3} WR={r['wr']:>4.1f}% PF={r['pf_40']:>4.2f} "
            f"Tot40={r['tot_40']:>+7.2f}% DD={r['mdd_1m']:>+6.2f}% Cal={r['calmar']:>5.2f} "
            f"B4={r['b4_tot']:>+6.2f}% B26={r['b26_tot']:>+6.2f}% B26Cal={r['b26_calmar']:>4.2f} "
            f"Purg={r['purged_pos_blocks']}/6 p={r['p_value']:.4f}"
        )
    print(f"  S4 daily correlations vs CS22_E4: {s4_corrs}")

    e4_ref = raw_metrics["CS22_E4_Combo_M1ChopDamper"]
    beats_both = sum(1 for c in core["plateau_h1"] if c["calmar"] > e4_ref["mtm_calmar"] and c["calmar_b26"] > e4_ref["b26_oos"]["calmar"])
    beats_cal = sum(1 for c in core["plateau_h1"] if c["calmar"] > e4_ref["mtm_calmar"])
    beats_b26 = sum(1 for c in core["plateau_h1"] if c["calmar_b26"] > e4_ref["b26_oos"]["calmar"])
    print(f"  [H1 PyrMacroAlign 4x4 vs CS22_E4] beats_both={beats_both}/16, beats_cal={beats_cal}/16, beats_b26={beats_b26}/16")

    print("\n[Stage 2] Running Mandatory Invariants (Causality Shock + Dual Symmetry)...")
    inv_res = run_invariants_audit(df_1h, df_1m, core)
    inv_res["max_1m_mtm_align_err"] = max_align_err

    print("\n[Stage 3] Generating 4 Visualization Plots...")
    _plot_cs24_figures(core, raw_metrics, all_eq_1m, s4_corrs)

    out_payload = {
        "issue": 228,
        "experiment_id": "CS-24",
        "holdout_sealed_after": HOLDOUT_START,
        "dataset": {
            "symbol": "BTCUSD",
            "dev_start": str(df_1h.index.min()),
            "dev_end": str(df_1h.index.max()),
            "n_1h": len(df_1h),
            "n_1m": len(df_1m),
        },
        "invariants": inv_res,
        "h1_pyrmacro_align": {
            "plateau_4x4": core["plateau_h1"],
            "plateau_summary": {
                "ref_calmar": e4_ref["mtm_calmar"],
                "ref_b26_calmar": e4_ref["b26_oos"]["calmar"],
                "beats_both": beats_both,
                "beats_cal": beats_cal,
                "beats_b26": beats_b26,
                "verdict": "Supported" if beats_both >= 9 else ("Constrained" if beats_both >= 1 else "Refuted"),
            },
        },
        "h2_s4_cascswing": {"daily_corr_vs_cs22_e4": s4_corrs},
        "h3_afs_price_divergence": {
            "anatomy": core["afs_anatomy"],
            "f7_to_i4_audit": core["afs_i4_audit"],
        },
        "h4_portfolio": {
            "scorecard": scorecard,
            "raw_metrics": raw_metrics,
            "afs_trade_sep": core["afs_trade_sep"],
        },
    }
    mpath = EXP_DIR / "metrics.json"
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(_clean_json(out_payload), f, indent=2, ensure_ascii=False, allow_nan=False)
    print(f"\n[DONE] CS-24 saved to {mpath} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
