#!/usr/bin/env python3
"""CS-11 (#194): 5-Axis CONC-INF-001 Essential Failure Taxonomy & Synergy/Defense Validation.

Executes strictly on the sealed Dev Universe (`2020-01-01..2026-03-31`, with
`Final Holdout >= 2026-04-01 00:00Z` 100% SEALED) under `SPEC-EVAL-001 v1.0.0`:
  Track 1: Exhaustive causal forensic dissection of every trade (especially losers) across
           `CS10_C1_I4_SoftDelev`, `CS3_S1_E3_PyrShield_Ch45`, `CS8_R3_SF_ContVeto`,
           `CS10_R3_I3I4_Cliff50`, and `CS10_R3_I4_TrailTight`, plus post-mortems of
           CS-10's failed controls (`R3_I4_Brake` and `S1_I4_TrailTight` in B5).
  Track 2: Scale-free opposing macro wall operator (`EXT_1H_SCALES` `[55..1597]`),
           synergy combinations (`R3_I4_TrailTight` + `Cliff50` + `C1_I5_EffSize`), and
           targeted failure defenses (`OppWallSoft/Veto`, `I5ChopDelev`, `GivebackTrail`),
           plus `4x4` sensitivity plateau and full causality / dual-symmetry audits.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
    WF_DEV_END,
    WF_DEV_START,
)
from src.mtf_bb_field import invert_ohlc_log_dual


def _load_mod(name: str, rel_path: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp171 = _load_mod("exp171_cs11", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp173 = _load_mod("exp173_cs11", "03_KNOWLEDGE/experiments/173-cs03-pyramid-convolution-and-core-evolution/run.py")
exp177 = _load_mod("exp177_cs11", "03_KNOWLEDGE/experiments/177-cs05d-dynamic-trail-retrace-and-compact-4layer/run.py")
exp181 = _load_mod("exp181_cs11", "03_KNOWLEDGE/experiments/181-cs06-4layer-sa-portfolio-integration/run.py")
exp186 = _load_mod("exp186_cs11", "03_KNOWLEDGE/experiments/186-cs08-scalefree-mor181-and-shallow-wave2/run.py")
exp192 = _load_mod("exp192_cs11", "03_KNOWLEDGE/experiments/192-cs10-ideal-info-portfolio-integration/run.py")

FEE_40 = float(STANDARD_FRICTION_COST)
FEE_60 = float(STRESS_FRICTION_COST)
WALL_SCALES_1H: tuple[int, ...] = (55, 89, 144, 233, 377, 610, 987, 1597)
FAILURE_ARCHETYPES: tuple[str, ...] = (
    "F_I4_ProfitGiveback",
    "F_I2_NoiseShakeout",
    "F_I3_MacroWall",
    "F_I4_LateExhaust",
    "F_I5_ChopFriction",
    "F_I1_PureFakeout",
)

assert_holdout_sealed = exp171.assert_holdout_sealed
load_sealed_wf_universe = exp171.load_sealed_wf_universe
resample_1d = exp171.resample_1d
to_unix_sec = exp171.to_unix_sec
_make_trade = exp171._make_trade
_scan_1m_chandelier_bar = exp171._scan_1m_chandelier_bar
_build_1m_mtm_and_daily = exp171._build_1m_mtm_and_daily
_summarize_subset = exp171._summarize_subset
_stationary_bootstrap_pvalue = exp171._stationary_bootstrap_pvalue
sim_bm1_donchian = exp171.sim_bm1_donchian
sim_cs2_donch_log = exp171.sim_cs2_donch_log
sim_cs2_consensus_hysteresis = exp171.sim_cs2_consensus_hysteresis

_sim_tsmom_with_overlay = exp173._sim_tsmom_with_overlay
_build_blend_trades = exp173._build_blend_trades
simulate_trail_retrace_1m = exp177.simulate_trail_retrace_1m


# ==============================================================================
# SECTION 1: SCALE-FREE OPPOSING MACRO WALL OPERATOR & 4H SIMULATOR
# ==============================================================================

def compute_scalefree_opposing_wall(
    lc_1h: np.ndarray,
    atr20_1h: np.ndarray,
    wall_scales: tuple[int, ...] = WALL_SCALES_1H,
    max_dist_atr: float = 2.5,
    slope_lag: int = 6,
) -> dict[str, np.ndarray]:
    """Compute strictly causal, exact dual-symmetric opposing macro SMA wall density.

    Across scale-free 1H Fibonacci scales `(55..1597)` (no single fixed period),
    measures the fraction of valid SMAs lying directly ahead of price (`0 <= dist <= max_dist_atr`)
    whose slope opposes the trade direction (`slope < 0` for longs, `slope > 0` for shorts).
    Under `invert_ohlc_log_dual`, `opp_wall_long` maps identically to `opp_wall_short`.
    """
    n = len(lc_1h)
    m = len(wall_scales)
    hits_lg = np.zeros((n, m), dtype=bool)
    hits_sh = np.zeros((n, m), dtype=bool)
    valid = np.zeros((n, m), dtype=bool)
    atr_safe = np.maximum(atr20_1h, 1e-8)
    fin_atr = np.isfinite(atr20_1h) & (atr20_1h > 0.0)

    for j, k in enumerate(wall_scales):
        sma = exp186._rolling_mean_exact(lc_1h, k)
        sma_prev = np.full(n, np.nan, dtype=float)
        if n > slope_lag:
            sma_prev[slope_lag:] = sma[:-slope_lag]
        ok = np.isfinite(sma) & np.isfinite(sma_prev) & fin_atr
        dist = np.where(ok, (sma - lc_1h) / atr_safe, np.nan)
        slp = np.where(ok, (sma - sma_prev) / atr_safe, np.nan)
        valid[:, j] = ok
        hits_lg[:, j] = ok & (dist >= 0.0) & (dist <= max_dist_atr) & (slp < 0.0)
        hits_sh[:, j] = ok & (dist <= 0.0) & (dist >= -max_dist_atr) & (slp > 0.0)

    cnt = np.sum(valid, axis=1)
    opp_long = np.where(cnt > 0, np.sum(hits_lg, axis=1) / np.maximum(cnt, 1), np.nan)
    opp_short = np.where(cnt > 0, np.sum(hits_sh, axis=1) / np.maximum(cnt, 1), np.nan)
    return {
        "opp_wall_long": opp_long,
        "opp_wall_short": opp_short,
    }


def sim_4h_sleeve_cs11(
    base_ctx: dict[str, Any],
    entry_veto_fn: Callable[[int, int, int], bool] | None = None,
    weight_fn: Callable[[int, int, int], float] | None = None,
    k_chand_fn: Callable[[int, float], float] | None = None,
    delta_conf: float = 0.75,
    d_trail: float = 0.50,
    k_chand_base: float = 6.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Extended strictly causal 4H N55 L_swing + 1M trail-retrace simulator with running MFE pass-through."""
    ts_4h_close = base_ctx["ts_4h_close"]
    cand_dir_4h = base_ctx["cand_dir_4h"]
    l_rev_4h = base_ctx["l_rev_4h"]
    atr_4h = base_ctx["atr_4h"]
    h4_sa = base_ctx["h4_sa_score"]
    ts_1h_close = base_ctx["ts_1h_close"]
    h1_vol_z = base_ctx["h1_vol_z"]

    ts_1m_sec = base_ctx["ts_1m_sec"]
    o_1m = base_ctx["o_1m"]
    lh_1m = base_ctx["lh_1m"]
    ll_1m = base_ctx["ll_1m"]
    n4 = len(ts_4h_close)
    n1 = len(ts_1m_sec)

    trades: list[dict[str, Any]] = []
    stats = {"candidates": 0, "filled": 0, "volz_braked": 0, "custom_vetoed": 0}
    next_free_sec = 0

    for t in range(70, n4 - 2):
        t_close_sec = int(ts_4h_close[t])
        if t_close_sec < next_free_sec:
            continue
        d_val = int(cand_dir_4h[t])
        if d_val == 0:
            continue
        sa_v = float(h4_sa[t])
        if not np.isfinite(sa_v) or (float(d_val) * sa_v <= 0.0):
            continue

        stats["candidates"] += 1
        i0 = int(np.searchsorted(ts_1m_sec, t_close_sec, side="left"))
        i_brk_lim = int(np.searchsorted(ts_1m_sec, t_close_sec + 86400, side="left"))
        if i0 >= n1 or i_brk_lim <= i0:
            continue

        res_tr = simulate_trail_retrace_1m(
            lh_1m, ll_1m, base_ctx["lo_1m"],
            float(l_rev_4h[t]), float(atr_4h[t]), d_val,
            delta_conf, d_trail, i0, i_brk_lim, max_ret_bars=1440,
        )
        if not res_tr["broken"] or not res_tr["filled"]:
            continue
        stats["filled"] += 1

        u_fill = int(res_tr["u_fill"])
        ent_sec = int(ts_1m_sec[u_fill]) + 60
        h1_fill = int(np.searchsorted(ts_1h_close, ent_sec, side="right")) - 1
        h4_ent = int(np.searchsorted(ts_4h_close, ent_sec, side="right")) - 1
        if h1_fill < 0 or h4_ent < 0:
            continue

        vz_fill = float(h1_vol_z[h1_fill])
        if np.isfinite(vz_fill) and vz_fill > 0.50:
            stats["volz_braked"] += 1
            next_free_sec = ent_sec + 14400
            continue

        if entry_veto_fn is not None and entry_veto_fn(h1_fill, h4_ent, d_val):
            stats["custom_vetoed"] += 1
            next_free_sec = ent_sec + 14400
            continue

        w_trade = float(weight_fn(h1_fill, h4_ent, d_val)) if weight_fn is not None else 1.0
        lp_ent = float(res_tr["px_fill"])
        p_ent = float(np.exp(lp_ent))
        ext_log = lp_ent
        entry_atr = float(atr_4h[t])
        t0_sec = int(base_ctx["ts_4h_open"][t])

        ex_sec = 0
        p_ex = 0.0
        reason = "eod_flat"
        t_start_4h = max(t + 1, int(np.searchsorted(ts_4h_close, ent_sec, side="right")) - 1)
        for k4 in range(t_start_4h, n4 - 1):
            b_start = max(ent_sec, int(base_ctx["ts_4h_open"][k4]))
            b_end = int(ts_4h_close[k4])
            running_mfe_atr = float(d_val) * (ext_log - lp_ent) / max(entry_atr, 1e-8)
            k_cur = float(k_chand_fn(k4 - 1, running_mfe_atr)) if k_chand_fn is not None else k_chand_base
            if b_end > b_start:
                stopped, s_sec, fill_px, ext_log = _scan_1m_chandelier_bar(
                    ts_1m_sec, o_1m, lh_1m, ll_1m, b_start, b_end, d_val, ext_log, k_cur, entry_atr
                )
                if stopped:
                    ex_sec = s_sec
                    p_ex = fill_px
                    reason = "1m_chand"
                    break
            if b_end >= ent_sec:
                sa_cur = float(h4_sa[k4])
                if np.isfinite(sa_cur) and (float(d_val) * sa_cur < 0.0):
                    i_ex = int(np.searchsorted(ts_1m_sec, b_end, side="left"))
                    if i_ex < n1:
                        ex_sec = b_end
                        p_ex = float(o_1m[i_ex])
                        reason = "4h_sa_flip"
                        break

        if ex_sec == 0:
            ex_sec = int(ts_1m_sec[-1]) + 60
            p_ex = float(np.exp(base_ctx["lc_1m"][-1]))
            reason = "eod_flat"

        trades.append(_make_trade(t0_sec, ent_sec, ex_sec, d_val, p_ent, p_ex, weight=w_trade, reason=reason))
        next_free_sec = ex_sec

    return trades, stats


# ==============================================================================
# SECTION 2: TRACK 1 - EXHAUSTIVE 5-AXIS FORENSIC FAILURE TAXONOMY
# ==============================================================================

def _block_for_sec(ent_sec: int, block_bounds: list[dict[str, Any]]) -> str:
    for b in block_bounds:
        if b["s_sec"] <= ent_sec < b["e_sec"]:
            return str(b["id"])
    return "Other"


def enrich_trades_forensics(
    tr_list: list[dict[str, Any]],
    sleeve_kind: str,
    df_1d: pd.DataFrame,
    base_ctx: dict[str, Any],
    sf_ctx: dict[str, Any],
    ideal_sig: dict[str, np.ndarray],
    wall_sig: dict[str, np.ndarray],
    block_bounds: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Enrich every trade with MFE/MAE, post-exit 7d excursion, efficiency & entry causal state."""
    ts_1m_sec = base_ctx["ts_1m_sec"]
    lh_1m = base_ctx["lh_1m"]
    ll_1m = base_ctx["ll_1m"]
    ts_1h_close = base_ctx["ts_1h_close"]
    ts_4h_close = base_ctx["ts_4h_close"]
    lc_4h = base_ctx["pyr_4h"]["lc"]
    atr_4h = base_ctx["atr_4h"]
    atr_1d = base_ctx["pyr_1d"]["atr20"]
    ts_1d_open = to_unix_sec(pd.DatetimeIndex(df_1d.index))

    z_i3 = ideal_sig["z_i3_hold"]
    z_i4_rev = ideal_sig["z_i4_rev"]
    z_i4_exh = ideal_sig["z_i4_exhaust"]
    z_i5_eff = ideal_sig["z_i5_eff"]
    cliff_d = sf_ctx["sf_cliff_density"]
    opp_lg = wall_sig["opp_wall_long"]
    opp_sh = wall_sig["opp_wall_short"]
    h1_vol_z = base_ctx["h1_vol_z"]
    pos_c1h = sf_ctx["pos_cont_1h"]
    n1 = len(ts_1m_sec)
    n4 = len(ts_4h_close)

    enriched: list[dict[str, Any]] = []
    for tr in tr_list:
        ent_s = int(tr["entry_sec"])
        ex_s = int(tr["exit_sec"])
        t0_s = int(tr["t0_sec"])
        d_val = 1 if tr["side"] == "long" else -1
        lp_ent = float(np.log(float(tr["p_ent"])))

        h1_ent = max(0, int(np.searchsorted(ts_1h_close, ent_s, side="right")) - 1)
        h4_ent = max(0, int(np.searchsorted(ts_4h_close, ent_s, side="right")) - 1)
        if sleeve_kind == "1d":
            idx_1d = max(0, int(np.searchsorted(ts_1d_open, t0_s, side="right")) - 1)
            entry_atr = float(atr_1d[idx_1d])
            if not np.isfinite(entry_atr) or entry_atr <= 0.0:
                entry_atr = float(atr_4h[h4_ent])
        else:
            entry_atr = float(atr_4h[h4_ent])
        entry_atr = max(float(entry_atr), 1e-6)

        i_ent = int(np.searchsorted(ts_1m_sec, ent_s, side="left"))
        i_ex = int(np.searchsorted(ts_1m_sec, ex_s, side="left"))
        i_post7d = int(np.searchsorted(ts_1m_sec, ex_s + 7 * 86400, side="left"))

        if i_ex > i_ent and i_ent < n1:
            hi_in = float(np.max(lh_1m[i_ent:i_ex]))
            lo_in = float(np.min(ll_1m[i_ent:i_ex]))
            mfe_in = (hi_in - lp_ent) / entry_atr if d_val == 1 else (lp_ent - lo_in) / entry_atr
            mae_in = (lp_ent - lo_in) / entry_atr if d_val == 1 else (hi_in - lp_ent) / entry_atr
        else:
            mfe_in, mae_in = 0.0, 0.0

        if i_post7d > i_ex and i_ex < n1:
            hi_post = float(np.max(lh_1m[i_ex:i_post7d]))
            lo_post = float(np.min(ll_1m[i_ex:i_post7d]))
            post7d_mfe = (hi_post - lp_ent) / entry_atr if d_val == 1 else (lp_ent - lo_post) / entry_atr
        else:
            post7d_mfe = mfe_in

        j0 = h4_ent
        j1 = min(n4 - 1, j0 + 42)
        if j1 > j0:
            path = float(np.sum(np.abs(np.diff(lc_4h[j0 : j1 + 1]))))
            realized_eff = abs(float(lc_4h[j1] - lc_4h[j0])) / max(path, 1e-12)
        else:
            realized_eff = 0.0

        ow_v = float(opp_lg[h1_ent] if d_val == 1 else opp_sh[h1_ent])
        if not np.isfinite(ow_v):
            ow_v = 0.0
        cl_v = float(cliff_d[h1_ent]) if np.isfinite(cliff_d[h1_ent]) else 0.0
        vz_v = float(h1_vol_z[h1_ent]) if np.isfinite(h1_vol_z[h1_ent]) else 0.0
        pc_v = float(abs(pos_c1h[h1_ent])) if np.isfinite(pos_c1h[h1_ent]) else 0.0

        zi3 = float(z_i3[h4_ent])
        zi4r = float(z_i4_rev[h4_ent])
        zi4e = float(z_i4_exh[h4_ent])
        zi5 = float(z_i5_eff[h4_ent])
        g_ret = float(tr["gross_ret"])
        n_ret40 = float(tr["net_ret_40"])

        archetype = "Winner"
        if n_ret40 < 0.0:
            if mfe_in >= 2.0:
                archetype = "F_I4_ProfitGiveback"
            elif post7d_mfe >= 3.0:
                archetype = "F_I2_NoiseShakeout"
            elif ow_v >= 0.25:
                archetype = "F_I3_MacroWall"
            elif (zi4r > 0.50) or (zi4e > 0.50):
                archetype = "F_I4_LateExhaust"
            elif (realized_eff < 0.22) or (g_ret > -0.002):
                archetype = "F_I5_ChopFriction"
            else:
                archetype = "F_I1_PureFakeout"

        enriched.append({
            **tr,
            "block": _block_for_sec(ent_s, block_bounds),
            "hold_hours": round((ex_s - ent_s) / 3600.0, 2),
            "entry_atr_log": round(entry_atr, 5),
            "fee_over_atr": round(FEE_40 / entry_atr, 3),
            "mfe_in_atr": round(float(mfe_in), 3),
            "mae_in_atr": round(float(mae_in), 3),
            "post7d_mfe_atr": round(float(post7d_mfe), 3),
            "realized_7d_eff": round(float(realized_eff), 3),
            "opp_wall_dir": round(ow_v, 3),
            "sf_cliff_density": round(cl_v, 3),
            "h1_vol_z": round(vz_v, 3),
            "abs_pos_cont_1h": round(pc_v, 3),
            "z_i3_hold": round(zi3, 3),
            "z_i4_rev": round(zi4r, 3),
            "z_i4_exhaust": round(zi4e, 3),
            "z_i5_eff": round(zi5, 3),
            "archetype": archetype,
        })
    return enriched


def summarize_failure_taxonomy(enriched: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize counts, loss share, feature means, and block distribution by failure archetype."""
    losers = [t for t in enriched if float(t["net_ret_40"]) < 0.0]
    winners = [t for t in enriched if float(t["net_ret_40"]) > 0.0]
    total_loss = abs(sum(float(t["net_ret_40"]) for t in losers)) * 100.0
    n_losers = len(losers)

    by_arch: dict[str, Any] = {}
    for arch in FAILURE_ARCHETYPES:
        sub = [t for t in losers if t["archetype"] == arch]
        loss_pct = abs(sum(float(t["net_ret_40"]) for t in sub)) * 100.0
        by_arch[arch] = {
            "count": len(sub),
            "loser_pct": round(100.0 * len(sub) / max(n_losers, 1), 1),
            "loss_sum_pct": round(-loss_pct, 2),
            "loss_share_pct": round(100.0 * loss_pct / max(total_loss, 1e-9), 1),
            "mean_ret_pct": round(float(np.mean([t["net_ret_40"] * 100.0 for t in sub])), 2) if sub else 0.0,
            "mean_mfe_atr": round(float(np.mean([t["mfe_in_atr"] for t in sub])), 2) if sub else 0.0,
            "mean_mae_atr": round(float(np.mean([t["mae_in_atr"] for t in sub])), 2) if sub else 0.0,
            "mean_post7d_atr": round(float(np.mean([t["post7d_mfe_atr"] for t in sub])), 2) if sub else 0.0,
            "mean_opp_wall": round(float(np.mean([t["opp_wall_dir"] for t in sub])), 3) if sub else 0.0,
            "mean_z_i3_hold": round(float(np.mean([t["z_i3_hold"] for t in sub])), 3) if sub else 0.0,
            "mean_z_i4_rev": round(float(np.mean([t["z_i4_rev"] for t in sub])), 3) if sub else 0.0,
            "mean_z_i4_exhaust": round(float(np.mean([t["z_i4_exhaust"] for t in sub])), 3) if sub else 0.0,
            "mean_z_i5_eff": round(float(np.mean([t["z_i5_eff"] for t in sub])), 3) if sub else 0.0,
            "mean_sf_cliff": round(float(np.mean([t["sf_cliff_density"] for t in sub])), 3) if sub else 0.0,
            "mean_eff_7d": round(float(np.mean([t["realized_7d_eff"] for t in sub])), 3) if sub else 0.0,
        }

    feat_keys = ["opp_wall_dir", "z_i3_hold", "z_i4_rev", "z_i4_exhaust", "z_i5_eff", "sf_cliff_density", "h1_vol_z", "fee_over_atr"]
    winner_means = {k: (round(float(np.mean([t[k] for t in winners])), 3) if winners else 0.0) for k in feat_keys}
    loser_means = {k: (round(float(np.mean([t[k] for t in losers])), 3) if losers else 0.0) for k in feat_keys}

    # Preventable / Partially Addressable = Giveback + NoiseShakeout + MacroWall + LateExhaust + ChopFriction vs PureFakeout
    struct_losers = [t for t in losers if t["archetype"] != "F_I1_PureFakeout"]
    struct_loss = abs(sum(float(t["net_ret_40"]) for t in struct_losers)) * 100.0

    by_block: dict[str, Any] = {}
    for b_id, _, _ in WF_DEV_BLOCKS:
        b_all = [t for t in enriched if t["block"] == b_id]
        b_los = [t for t in b_all if float(t["net_ret_40"]) < 0.0]
        by_block[b_id] = {
            "n_trades": len(b_all),
            "n_losers": len(b_los),
            "net_40_pct": round(sum(float(t["net_ret_40"]) * 100.0 for t in b_all), 2),
            "loss_sum_pct": round(sum(float(t["net_ret_40"]) * 100.0 for t in b_los), 2),
            "archetypes": {arch: sum(1 for t in b_los if t["archetype"] == arch) for arch in FAILURE_ARCHETYPES},
        }

    return {
        "n_trades": len(enriched),
        "n_winners": len(winners),
        "n_losers": n_losers,
        "total_loss_pct": round(-total_loss, 2),
        "structural_loser_pct": round(100.0 * len(struct_losers) / max(n_losers, 1), 1),
        "structural_loss_share_pct": round(100.0 * struct_loss / max(total_loss, 1e-9), 1),
        "winner_feature_means": winner_means,
        "loser_feature_means": loser_means,
        "archetypes": by_arch,
        "by_block": by_block,
    }


def postmortem_cs10_failed_controls(
    enriched_r3_base: list[dict[str, Any]],
    tr_r3_brake: list[dict[str, Any]],
    enriched_s1_base: list[dict[str, Any]],
    tr_s1_trail: list[dict[str, Any]],
    block_bounds: list[dict[str, Any]],
) -> dict[str, Any]:
    """Explain exactly why CS10_R3_I4_Brake and CS10_S1_I4_TrailTight underperformed."""
    brake_keys = {(int(t["t0_sec"]), int(t["entry_sec"]), str(t["side"])) for t in tr_r3_brake}
    vetoed_by_brake = [
        t for t in enriched_r3_base if (int(t["t0_sec"]), int(t["entry_sec"]), str(t["side"])) not in brake_keys
    ]
    veto_wins = [t for t in vetoed_by_brake if float(t["net_ret_40"]) > 0.0]
    veto_net = sum(float(t["net_ret_40"]) * 100.0 for t in vetoed_by_brake)

    s1_b5_base = [t for t in enriched_s1_base if t["block"] == "B5_LowVol_Bull"]
    s1_b5_trail = [
        {**t, "block": _block_for_sec(int(t["entry_sec"]), block_bounds)}
        for t in tr_s1_trail
        if _block_for_sec(int(t["entry_sec"]), block_bounds) == "B5_LowVol_Bull"
    ]
    return {
        "r3_i4_brake_vetoed_trades": [
            {
                "entry_utc": pd.to_datetime(t["entry_sec"], unit="s", utc=True).strftime("%Y-%m-%d %H:%M"),
                "side": t["side"],
                "block": t["block"],
                "net_ret_40_pct": round(float(t["net_ret_40"]) * 100.0, 2),
                "mfe_in_atr": t["mfe_in_atr"],
                "z_i4_rev": t["z_i4_rev"],
                "reason": t["reason"],
            }
            for t in vetoed_by_brake
        ],
        "r3_i4_brake_veto_summary": {
            "n_vetoed": len(vetoed_by_brake),
            "n_vetoed_winners": len(veto_wins),
            "vetoed_net_sum_pct": round(veto_net, 2),
        },
        "s1_i4_trail_b5_comparison": {
            "cs3_s1_b5_n": len(s1_b5_base),
            "cs3_s1_b5_net_pct": round(sum(float(t["net_ret_40"]) * 100.0 for t in s1_b5_base), 2),
            "cs3_s1_b5_trades": [
                {
                    "entry_utc": pd.to_datetime(t["entry_sec"], unit="s", utc=True).strftime("%Y-%m-%d"),
                    "exit_utc": pd.to_datetime(t["exit_sec"], unit="s", utc=True).strftime("%Y-%m-%d"),
                    "side": t["side"],
                    "net_ret_40_pct": round(float(t["net_ret_40"]) * 100.0, 2),
                    "reason": t["reason"],
                }
                for t in s1_b5_base
            ],
            "cs10_s1_trail_b5_n": len(s1_b5_trail),
            "cs10_s1_trail_b5_net_pct": round(sum(float(t["net_ret_40"]) * 100.0 for t in s1_b5_trail), 2),
            "cs10_s1_trail_b5_trades": [
                {
                    "entry_utc": pd.to_datetime(t["entry_sec"], unit="s", utc=True).strftime("%Y-%m-%d"),
                    "exit_utc": pd.to_datetime(t["exit_sec"], unit="s", utc=True).strftime("%Y-%m-%d"),
                    "side": t["side"],
                    "net_ret_40_pct": round(float(t["net_ret_40"]) * 100.0, 2),
                    "reason": t["reason"],
                }
                for t in s1_b5_trail
            ],
        },
    }


# ==============================================================================
# SECTION 3: FULL CS-11 SUITE (14 STRATEGIES + 4x4 PLATEAU)
# ==============================================================================

def run_cs11_suite(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    include_forensics_and_plateau: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]], pd.DataFrame]:
    df_1d = resample_1d(df_1h)
    df_4h = exp181.resample_4h(df_1h)
    base_ctx = exp181.build_4layer_context(df_1d, df_4h, df_1h, df_1m)
    sf_ctx = exp186.compute_scalefree_extended_context(df_1h, df_1d, base_ctx)
    ideal_sig = exp192.build_causal_ideal_info_signals(df_1h, df_4h, df_1d, base_ctx, sf_ctx)
    wall_sig = compute_scalefree_opposing_wall(sf_ctx["lc_1h"], sf_ctx["atr_1h"])

    ts_1m_sec = base_ctx["ts_1m_sec"]
    c_1m = df_1m["close"].to_numpy(dtype=float)
    o_1m = base_ctx["o_1m"]
    lh_1m = base_ctx["lh_1m"]
    ll_1m = base_ctx["ll_1m"]
    ts_4h_close = base_ctx["ts_4h_close"]

    # Base 1D components
    tr_e3 = sim_cs2_consensus_hysteresis(df_1d, ts_1m_sec, o_1m, lh_1m, ll_1m, "tsmom", vol_norm=False, k_trail=None)
    tr_a3 = sim_cs2_donch_log(df_1d, ts_1m_sec, o_1m, lh_1m, ll_1m, n_in=55, n_out=20, k_trail=4.5, vol_norm=False)
    tr_s1 = _sim_tsmom_with_overlay(df_1d, base_ctx["pyr_1d"], ts_1m_sec, o_1m, lh_1m, ll_1m, overlay="shield_ch45", vol_cap125=False)
    tr_e3_har = exp181._sim_tsmom_har_rv(df_1d, base_ctx, base_ctx["w_har_1d"], use_shield=False)
    tr_a3_har = exp181._sim_donch_har_rv(df_1d, base_ctx, base_ctx["w_har_1d"])
    tr_c1 = _build_blend_trades(tr_e3_har, tr_a3_har)

    pos_c1h = sf_ctx["pos_cont_1h"]
    slp_c1h = sf_ctx["slp_cont_1h"]
    cliff_d = sf_ctx["sf_cliff_density"]
    z_i3 = ideal_sig["z_i3_hold"]
    z_i4_rev = ideal_sig["z_i4_rev"]
    z_i4_exh = ideal_sig["z_i4_exhaust"]
    z_i4_haz = ideal_sig["z_i4_haz"]
    z_i5_eff = ideal_sig["z_i5_eff"]
    opp_lg = wall_sig["opp_wall_long"]
    opp_sh = wall_sig["opp_wall_short"]

    def veto_sf_cont(h1_idx: int, h4_ent: int, d_val: int) -> bool:
        pc = pos_c1h[h1_idx]
        sc = slp_c1h[h1_idx]
        return bool(np.isfinite(pc) and np.isfinite(sc) and (float(d_val) * pc < -0.25) and (float(d_val) * sc < 0.0))

    def veto_cliff50(h1_idx: int, h4_ent: int, d_val: int) -> bool:
        if veto_sf_cont(h1_idx, h4_ent, d_val):
            return True
        cd = cliff_d[h1_idx]
        return bool(np.isfinite(cd) and cd > 0.50)

    def veto_cliff50_oppwall(h1_idx: int, h4_ent: int, d_val: int) -> bool:
        if veto_cliff50(h1_idx, h4_ent, d_val):
            return True
        ow = float(opp_lg[h1_idx] if d_val == 1 else opp_sh[h1_idx])
        return bool(np.isfinite(ow) and ow >= 0.375)

    def w_i3i4(h1_idx: int, h4_ent: int, d_val: int) -> float:
        return float(np.clip(1.0 + 0.25 * float(z_i3[h4_ent]) - 0.30 * float(z_i4_rev[h4_ent]), 0.40, 1.40))

    def w_i3i4_opp(h1_idx: int, h4_ent: int, d_val: int) -> float:
        ow = float(opp_lg[h1_idx] if d_val == 1 else opp_sh[h1_idx])
        ow = ow if np.isfinite(ow) else 0.0
        return float(np.clip(w_i3i4(h1_idx, h4_ent, d_val) * np.clip(1.0 - 0.60 * ow, 0.40, 1.00), 0.30, 1.40))

    def w_i3i4_chop(h1_idx: int, h4_ent: int, d_val: int) -> float:
        m_chop = float(np.clip(1.0 + 0.30 * min(0.0, float(z_i5_eff[h4_ent])), 0.40, 1.00))
        return float(np.clip(w_i3i4(h1_idx, h4_ent, d_val) * m_chop, 0.30, 1.40))

    def w_i3i4_alldef(h1_idx: int, h4_ent: int, d_val: int) -> float:
        ow = float(opp_lg[h1_idx] if d_val == 1 else opp_sh[h1_idx])
        ow = ow if np.isfinite(ow) else 0.0
        m_ow = float(np.clip(1.0 - 0.60 * ow, 0.40, 1.00))
        m_chop = float(np.clip(1.0 + 0.30 * min(0.0, float(z_i5_eff[h4_ent])), 0.40, 1.00))
        return float(np.clip(w_i3i4(h1_idx, h4_ent, d_val) * m_ow * m_chop, 0.30, 1.40))

    def make_k_trail(k_tight: float = 3.5, giveback_k: float | None = None):
        def _fn(h4p: int, running_mfe_atr: float) -> float:
            k_v = 6.0
            if h4p >= 0 and (float(z_i4_rev[h4p]) > 0.75 or float(z_i4_exh[h4p]) > 1.0):
                k_v = k_tight
            if giveback_k is not None and h4p >= 0 and running_mfe_atr >= 2.5:
                if float(z_i4_rev[h4p]) > 0.50 or float(z_i4_exh[h4p]) > 0.75:
                    k_v = min(k_v, giveback_k)
            return k_v
        return _fn

    # Baselines (exact CS-08 & CS-10 parity)
    tr_r3_sfcont, _ = sim_4h_sleeve_cs11(base_ctx, entry_veto_fn=veto_sf_cont)
    tr_r3_cliff50, _ = sim_4h_sleeve_cs11(base_ctx, entry_veto_fn=veto_cliff50, weight_fn=w_i3i4)
    tr_r3_i4_trail, _ = sim_4h_sleeve_cs11(base_ctx, entry_veto_fn=veto_sf_cont, k_chand_fn=make_k_trail(3.5, None))
    tr_c1_i4_delev = exp192.sim_c1_with_sizing(
        tr_c1, ts_4h_close, lambda h4i: float(np.clip(1.0 - 0.25 * max(0.0, float(z_i4_haz[h4i])), 0.50, 1.00))
    )
    tr_c1_i5_eff = exp192.sim_c1_with_sizing(
        tr_c1, ts_4h_close, lambda h4i: float(np.clip(1.0 + 0.20 * float(z_i5_eff[h4i]), 0.65, 1.25))
    )
    tr_cs8_p1 = exp181._combine_weighted_sleeves([("C1", tr_c1, 0.40), ("S1", tr_s1, 0.35), ("R3_SF", tr_r3_sfcont, 0.25)])
    tr_cs10_p3 = exp181._combine_weighted_sleeves([("C1_I4", tr_c1_i4_delev, 0.40), ("S1", tr_s1, 0.35), ("R3_Cl50", tr_r3_cliff50, 0.25)])

    # CS-11 Synergy Combinations & Targeted Failure Defenses
    tr_r3_cl50_trail, _ = sim_4h_sleeve_cs11(base_ctx, entry_veto_fn=veto_cliff50, weight_fn=w_i3i4, k_chand_fn=make_k_trail(3.5, None))
    tr_c1_i4_i5 = exp192.sim_c1_with_sizing(
        tr_c1, ts_4h_close,
        lambda h4i: float(np.clip((1.0 - 0.25 * max(0.0, float(z_i4_haz[h4i]))) * (1.0 + 0.20 * float(z_i5_eff[h4i])), 0.45, 1.25)),
    )
    tr_cs11_p1 = exp181._combine_weighted_sleeves([("C1_I4", tr_c1_i4_delev, 0.40), ("S1", tr_s1, 0.35), ("R3_TrCl50", tr_r3_cl50_trail, 0.25)])
    tr_cs11_p2 = exp181._combine_weighted_sleeves([("C1_I4I5", tr_c1_i4_i5, 0.40), ("S1", tr_s1, 0.35), ("R3_TrCl50", tr_r3_cl50_trail, 0.25)])

    tr_r3_oppsoft, _ = sim_4h_sleeve_cs11(base_ctx, entry_veto_fn=veto_cliff50, weight_fn=w_i3i4_opp, k_chand_fn=make_k_trail(3.5, None))
    tr_r3_oppveto, _ = sim_4h_sleeve_cs11(base_ctx, entry_veto_fn=veto_cliff50_oppwall, weight_fn=w_i3i4, k_chand_fn=make_k_trail(3.5, None))
    tr_r3_i5chop, _ = sim_4h_sleeve_cs11(base_ctx, entry_veto_fn=veto_cliff50, weight_fn=w_i3i4_chop, k_chand_fn=make_k_trail(3.5, None))
    tr_r3_giveback, _ = sim_4h_sleeve_cs11(base_ctx, entry_veto_fn=veto_cliff50, weight_fn=w_i3i4, k_chand_fn=make_k_trail(3.5, 3.0))
    tr_r3_alldef, _ = sim_4h_sleeve_cs11(base_ctx, entry_veto_fn=veto_cliff50, weight_fn=w_i3i4_alldef, k_chand_fn=make_k_trail(3.5, 3.0))

    tr_cs11_p3 = exp181._combine_weighted_sleeves([("C1_I4I5", tr_c1_i4_i5, 0.40), ("S1", tr_s1, 0.35), ("R3_OppSoft", tr_r3_oppsoft, 0.25)])
    tr_cs11_p4 = exp181._combine_weighted_sleeves([("C1_I4I5", tr_c1_i4_i5, 0.40), ("S1", tr_s1, 0.35), ("R3_AllDef", tr_r3_alldef, 0.25)])

    res: dict[str, list[dict[str, Any]]] = {
        "CS8_P1_Unified_C1_S1_SFR3Cont": tr_cs8_p1,
        "CS10_P3_Unified_C1I4_S1_R3Cliff50": tr_cs10_p3,
        "CS10_R3_I4_TrailTight": tr_r3_i4_trail,
        "CS10_C1_I5_EffSize": tr_c1_i5_eff,
        "CS11_R3_Cliff50_TrailTight": tr_r3_cl50_trail,
        "CS11_C1_I4Delev_I5Eff": tr_c1_i4_i5,
        "CS11_P1_Synergy_P3_Plus_TrailTight": tr_cs11_p1,
        "CS11_P2_Synergy_C1I4I5_S1_R3TrCl50": tr_cs11_p2,
        "CS11_R3_OppWallSoft": tr_r3_oppsoft,
        "CS11_R3_OppWallVeto": tr_r3_oppveto,
        "CS11_R3_I5ChopDelev": tr_r3_i5chop,
        "CS11_R3_GivebackTrail": tr_r3_giveback,
        "CS11_P3_Unified_C1I4I5_S1_R3OppSoft": tr_cs11_p3,
        "CS11_P4_Unified_C1I4I5_S1_R3AllDef": tr_cs11_p4,
    }

    forensics_bundle: dict[str, Any] = {}
    plateau_rows: list[dict[str, Any]] = []
    if include_forensics_and_plateau:
        epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
        block_bounds = []
        for b_id, s_str, e_str in WF_DEV_BLOCKS:
            s_ts = pd.Timestamp(f"{s_str} 00:00:00+00:00")
            e_ts = pd.Timestamp(f"{e_str} 23:59:59+00:00") + pd.Timedelta(seconds=1)
            block_bounds.append({
                "id": b_id, "start": s_str, "end": e_str,
                "s_sec": int((s_ts - epoch).total_seconds()),
                "e_sec": int((e_ts - epoch).total_seconds()),
            })

        # Track 1 forensics across key CS10_P3 & CS10 sleeves
        tr_r3_i4_brake, _ = sim_4h_sleeve_cs11(
            base_ctx,
            entry_veto_fn=lambda h1i, h4e, d: veto_sf_cont(h1i, h4e, d) or float(z_i4_rev[h4e]) > 0.75,
        )
        tr_s1_i4_trail = exp192.sim_s1_with_i4_trail(df_1d, base_ctx, z_i4_exh, k_base=4.5, k_tight=3.0)

        enr_c1 = enrich_trades_forensics(tr_c1_i4_delev, "1d", df_1d, base_ctx, sf_ctx, ideal_sig, wall_sig, block_bounds)
        enr_s1 = enrich_trades_forensics(tr_s1, "1d", df_1d, base_ctx, sf_ctx, ideal_sig, wall_sig, block_bounds)
        enr_r3_sf = enrich_trades_forensics(tr_r3_sfcont, "4h", df_1d, base_ctx, sf_ctx, ideal_sig, wall_sig, block_bounds)
        enr_r3_cl50 = enrich_trades_forensics(tr_r3_cliff50, "4h", df_1d, base_ctx, sf_ctx, ideal_sig, wall_sig, block_bounds)
        enr_r3_tr = enrich_trades_forensics(tr_r3_i4_trail, "4h", df_1d, base_ctx, sf_ctx, ideal_sig, wall_sig, block_bounds)

        forensics_bundle = {
            "sleeves": {
                "CS10_C1_I4_SoftDelev": summarize_failure_taxonomy(enr_c1),
                "CS3_S1_E3_PyrShield_Ch45": summarize_failure_taxonomy(enr_s1),
                "CS8_R3_SF_ContVeto": summarize_failure_taxonomy(enr_r3_sf),
                "CS10_R3_I3I4_Cliff50": summarize_failure_taxonomy(enr_r3_cl50),
                "CS10_R3_I4_TrailTight": summarize_failure_taxonomy(enr_r3_tr),
            },
            "enriched_samples": {
                "CS10_C1_I4_SoftDelev": enr_c1,
                "CS3_S1_E3_PyrShield_Ch45": enr_s1,
                "CS10_R3_I3I4_Cliff50": enr_r3_cl50,
            },
            "cs10_failed_controls": postmortem_cs10_failed_controls(
                enr_r3_sf, tr_r3_i4_brake, enr_s1, tr_s1_i4_trail, block_bounds,
            ),
        }

        # 4x4 Sensitivity Plateau: k_tight_trail x alpha_i5_c1 for CS11_P2
        b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())
        i_b2 = int(np.searchsorted(ts_1m_sec, b2_sec, side="left"))

        def _b26_stats(tr_l: list[dict[str, Any]]) -> dict[str, Any]:
            eq_g, mdd_full, _, _, _ = _build_1m_mtm_and_daily(tr_l, ts_1m_sec, c_1m, df_1d.index)
            s40_g = _summarize_subset(tr_l, use_60bps=False)
            cal_full = round(s40_g["tot"] / abs(mdd_full), 2) if mdd_full < 0.0 else 0.0
            sub = eq_g[i_b2:] - (eq_g[i_b2 - 1] if i_b2 > 0 else 0.0)
            tot_b26 = round(float(sub[-1]), 2) if len(sub) else 0.0
            pk = np.maximum.accumulate(np.concatenate([[0.0], sub]))[1:]
            mdd_b26 = round(float(np.min(np.concatenate([[0.0], sub - pk]))), 2) if len(sub) else 0.0
            cal_b26 = round(tot_b26 / abs(mdd_b26), 2) if mdd_b26 < 0.0 else 0.0
            return {
                "tot40": s40_g["tot"], "mdd": round(mdd_full, 2), "calmar": cal_full,
                "tot40_b26": tot_b26, "mdd_b26": mdd_b26, "calmar_b26": cal_b26,
            }

        k_grid = (3.0, 3.5, 4.0, 4.5)
        a5_grid = (0.0, 0.15, 0.20, 0.30)
        r3_cache = {
            kt: sim_4h_sleeve_cs11(base_ctx, entry_veto_fn=veto_cliff50, weight_fn=w_i3i4, k_chand_fn=make_k_trail(kt, None))[0]
            for kt in k_grid
        }
        c1_cache = {
            a5: exp192.sim_c1_with_sizing(
                tr_c1, ts_4h_close,
                lambda h4i, a5v=a5: float(np.clip((1.0 - 0.25 * max(0.0, float(z_i4_haz[h4i]))) * (1.0 + a5v * float(z_i5_eff[h4i])), 0.45, 1.25)),
            )
            for a5 in a5_grid
        }
        for kt in k_grid:
            for a5 in a5_grid:
                tr_g = exp181._combine_weighted_sleeves([("C1", c1_cache[a5], 0.40), ("S1", tr_s1, 0.35), ("R3", r3_cache[kt], 0.25)])
                st = _b26_stats(tr_g)
                plateau_rows.append({
                    "k_tight_trail": kt, "alpha_i5_c1": a5,
                    "p2_calmar": st["calmar"], "p2_b26_calmar": st["calmar_b26"],
                    "p2_mdd": st["mdd"], "p2_tot40": st["tot40"], "p2_b26_tot40": st["tot40_b26"],
                })

    return res, base_ctx, sf_ctx, ideal_sig, wall_sig, forensics_bundle, plateau_rows, df_1d


# ==============================================================================
# SECTION 4: INVARIANT AUDITS (CAUSALITY + DUAL SYMMETRY)
# ==============================================================================

def run_cs11_invariant_audits(df_1h: pd.DataFrame, df_1m: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.time()
    base_res, base_ctx, base_sf, base_sig, base_wall, forensics_bundle, plateau_rows, df_1d = run_cs11_suite(
        df_1h, df_1m, include_forensics_and_plateau=True
    )

    t_cut_ts = pd.Timestamp("2024-06-01 00:00:00+00:00")
    t_cut_sec = int((t_cut_ts - pd.Timestamp("1970-01-01 00:00:00+00:00")).total_seconds())
    pre_1h = np.asarray(base_sf["ts_1h_open"] < t_cut_sec)

    df_1h_p = df_1h.copy()
    df_1h_p.loc[df_1h_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    df_1m_p = df_1m.copy()
    df_1m_p.loc[df_1m_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    pert_res, _, _, _, pert_wall, _, _, _ = run_cs11_suite(df_1h_p, df_1m_p, include_forensics_and_plateau=False)

    wall_caus = max(
        float(np.nanmax(np.abs(base_wall["opp_wall_long"][pre_1h] - pert_wall["opp_wall_long"][pre_1h]))),
        float(np.nanmax(np.abs(base_wall["opp_wall_short"][pre_1h] - pert_wall["opp_wall_short"][pre_1h]))),
    )
    assert wall_caus == 0.0, f"Opposing wall causality leak: {wall_caus}"

    max_strat_caus = 0.0
    for name in base_res:
        pre_a = [t for t in base_res[name] if t["exit_sec"] < t_cut_sec]
        pre_b = [t for t in pert_res[name] if t["exit_sec"] < t_cut_sec]
        assert len(pre_a) == len(pre_b), f"Causality trade count mismatch on {name}: {len(pre_a)} vs {len(pre_b)}"
        for ta, tb in zip(pre_a, pre_b):
            assert ta["t0_sec"] == tb["t0_sec"] and ta["entry_sec"] == tb["entry_sec"] and ta["exit_sec"] == tb["exit_sec"]
            assert ta["side"] == tb["side"]
            diff = max(abs(ta["net_ret_40"] - tb["net_ret_40"]), abs(ta["weight"] - tb["weight"]), abs(ta["p_ent"] - tb["p_ent"]))
            max_strat_caus = max(max_strat_caus, diff)
            assert diff == 0.0, f"Strategy causality leak on {name}: {diff}"

    p0 = float(df_1h["close"].iloc[0])
    df_1h_inv = invert_ohlc_log_dual(df_1h, p0=p0)
    df_1m_inv = invert_ohlc_log_dual(df_1m, p0=p0)
    inv_res, _, _, _, inv_wall, _, _, _ = run_cs11_suite(df_1h_inv, df_1m_inv, include_forensics_and_plateau=False)

    wall_sym_err = max(
        float(np.nanmax(np.abs(base_wall["opp_wall_long"] - inv_wall["opp_wall_short"]))),
        float(np.nanmax(np.abs(base_wall["opp_wall_short"] - inv_wall["opp_wall_long"]))),
    )
    assert wall_sym_err < 1e-10, f"Opposing wall dual-symmetry fail: {wall_sym_err}"

    audit_strats = [k for k in base_res if k.startswith("CS11_") or k == "CS10_P3_Unified_C1I4_S1_R3Cliff50"]
    strat_sym: dict[str, Any] = {}
    for name in audit_strats:
        ta_list = base_res[name]
        tb_list = inv_res[name]
        assert len(ta_list) == len(tb_list), f"DualSym trade count mismatch on {name}: {len(ta_list)} vs {len(tb_list)}"
        max_w_diff = 0.0
        for ta, tb in zip(ta_list, tb_list):
            assert ta["t0_sec"] == tb["t0_sec"] and ta["entry_sec"] == tb["entry_sec"] and ta["exit_sec"] == tb["exit_sec"]
            assert ta["side"] != tb["side"]
            dw = abs(ta["weight"] - tb["weight"])
            max_w_diff = max(max_w_diff, dw)
            assert dw < 1e-10, f"DualSym weight mismatch on {name}: {dw}"
        strat_sym[name] = {"n": len(ta_list), "max_weight_diff": float(round(max_w_diff, 14)), "exact_flip": True}

    print(f"  [PASS] CS-11 Causality (14/14 strategies + opp_wall < 2024-06-01): max_diff = {max(wall_caus, max_strat_caus):.2e}")
    print(f"  [PASS] CS-11 Dual Log-Symmetry ({len(audit_strats)}/{len(audit_strats)} exact flip, wall_sym_err={wall_sym_err:.2e}) in {time.time()-t0:.1f}s")

    audit = {
        "opp_wall_causality_max_diff": float(wall_caus),
        "strategy_causality_max_diff": float(max_strat_caus),
        "opp_wall_dual_sym_err": float(wall_sym_err),
        "strategy_dual_symmetry": strat_sym,
    }
    return audit, {
        "res": base_res, "ctx": base_ctx, "sf_ctx": base_sf,
        "ideal_sig": base_sig, "wall_sig": base_wall,
        "forensics": forensics_bundle, "plateau": plateau_rows, "df_1d": df_1d,
    }


# ==============================================================================
# SECTION 5: PLOTTING (3 PUBLICATION FIGURES)
# ==============================================================================

def _plot_cs11_figures(
    df_1h: pd.DataFrame,
    ts_1m_sec: np.ndarray,
    all_eq_1m: dict[str, np.ndarray],
    raw_metrics: dict[str, Any],
    forensics: dict[str, Any],
    plateau_rows: list[dict[str, Any]],
) -> None:
    arch_colors = {
        "F_I4_ProfitGiveback": "#ff7f0e",
        "F_I2_NoiseShakeout": "#9467bd",
        "F_I3_MacroWall": "#d62728",
        "F_I4_LateExhaust": "#e377c2",
        "F_I5_ChopFriction": "#8c564b",
        "F_I1_PureFakeout": "#7f7f7f",
    }
    arch_short = {
        "F_I4_ProfitGiveback": "I4 Giveback\n(MFE>=2ATR)",
        "F_I2_NoiseShakeout": "I2 Shakeout\n(Post7d>=3ATR)",
        "F_I3_MacroWall": "I3 MacroWall\n(OppWall>=0.25)",
        "F_I4_LateExhaust": "I4 Exhaust\n(zI4>0.5)",
        "F_I5_ChopFriction": "I5 Chop/Fee\n(Eff<0.22)",
        "F_I1_PureFakeout": "I1 Fakeout\n(Pure Noise)",
    }

    # --- Fig 1: 5-Axis Failure Taxonomy Anatomy (2x2) ---
    fig1 = plt.figure(figsize=(21, 13.0), dpi=150)
    gs1 = gridspec.GridSpec(2, 2, figure=fig1, hspace=0.38, wspace=0.30)

    # 1A: Stacked Loss Share % across audited sleeves
    ax1a = fig1.add_subplot(gs1[0, 0])
    sl_keys = [
        ("1D C1_I4\nSoftDelev", "CS10_C1_I4_SoftDelev"),
        ("1D S1\nPyrShield", "CS3_S1_E3_PyrShield_Ch45"),
        ("4H R3\nSF_Cont", "CS8_R3_SF_ContVeto"),
        ("4H R3\nCliff50", "CS10_R3_I3I4_Cliff50"),
        ("4H R3\nTrailTight", "CS10_R3_I4_TrailTight"),
    ]
    x_sl = np.arange(len(sl_keys))
    bottom = np.zeros(len(sl_keys))
    for arch in FAILURE_ARCHETYPES:
        vals = np.array([forensics["sleeves"][k]["archetypes"][arch]["loss_share_pct"] for _, k in sl_keys])
        ax1a.bar(x_sl, vals, bottom=bottom, width=0.55, color=arch_colors[arch], label=arch_short[arch].replace("\n", " "))
        for i, v in enumerate(vals):
            if v >= 9.0:
                ax1a.text(x_sl[i], bottom[i] + v * 0.5, f"{v:.0f}%", ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
        bottom += vals
    ax1a.set_xticks(x_sl)
    ax1a.set_xticklabels([f"{lb}\n(Loss={forensics['sleeves'][k]['total_loss_pct']:+.1f}%, N={forensics['sleeves'][k]['n_losers']})" for lb, k in sl_keys], fontsize=7.8)
    ax1a.set_ylim(0, 108)
    ax1a.set_ylabel("Share of Total Gross-Loss (%)")
    ax1a.set_title("A. 5-Axis Failure Archetype Share of Total Loss by Sleeve", fontweight="bold", pad=46)
    ax1a.legend(loc="upper center", bbox_to_anchor=(0.5, 1.155), ncol=3, fontsize=7.6, frameon=True)
    ax1a.grid(axis="y", alpha=0.25)

    # 1B: Block-by-Block Loser Counts & Net P&L for CS10_R3_I3I4_Cliff50
    ax1b = fig1.add_subplot(gs1[0, 1])
    blk_ids = [b[0] for b in WF_DEV_BLOCKS]
    blk_short = ["B1\nBull", "B2\nBear", "B3\nRecETF", "B4\nChop", "B5\nLowVol", "B6\nShpBear"]
    xb = np.arange(len(blk_ids))
    r3cl = forensics["sleeves"]["CS10_R3_I3I4_Cliff50"]["by_block"]
    b_bot = np.zeros(len(blk_ids))
    for arch in FAILURE_ARCHETYPES:
        cnts = np.array([r3cl[b]["archetypes"][arch] for b in blk_ids], dtype=float)
        ax1b.bar(xb, cnts, bottom=b_bot, width=0.52, color=arch_colors[arch], label=arch)
        b_bot += cnts
    for i, b in enumerate(blk_ids):
        ax1b.text(xb[i], b_bot[i] + 0.8, f"L={int(b_bot[i])}/{r3cl[b]['n_trades']}\nNet:{r3cl[b]['net_40_pct']:+.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax1b.set_xticks(xb)
    ax1b.set_xticklabels(blk_short, fontsize=8.5)
    ax1b.set_ylim(0, max(b_bot) + 7.5)
    ax1b.set_ylabel("Losing Trade Count")
    ax1b.set_title("B. CS10_R3_Cliff50 Block Failure Regimes (Why B4/B6 Bleed)", fontweight="bold")
    ax1b.grid(axis="y", alpha=0.25)

    # 1C: Causal Entry Feature Comparison (Winners vs Failure Archetypes on CS10_R3_Cliff50)
    ax1c = fig1.add_subplot(gs1[1, 0])
    f_cols = ["opp_wall_dir", "z_i3_hold", "z_i4_rev", "z_i4_exhaust", "z_i5_eff", "sf_cliff_density"]
    f_lbls = ["OppWall\n(1H 55..1597)", "z_I3\nHold", "z_I4\nRevNear", "z_I4\nExhaust", "z_I5\nEff", "SF Cliff\nDensity"]
    grp_names = ["Winner", "F_I4_ProfitGiveback", "F_I2_NoiseShakeout", "F_I3_MacroWall", "F_I4_LateExhaust", "F_I5_ChopFriction", "F_I1_PureFakeout"]
    mat_c = np.zeros((len(grp_names), len(f_cols)))
    w_means = r3cl_full = forensics["sleeves"]["CS10_R3_I3I4_Cliff50"]
    for j, fc in enumerate(f_cols):
        mat_c[0, j] = r3cl_full["winner_feature_means"][fc]
    map_arch_mean = {"opp_wall_dir": "mean_opp_wall", "z_i3_hold": "mean_z_i3_hold", "z_i4_rev": "mean_z_i4_rev", "z_i4_exhaust": "mean_z_i4_exhaust", "z_i5_eff": "mean_z_i5_eff", "sf_cliff_density": "mean_sf_cliff"}
    for i, a in enumerate(grp_names[1:], start=1):
        for j, fc in enumerate(f_cols):
            mat_c[i, j] = r3cl_full["archetypes"][a][map_arch_mean[fc]]
    im_c = ax1c.imshow(mat_c, cmap="coolwarm", aspect="auto", vmin=-0.5, vmax=0.7)
    ax1c.grid(False)
    ax1c.set_xticks(range(len(f_cols)))
    ax1c.set_xticklabels(f_lbls, fontsize=8.0)
    ax1c.set_yticks(range(len(grp_names)))
    ax1c.set_yticklabels(["Winner (Ref)"] + [a.replace("F_", "") for a in grp_names[1:]], fontsize=8.2)
    for i in range(len(grp_names)):
        for j in range(len(f_cols)):
            v_ij = mat_c[i, j]
            t_col = "white" if (v_ij < -0.35 or v_ij > 0.45) else "black"
            ax1c.text(j, i, f"{v_ij:+.2f}", ha="center", va="center", fontsize=8.0, fontweight="bold", color=t_col)
    fig1.colorbar(im_c, ax=ax1c, shrink=0.82, pad=0.02, label="Mean Causal Value at Entry")
    ax1c.set_title("C. Causal Entry Signatures: Winners vs Each Failure Archetype (4H Cliff50)", fontweight="bold")

    # 1D: CS-10 Failed Control Post-Mortem (R3_I4_Brake 7 vetoes & S1_I4_TrailTight B5)
    ax1d = fig1.add_subplot(gs1[1, 1])
    pm = forensics["cs10_failed_controls"]
    vetoes = pm["r3_i4_brake_vetoed_trades"]
    xv = np.arange(len(vetoes))
    v_rets = [v["net_ret_40_pct"] for v in vetoes]
    v_cols = ["#2ca02c" if r > 0 else "#d62728" for r in v_rets]
    ax1d.bar(xv, v_rets, width=0.55, color=v_cols, edgecolor="black", lw=0.6)
    ax1d.axhline(0.0, color="black", lw=0.8)
    for i, v in enumerate(vetoes):
        y_off = v_rets[i] + (0.6 if v_rets[i] >= 0 else -1.1)
        ax1d.text(xv[i], y_off, f"{v_rets[i]:+.1f}%\n({v['block'][:2]},{v['side'][0].upper()})", ha="center", va="center", fontsize=7.2)
    s1c = pm["s1_i4_trail_b5_comparison"]
    box_txt = (
        f"R3_I4_Brake Veto Net Lost: {pm['r3_i4_brake_veto_summary']['vetoed_net_sum_pct']:+.2f}% "
        f"({pm['r3_i4_brake_veto_summary']['n_vetoed_winners']}/{pm['r3_i4_brake_veto_summary']['n_vetoed']} wins)\n"
        f"S1 B5: CS3_S1={s1c['cs3_s1_b5_net_pct']:+.2f}% (N={s1c['cs3_s1_b5_n']}) vs "
        f"S1_I4_Trail={s1c['cs10_s1_trail_b5_net_pct']:+.2f}% (N={s1c['cs10_s1_trail_b5_n']})"
    )
    ax1d.text(0.03, 0.96, box_txt, transform=ax1d.transAxes, va="top", ha="left", fontsize=8.0,
              bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff8dc", alpha=0.9))
    ax1d.set_xticks(xv)
    ax1d.set_xticklabels([v["entry_utc"][:10] for v in vetoes], rotation=22, ha="right", fontsize=7.5)
    ax1d.set_ylim(min(v_rets + [-5.0]) - 2.5, max(v_rets + [5.0]) + 4.0)
    ax1d.set_ylabel("Missed Net Return (%) at 40 bps")
    ax1d.set_title("D. CS-10 Failed Controls Post-Mortem: R3_I4_Brake Vetoes & S1_I4_Trail B5", fontweight="bold")
    ax1d.grid(axis="y", alpha=0.25)

    fig1.savefig(PLOTS_DIR / "obs_cs11_failure_taxonomy_anatomy.png", bbox_inches="tight")
    plt.close(fig1)

    # --- Fig 2: 4 Representative Real BTCUSD Worst-Loss Anatomy Cases ---
    fig2, axes2 = plt.subplots(2, 2, figsize=(21, 12.0), dpi=150)
    fig2.subplots_adjust(hspace=0.34, wspace=0.22)
    pool = forensics["enriched_samples"]["CS10_R3_I3I4_Cliff50"] + forensics["enriched_samples"]["CS10_C1_I4_SoftDelev"]
    target_arches = ["F_I4_ProfitGiveback", "F_I3_MacroWall", "F_I2_NoiseShakeout", "F_I5_ChopFriction"]
    sma144 = df_1h["close"].rolling(144).mean()
    sma377 = df_1h["close"].rolling(377).mean()
    sma610 = df_1h["close"].rolling(610).mean()

    for ax, arch in zip(axes2.flat, target_arches):
        cands = [t for t in pool if t["archetype"] == arch]
        if not cands:
            cands = sorted([t for t in pool if t["net_ret_40"] < 0], key=lambda x: x["net_ret_40"])
        rep = min(cands, key=lambda x: float(x["net_ret_40"]))
        t_ent = pd.to_datetime(int(rep["entry_sec"]), unit="s", utc=True)
        t_ex = pd.to_datetime(int(rep["exit_sec"]), unit="s", utc=True)
        w0 = t_ent - pd.Timedelta(hours=72)
        w1 = max(t_ex + pd.Timedelta(hours=72), t_ent + pd.Timedelta(hours=168))
        sub = df_1h.loc[w0:w1]
        ax.plot(sub.index, sub["close"], color="#111111", lw=1.25, label="BTCUSD 1H Close")
        ax.plot(sub.index, sma144.loc[w0:w1], color="#1f77b4", lw=1.0, alpha=0.85, label="SMA144")
        ax.plot(sub.index, sma377.loc[w0:w1], color="#ff7f0e", lw=1.0, alpha=0.85, label="SMA377")
        ax.plot(sub.index, sma610.loc[w0:w1], color="#d62728", lw=1.1, ls="--", alpha=0.85, label="SMA610")
        ax.axvline(t_ent, color="#2ca02c", ls="--", lw=1.2)
        ax.axvline(t_ex, color="#d62728", ls=":", lw=1.2)
        ax.scatter([t_ent], [rep["p_ent"]], color="#2ca02c", s=70, zorder=5, label=f"Entry ({rep['side']})")
        ax.scatter([t_ex], [rep["p_ex"]], color="#d62728", s=70, marker="X", zorder=5, label=f"Exit ({rep['reason']})")
        info_txt = (
            f"Ret40: {rep['net_ret_40']*100:+.2f}% | Block: {rep['block'][:2]}\n"
            f"MFE: {rep['mfe_in_atr']:+.2f} ATR | Post7d: {rep['post7d_mfe_atr']:+.2f} ATR\n"
            f"OppWall: {rep['opp_wall_dir']:.2f} | zI4r: {rep['z_i4_rev']:+.2f} | Eff7d: {rep['realized_7d_eff']:.2f}"
        )
        ax.text(0.02, 0.97, info_txt, transform=ax.transAxes, va="top", ha="left", fontsize=7.8,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", alpha=0.92))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        ax.tick_params(axis="x", labelsize=7.5)
        ax.set_ylabel("Price ($)")
        ax.set_title(f"{arch} Case Study ({t_ent.strftime('%Y-%m-%d')})", fontweight="bold")
        ax.legend(loc="lower right", fontsize=7.2, ncol=2)
        ax.grid(alpha=0.25)

    fig2.savefig(PLOTS_DIR / "obs_cs11_worst_loss_case_studies.png", bbox_inches="tight")
    plt.close(fig2)

    # --- Fig 3: Synergy & Failure-Defense Frontier + 4x4 Plateau (2x2) ---
    dt_1m = pd.to_datetime(ts_1m_sec, unit="s", utc=True)
    sl = np.arange(0, len(dt_1m), 60)
    if sl[-1] != len(dt_1m) - 1:
        sl = np.append(sl, len(dt_1m) - 1)
    dt_ds = dt_1m[sl]

    fig3 = plt.figure(figsize=(21, 12.5), dpi=150)
    gs3 = gridspec.GridSpec(2, 2, figure=fig3, hspace=0.36, wspace=0.30)

    ax3a = fig3.add_subplot(gs3[0, 0])
    eq_cfg = [
        ("CS8_P1", "CS8_P1_Unified_C1_S1_SFR3Cont", "#7f7f7f", "--", 1.3),
        ("CS10_P3", "CS10_P3_Unified_C1I4_S1_R3Cliff50", "#1f77b4", "-", 1.7),
        ("CS11_P1 (+Trail)", "CS11_P1_Synergy_P3_Plus_TrailTight", "#2ca02c", "-", 1.8),
        ("CS11_P2 (+C1_I5)", "CS11_P2_Synergy_C1I4I5_S1_R3TrCl50", "#d62728", "-", 2.0),
        ("CS11_P3 (+OppSoft)", "CS11_P3_Unified_C1I4I5_S1_R3OppSoft", "#9467bd", "-.", 1.6),
    ]
    for lb, k, col, ls, lw in eq_cfg:
        rm = raw_metrics[k]
        ax3a.plot(dt_ds, all_eq_1m[k][sl], color=col, ls=ls, lw=lw, label=f"{lb} (Cal {rm['mtm_calmar']:.2f}, B26 {rm['b26_oos']['calmar']:.2f})")
    ax3a.axvline(pd.Timestamp("2022-01-01 00:00:00+00:00"), color="black", ls=":", lw=1.0, label="Post-Bubble B2..B6")
    ax3a.set_ylim(-42, 295)
    ax3a.set_ylabel("Cumulative 1m MTM Net (%)")
    ax3a.set_title("A. Cumulative Equity Frontier: CS8_P1 -> CS10_P3 -> CS11 Synergies", fontweight="bold")
    ax3a.legend(loc="upper left", fontsize=7.6)
    ax3a.grid(alpha=0.25)

    ax3b = fig3.add_subplot(gs3[0, 1])
    r3_cmp = [
        ("CS10_R3\nTrailTight", "CS10_R3_I4_TrailTight"),
        ("CS11_R3\nCl50+Trail", "CS11_R3_Cliff50_TrailTight"),
        ("CS11_R3\nOppSoft", "CS11_R3_OppWallSoft"),
        ("CS11_R3\nOppVeto", "CS11_R3_OppWallVeto"),
        ("CS11_R3\nI5Chop", "CS11_R3_I5ChopDelev"),
        ("CS11_R3\nGiveback", "CS11_R3_GivebackTrail"),
    ]
    x3b = np.arange(len(r3_cmp))
    ax3b.bar(x3b - 0.24, [raw_metrics[k]["full_40bps"]["tot"] for _, k in r3_cmp], width=0.24, color="#1f77b4", label="Full Tot40%")
    ax3b.bar(x3b, [raw_metrics[k]["full_60bps"]["tot"] for _, k in r3_cmp], width=0.24, color="#2ca02c", label="Full Tot60%")
    ax3b.bar(x3b + 0.24, [raw_metrics[k]["b26_oos"]["tot40"] for _, k in r3_cmp], width=0.24, color="#ff7f0e", label="B2..B6 OOS Tot40%")
    for i, (_, k) in enumerate(r3_cmp):
        cal_v = raw_metrics[k]["mtm_calmar"]
        top_v = max(raw_metrics[k]["full_40bps"]["tot"], raw_metrics[k]["full_60bps"]["tot"], 0.0)
        ax3b.text(x3b[i] - 0.24, top_v + 1.5, f"Cal\n{cal_v:.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax3b.axhline(0.0, color="black", lw=0.8)
    ax3b.set_xticks(x3b)
    ax3b.set_xticklabels([f"{lb}\n(N={raw_metrics[k]['full_40bps']['n']})" for lb, k in r3_cmp], fontsize=7.6)
    ax3b.set_ylim(-35, 72)
    ax3b.set_ylabel("Net Return (%)")
    ax3b.set_title("B. 4H Sleeve: Synergy & Causal Failure Defenses (40 vs 60 bps vs B2..B6)", fontweight="bold")
    ax3b.legend(loc="lower right", fontsize=7.8)
    ax3b.grid(alpha=0.25)

    ax3c = fig3.add_subplot(gs3[1, 0])
    p_cmp = [
        ("CS8_P1", "CS8_P1_Unified_C1_S1_SFR3Cont"),
        ("CS10_P3", "CS10_P3_Unified_C1I4_S1_R3Cliff50"),
        ("CS11_P1\n(+R3Tr)", "CS11_P1_Synergy_P3_Plus_TrailTight"),
        ("CS11_P2\n(+C1I5)", "CS11_P2_Synergy_C1I4I5_S1_R3TrCl50"),
        ("CS11_P3\n(+Opp)", "CS11_P3_Unified_C1I4I5_S1_R3OppSoft"),
        ("CS11_P4\n(AllDef)", "CS11_P4_Unified_C1I4I5_S1_R3AllDef"),
    ]
    x3c = np.arange(len(p_cmp))
    cf = [raw_metrics[k]["mtm_calmar"] for _, k in p_cmp]
    cb = [raw_metrics[k]["b26_oos"]["calmar"] for _, k in p_cmp]
    ax3c.bar(x3c - 0.18, cf, width=0.35, color="#1f77b4", label="Full 75M MTM Calmar")
    ax3c.bar(x3c + 0.18, cb, width=0.35, color="#ff7f0e", label="B2..B6 OOS Calmar")
    for i in range(len(p_cmp)):
        ax3c.text(x3c[i] - 0.18, cf[i] + 0.08, f"{cf[i]:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax3c.text(x3c[i] + 0.18, cb[i] + 0.08, f"{cb[i]:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax3c.set_xticks(x3c)
    ax3c.set_xticklabels([lb for lb, _ in p_cmp], fontsize=8.0)
    ax3c.set_ylim(0.0, max(cf) + 0.9)
    ax3c.set_ylabel("Calmar Ratio (1m MTM)")
    ax3c.set_title("C. Unified Portfolio Calmar Comparison (Full 75M vs B2..B6 OOS)", fontweight="bold")
    ax3c.legend(loc="upper right", fontsize=8.0)
    ax3c.grid(alpha=0.25)

    ax3d = fig3.add_subplot(gs3[1, 1])
    k_vals = sorted(set(r["k_tight_trail"] for r in plateau_rows))
    a_vals = sorted(set(r["alpha_i5_c1"] for r in plateau_rows))
    mat_p = np.zeros((len(k_vals), len(a_vals)))
    mat_b = np.zeros((len(k_vals), len(a_vals)))
    for r in plateau_rows:
        mat_p[k_vals.index(r["k_tight_trail"]), a_vals.index(r["alpha_i5_c1"])] = r["p2_calmar"]
        mat_b[k_vals.index(r["k_tight_trail"]), a_vals.index(r["alpha_i5_c1"])] = r["p2_b26_calmar"]
    im_p = ax3d.imshow(mat_p, cmap="YlGn", aspect="auto")
    ax3d.grid(False)
    ax3d.set_xticks(range(len(a_vals)))
    ax3d.set_xticklabels([f"a5={v:.2f}" for v in a_vals], fontsize=8.5)
    ax3d.set_yticks(range(len(k_vals)))
    ax3d.set_yticklabels([f"k_tr={v:.1f}" for v in k_vals], fontsize=8.5)
    for i in range(len(k_vals)):
        for j in range(len(a_vals)):
            t_col = "white" if mat_p[i, j] >= 4.70 else "black"
            ax3d.text(j, i, f"Cal {mat_p[i,j]:.2f}\nB26 {mat_b[i,j]:.2f}", ha="center", va="center", fontsize=8.2, fontweight="bold", color=t_col)
    fig3.colorbar(im_p, ax=ax3d, shrink=0.82, pad=0.02, label="Full 75M Calmar")
    ax3d.set_title("D. 4x4 Plateau (k_tight_trail x alpha_i5_c1 on CS11_P2)", fontweight="bold")

    fig3.savefig(PLOTS_DIR / "obs_cs11_synergy_and_defense_frontier.png", bbox_inches="tight")
    plt.close(fig3)


# ==============================================================================
# SECTION 6: MAIN ENTRYPOINT
# ==============================================================================

def main() -> None:
    t_all = time.time()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df_1h, df_1m = load_sealed_wf_universe()

    audit, bundle = run_cs11_invariant_audits(df_1h, df_1m)
    res = bundle["res"]
    ctx = bundle["ctx"]
    forensics = bundle["forensics"]
    plateau_rows = bundle["plateau"]
    df_1d = bundle["df_1d"]

    ts_1m_sec = ctx["ts_1m_sec"]
    c_1m = df_1m["close"].to_numpy(dtype=float)

    block_bounds = []
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    for b_id, s_str, e_str in WF_DEV_BLOCKS:
        s_ts = pd.Timestamp(f"{s_str} 00:00:00+00:00")
        e_ts = pd.Timestamp(f"{e_str} 23:59:59+00:00") + pd.Timedelta(seconds=1)
        sub_1d = df_1d.loc[s_str:e_str]
        bh_pct = (float(sub_1d["close"].iloc[-1]) - float(sub_1d["open"].iloc[0])) / float(sub_1d["open"].iloc[0]) * 100.0
        block_bounds.append({
            "id": b_id, "start": s_str, "end": e_str,
            "s_sec": int((s_ts - epoch).total_seconds()),
            "e_sec": int((e_ts - epoch).total_seconds()),
            "btc_bh_pct": round(bh_pct, 2),
        })

    i_b2_1m = int(np.searchsorted(ts_1m_sec, block_bounds[1]["s_sec"], side="left"))
    btc_full_bh = round((float(df_1d["close"].iloc[-1]) - float(df_1d["open"].iloc[0])) / float(df_1d["open"].iloc[0]) * 100.0, 2)
    purge_sec = int(WF_DEFAULT_PURGE_HOURS) * 3600

    all_eq_1m: dict[str, np.ndarray] = {}
    all_daily_rets: dict[str, pd.Series] = {}
    raw_metrics: dict[str, Any] = {}

    for name, tr_list in res.items():
        s40 = _summarize_subset(tr_list, use_60bps=False)
        s60 = _summarize_subset(tr_list, use_60bps=True)
        slg = _summarize_subset([t for t in tr_list if t["side"] == "long"], use_60bps=False)
        ssh = _summarize_subset([t for t in tr_list if t["side"] == "short"], use_60bps=False)

        eq_1m, mtm_mdd, peak_lev, term_mtm_adj, daily_r = _build_1m_mtm_and_daily(tr_list, ts_1m_sec, c_1m, df_1d.index)
        align_err = abs(term_mtm_adj - float(sum(float(t["net_ret_40"]) * 100.0 for t in tr_list)))
        assert align_err < 1e-4, f"1m MTM alignment error on {name}: {align_err}"
        mtm_calmar = round(s40["tot"] / abs(mtm_mdd), 2) if mtm_mdd < 0.0 else 0.0

        sub_b26 = eq_1m[i_b2_1m:] - (eq_1m[i_b2_1m - 1] if i_b2_1m > 0 else 0.0)
        tot_b26 = round(float(daily_r.loc["2022-01-01":].sum()), 2)
        pk_b26 = np.maximum.accumulate(np.concatenate([[0.0], sub_b26]))[1:]
        mdd_b26 = round(float(np.min(np.concatenate([[0.0], sub_b26 - pk_b26]))), 2) if len(sub_b26) else 0.0
        cal_b26 = round(tot_b26 / abs(mdd_b26), 2) if mdd_b26 < 0.0 else 0.0

        blocks_out = {}
        pos_blocks_purged = 0
        for blk in block_bounds:
            bid = blk["id"]
            sb_purged = [t for t in tr_list if t["entry_sec"] >= blk["s_sec"] + purge_sec and t["exit_sec"] <= blk["e_sec"]]
            mtm_blk_tot = round(float(daily_r.loc[blk["start"]:blk["end"]].sum()), 2)
            i0 = int(np.searchsorted(ts_1m_sec, blk["s_sec"], side="left"))
            i1 = int(np.searchsorted(ts_1m_sec, blk["e_sec"], side="left"))
            sub_eq = eq_1m[i0:i1] - (eq_1m[i0 - 1] if i0 > 0 else 0.0)
            pk_b = np.maximum.accumulate(np.concatenate([[0.0], sub_eq]))[1:]
            blk_mtm_mdd = round(float(np.min(np.concatenate([[0.0], sub_eq - pk_b]))), 2) if len(sub_eq) else 0.0
            sub_purg_40 = _summarize_subset(sb_purged, use_60bps=False)
            if sub_purg_40["tot"] > 0.0:
                pos_blocks_purged += 1
            blocks_out[bid] = {
                "mtm_tot_40": mtm_blk_tot, "mtm_mdd": blk_mtm_mdd,
                "purged_n": sub_purg_40["n"], "purged_pf": sub_purg_40["pf"], "purged_tot_40": sub_purg_40["tot"],
            }

        pos_b26_blks = sum(1 for blk in block_bounds[1:] if blocks_out[blk["id"]]["mtm_tot_40"] > 0.0)
        pval = _stationary_bootstrap_pvalue(daily_r.to_numpy(dtype=float))
        all_eq_1m[name] = eq_1m
        all_daily_rets[name] = daily_r
        raw_metrics[name] = {
            "mtm_mdd": round(float(mtm_mdd), 2), "mtm_calmar": mtm_calmar,
            "b26_oos": {"tot40": tot_b26, "mdd": mdd_b26, "calmar": cal_b26, "pos_blocks": pos_b26_blks},
            "full_40bps": s40, "full_60bps": s60, "long_40bps": slg, "short_40bps": ssh,
            "pos_blocks_purged": pos_blocks_purged, "bootstrap_p": pval,
            "align_err": float(align_err), "blocks": blocks_out,
        }

    # Drop raw per-trade samples from persisted metrics.json to keep JSON compact
    forensics_json = {
        "sleeves": forensics["sleeves"],
        "cs10_failed_controls": forensics["cs10_failed_controls"],
    }

    _plot_cs11_figures(df_1h, ts_1m_sec, all_eq_1m, raw_metrics, forensics, plateau_rows)

    print(f"\n=== CS-11 SCORECARD (Full 75M B1..B6 + Post-Bubble OOS B2..B6 | BTC B&H: {btc_full_bh:+.2f}%) ===")
    for nm, m in raw_metrics.items():
        s40, s60, b26, blks = m["full_40bps"], m["full_60bps"], m["b26_oos"], m["blocks"]
        print(
            f"  {nm:38s}: N={s40['n']:3d} WR={s40['wr']:4.1f}% PF={s40['pf']:4.2f} "
            f"Tot40={s40['tot']:+7.2f}% Tot60={s60['tot']:+7.2f}% 1mDD={m['mtm_mdd']:+7.2f}% Cal={m['mtm_calmar']:4.2f} | "
            f"B26={b26['tot40']:+7.2f}% B26DD={b26['mdd']:+7.2f}% B26Cal={b26['calmar']:5.2f} ({b26['pos_blocks']}/5) | "
            f"B4={blks['B4_PostHalving_ChopBull']['mtm_tot_40']:+6.2f}% B6={blks['B6_Sharp_Bear']['mtm_tot_40']:+6.2f}% p={m['bootstrap_p']:.4f}"
        )

    best_p = max(
        (nm for nm in raw_metrics if "_P" in nm),
        key=lambda nm: raw_metrics[nm]["mtm_calmar"],
    )
    bm = raw_metrics[best_p]
    metrics_out = {
        "issue": 194,
        "experiment_id": "CS-11",
        "concept_doc": "01_CONCEPTS/ideal-information-hierarchy.md (CONC-INF-001)",
        "spec": "SPEC-EVAL-001 v1.0.0",
        "universe": f"{WF_DEV_START}..{WF_DEV_END}",
        "holdout_sealed_after": HOLDOUT_START,
        "btc_full_bh_pct": btc_full_bh,
        "best_cs11_portfolio": best_p,
        "best_cs11_calmar": bm["mtm_calmar"],
        "best_cs11_b26_calmar": bm["b26_oos"]["calmar"],
        "total_trades": bm["full_40bps"]["n"],
        "friction_cost_applied": FEE_40,
        "gross_mean_return": round(float(bm["full_40bps"]["gross_tot"] / max(bm["full_40bps"]["n"], 1) / 100.0), 6),
        "net_mean_return": round(float(bm["full_40bps"]["tot"] / max(bm["full_40bps"]["n"], 1) / 100.0), 6),
        "win_rate": round(float(bm["full_40bps"]["wr"] / 100.0), 4),
        "profit_factor": bm["full_40bps"]["pf"],
        "max_drawdown": round(abs(bm["mtm_mdd"]) / 100.0, 4),
        "max_1m_mtm_align_err": max(m["align_err"] for m in raw_metrics.values()),
        "invariants": audit,
        "forensics": forensics_json,
        "plateau_4x4": plateau_rows,
        "strategies": raw_metrics,
        "runtime_sec": round(time.time() - t_all, 1),
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    print(f"\nCS-11 complete in {time.time() - t_all:.1f}s -> {EXP_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
