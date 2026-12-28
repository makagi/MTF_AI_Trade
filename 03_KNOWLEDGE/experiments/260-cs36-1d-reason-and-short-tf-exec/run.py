#!/usr/bin/env python3
"""CS-36 (Issue #260): 1D Entry Reason Decomposition (C1 vs S1) &
Shorter-TF (1H/1M) Conditional Execution Audit.

Final Holdout >= 2026-04-01 00:00Z STRICTLY SEALED.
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
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

EXP_DIR = Path(__file__).resolve().parent
PLOTS_DIR = EXP_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
REPO_ROOT = EXP_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import HOLDOUT_START, WF_DEV_BLOCKS
from src.mtf_bb_field import invert_ohlc_log_dual
from src.scale_relative import EXTENDED_CASCADE_LADDER, compute_scale_ladder_state
from src.zlema_sr_field import (
    ZLEMA_ULTRA_LADDER,
    compute_rw_price_deterministic_ladder,
    compute_zlema_log,
    compute_zlema_pair_ladder,
    compute_zlema_sr_ladder,
)

plt.rcParams.update({
    "font.family": ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 145,
    "font.size": 8.2,
})


def _install_exp_import_memo() -> None:
    orig = importlib.util.spec_from_file_location
    cache: dict[str, dict[str, Any]] = {}

    class _MemoLoader:
        def __init__(self, loader: Any, canon: str) -> None:
            self._loader = loader
            self._canon = canon

        def create_module(self, spec: Any) -> Any:
            return self._loader.create_module(spec) if hasattr(self._loader, "create_module") else None

        def exec_module(self, module: Any) -> None:
            if self._canon in cache:
                module.__dict__.update(cache[self._canon])
                return
            self._loader.exec_module(module)
            cache[self._canon] = dict(module.__dict__)

    def _wrapped(name: str, location: Any = None, *args: Any, **kwargs: Any):
        spec = orig(name, location, *args, **kwargs)
        if spec is not None and spec.loader is not None and location is not None:
            ls = str(location)
            if "03_KNOWLEDGE" in ls and ls.endswith(".py"):
                spec.loader = _MemoLoader(spec.loader, str(Path(ls).resolve()).lower())
        return spec

    importlib.util.spec_from_file_location = _wrapped  # type: ignore[assignment]


_install_exp_import_memo()


def _load_mod(name: str, rel_path: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp171 = _load_mod("exp171_cs36", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp196 = _load_mod("exp196_cs36", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
exp236 = _load_mod("exp236_cs36", "03_KNOWLEDGE/experiments/236-cs28-sitpyr-fast-s3-surgical-audit/run.py")
exp244 = _load_mod("exp244_cs36", "03_KNOWLEDGE/experiments/244-cs32-2branch-iterative-zlema-and-ignition-audit/run.py")
exp246 = _load_mod("exp246_cs36", "03_KNOWLEDGE/experiments/246-cs33-rw-price-filter-constrained-i2-cone-and-2d-bp-barrier/run.py")
exp248 = _load_mod("exp248_cs36", "03_KNOWLEDGE/experiments/248-cs34-in-trade-dynamic-exit-s2d-i2-cone/run.py")
exp250 = _load_mod("exp250_cs36", "03_KNOWLEDGE/experiments/250-cs35-vol-regime-role-switch-and-roundtrip-guard/run.py")

FEE_40 = float(exp196.FEE_40)
FEE_60 = float(exp196.FEE_60)


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    return obj


def _sub_sleeve(reason: str) -> str:
    rs = str(reason or "")
    if rs.startswith("R3:"):
        return "4H_R3"
    if rs.startswith("C1:") or "C1" in rs:
        return "1D_C1"
    if rs.startswith("S1:") or "S1" in rs:
        return "1D_S1"
    return "1D_Other"


def replay_1m_conditional_pullback_entry(
    trade: dict[str, Any],
    parent_id: int,
    atr21_1h: float,
    ts_1m_sec: np.ndarray,
    o_1m: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    *,
    pb_atr: float = 1.0,
    win_hours: int = 24,
    mode: str = "fallback",  # "fallback" | "skip" | "split50"
) -> list[dict[str, Any]]:
    """Strictly causal, exact log-dual-symmetric 1m pullback-limit entry replay."""
    ent_sec = int(trade["entry_sec"])
    ex_sec = int(trade["exit_sec"])
    d_val = 1 if trade["side"] == "long" else -1
    p_ent = float(trade["p_ent"])
    p_ex = float(trade["p_ex"])
    w_tot = float(trade["weight"])
    lp_ent = math.log(max(p_ent, 1e-12))

    if w_tot <= 0.0 or not (np.isfinite(atr21_1h) and atr21_1h > 1e-8) or ex_sec <= ent_sec + 60:
        return [{**trade, "parent_id": parent_id, "exit_tag": "orig"}]

    def _emit_leg(w: float, new_ent_sec: int, new_p_ent: float, tag: str) -> dict[str, Any]:
        raw_r = ((p_ex - new_p_ent) / new_p_ent) if d_val == 1 else ((new_p_ent - p_ex) / new_p_ent)
        return {
            **trade,
            "parent_id": parent_id,
            "entry_sec": int(new_ent_sec),
            "p_ent": float(new_p_ent),
            "weight": float(w),
            "gross_ret": float(raw_r),
            "net_ret_40": float(raw_r - FEE_40) * float(w),
            "net_ret_60": float(raw_r - FEE_60) * float(w),
            "exit_tag": tag,
        }

    end_wait = min(ex_sec, ent_sec + int(win_hours) * 3600)
    i0 = int(np.searchsorted(ts_1m_sec, ent_sec, side="left"))
    i1 = int(np.searchsorted(ts_1m_sec, end_wait, side="left"))
    lim_log = lp_ent - float(d_val) * float(pb_atr) * float(atr21_1h)

    fill_sec = -1
    fill_px = 0.0
    for m in range(i0, i1):
        if d_val == 1:
            if ll_1m[m] <= lim_log:
                fill_sec = int(ts_1m_sec[m]) + 60
                fill_px = min(float(o_1m[m]), math.exp(lim_log))
                break
        else:
            if lh_1m[m] >= lim_log:
                fill_sec = int(ts_1m_sec[m]) + 60
                fill_px = max(float(o_1m[m]), math.exp(lim_log))
                break

    # Ensure fill happens strictly before exit
    if fill_sec >= ex_sec:
        fill_sec = -1

    if mode == "split50":
        legs = [_emit_leg(0.5 * w_tot, ent_sec, p_ent, "split_imm")]
        if fill_sec > 0:
            legs.append(_emit_leg(0.5 * w_tot, fill_sec, fill_px, "split_lim"))
        return legs

    if fill_sec > 0:
        return [_emit_leg(w_tot, fill_sec, fill_px, "pb_lim")]

    if mode == "skip":
        return []

    # Fallback: enter at window expiry 1m open (only if strictly before exit)
    if i1 < len(ts_1m_sec) and int(ts_1m_sec[i1]) < ex_sec:
        return [_emit_leg(w_tot, int(ts_1m_sec[i1]), float(o_1m[i1]), "pb_fb")]
    return []


def replay_1m_early_window_stop(
    trade: dict[str, Any],
    parent_id: int,
    atr21_1h: float,
    ts_1m_sec: np.ndarray,
    o_1m: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    *,
    stop_atr: float = 2.5,
    active_hours: int = 48,
) -> list[dict[str, Any]]:
    """Strictly causal, exact log-dual-symmetric early-window 1m invalidation stop."""
    ent_sec = int(trade["entry_sec"])
    ex_sec = int(trade["exit_sec"])
    d_val = 1 if trade["side"] == "long" else -1
    p_ent = float(trade["p_ent"])
    w_tot = float(trade["weight"])
    lp_ent = math.log(max(p_ent, 1e-12))

    if w_tot <= 0.0 or not (np.isfinite(atr21_1h) and atr21_1h > 1e-8) or ex_sec <= ent_sec + 60:
        return [{**trade, "parent_id": parent_id, "exit_tag": "orig"}]

    end_w = min(ex_sec, ent_sec + int(active_hours) * 3600)
    i0 = int(np.searchsorted(ts_1m_sec, ent_sec, side="left"))
    i1 = int(np.searchsorted(ts_1m_sec, end_w, side="left"))
    stp_log = lp_ent - float(d_val) * float(stop_atr) * float(atr21_1h)

    for m in range(i0, i1):
        hit = (ll_1m[m] <= stp_log) if d_val == 1 else (lh_1m[m] >= stp_log)
        if hit:
            h_px = min(float(o_1m[m]), math.exp(stp_log)) if d_val == 1 else max(float(o_1m[m]), math.exp(stp_log))
            raw_r = ((h_px - p_ent) / p_ent) if d_val == 1 else ((p_ent - h_px) / p_ent)
            return [{
                **trade,
                "parent_id": parent_id,
                "exit_sec": int(ts_1m_sec[m]) + 60,
                "p_ex": float(h_px),
                "weight": w_tot,
                "gross_ret": float(raw_r),
                "net_ret_40": float(raw_r - FEE_40) * w_tot,
                "net_ret_60": float(raw_r - FEE_60) * w_tot,
                "exit_tag": "early_stp",
            }]
    return [{**trade, "parent_id": parent_id, "exit_tag": "orig"}]


def main() -> None:
    t0_all = time.time()
    print("[1/6] Loading strictly sealed BTCUSD Dev Universe (< 2026-04-01)...")
    df_1h, df_1m = exp171.load_sealed_wf_universe()
    assert str(df_1h.index.max()) < HOLDOUT_START
    assert str(df_1m.index.max()) < HOLDOUT_START

    ts_1h = pd.DatetimeIndex(df_1h.index)
    ts_1h_close = exp171.to_unix_sec(ts_1h) + 3600
    blk_id = exp246._block_ids(ts_1h)
    n_1h = len(df_1h)

    cs28 = exp236.run_cs28_core(df_1h, df_1m, include_full_analysis=False)
    sr_lad = cs28["ladder"]
    df_1d_core = cs28["df_1d"]
    base_ctx = cs28["base_ctx"]
    ts_1m_sec = base_ctx["ts_1m_sec"]
    o_1m, lh_1m, ll_1m = base_ctx["o_1m"], base_ctx["lh_1m"], base_ctx["ll_1m"]
    c_1m = df_1m["close"].to_numpy(dtype=float)
    i_b2_1m = int(np.searchsorted(ts_1m_sec, int(pd.Timestamp(WF_DEV_BLOCKS[1][1], tz="UTC").timestamp()), side="left"))

    tr_c3 = cs28["trades"]["CS28_C3_Plus_FastS3Damp"]
    tr_p0 = cs28["trades"]["CS28_P2_Pure0_Lap12_Plus_FastS3Damp"]

    solve_ks = (3, 4, 5, 6, 7, 8, 9)
    eval_ks = solve_ks[:-1]
    pair_ks = tuple(range(2, 13))
    H_max = 144

    print("[2/6] Building Pure-ZLEMA ladder, causal I2* & exact CS35_V4 / V6 / P0_V4 baselines...")
    z_lad = compute_zlema_sr_ladder(df_1h, ladder=ZLEMA_ULTRA_LADDER)
    z_pair = compute_zlema_pair_ladder(z_lad, pair_ks=pair_ks)
    enh_by_k = {k: exp244.compute_enhanced_bb_afs_stoch_k(k, z_lad, z_pair, sr_lad) for k in solve_ks}
    X_vol = {k: exp246.build_even_vol_features(k, z_lad, z_pair, sr_lad, enh_by_k[k]) for k in eval_ks}
    lc = z_lad["lc"]
    z8 = z_lad["scales"][8]["z"] if 8 in z_lad["scales"] else compute_zlema_log(lc, 8)
    z13 = z_lad["scales"][13]["z"]
    z21 = z_lad["scales"][21]["z"]
    v8 = np.diff(z8, prepend=np.nan)
    os144 = z_pair[7]["order_sign"].astype(float)
    z_fast_gap = z13 - z21
    sq144 = sr_lad["scales"][144]["sq_pct"]
    pos55 = sr_lad["scales"][55]["pos"]
    pos144 = sr_lad["scales"][144]["pos"]
    atr21_1h = sr_lad["scales"][21]["atr_s"]
    dist55 = z_lad["scales"][55]["dist"]
    pre24_atr = np.full(n_1h, np.nan, dtype=float)
    pre24_atr[24:] = (lc[24:] - lc[:-24]) / np.maximum(atr21_1h[24:], 1e-8)

    grid_ts = np.arange(2000, n_1h - H_max - 1, 12)
    n_g = len(grid_ts)
    blk_g = blk_id[grid_ts]
    purge_g = 12
    inn_05 = {k: np.full(n_g, np.nan) for k in eval_ks}
    sig_g = {k: z_lad["scales"][int(ZLEMA_ULTRA_LADDER[k])]["sigma"][grid_ts].astype(float) for k in eval_ks}
    for gi, t in enumerate(grid_ts):
        ti = int(t)
        det = compute_rw_price_deterministic_ladder(z_lad, z_pair, solve_ks, ti, horizon_max=H_max)
        for j, k in enumerate(eval_ks):
            S_k = int(ZLEMA_ULTRA_LADDER[k])
            zk = z_lad["scales"][S_k]["z"]
            sv = sig_g[k][gi]
            if np.isfinite(sv) and sv > 1e-8 and np.isfinite(zk[ti]):
                h_p = min(H_max, max(4, int(round(0.5 * S_k))))
                inn_05[k][gi] = (float(zk[ti + h_p]) - float(det["Z_rwp"][j, h_p])) / sv

    vol_models_by_blk: dict[int, dict[int, tuple[StandardScaler, Ridge, float, float]]] = {}
    for b in range(2, 7):
        te_g = np.flatnonzero(blk_g == b)
        if len(te_g) == 0:
            continue
        tr_end_g = int(te_g[0]) - 1 - purge_g
        if tr_end_g < 100:
            continue
        tr_sl = np.arange(0, tr_end_g + 1)
        vol_models_by_blk[b] = {}
        for k in eval_ks:
            Xv = X_vol[k][grid_ts]
            ok_v = np.all(np.isfinite(Xv), axis=1)
            ye = np.abs(inn_05[k])
            m_tr = tr_sl[ok_v[tr_sl] & np.isfinite(ye[tr_sl])]
            if len(m_tr) < 120:
                continue
            sc_v = StandardScaler()
            Xv_tr = sc_v.fit_transform(Xv[m_tr])
            reg_v = Ridge(alpha=500.0).fit(Xv_tr, np.log(ye[m_tr] + 0.05))
            raw_tr = np.exp(np.clip(reg_v.predict(Xv_tr), -3.0, 2.0))
            vol_models_by_blk[b][k] = (
                sc_v, reg_v,
                float(np.quantile(ye[m_tr] / np.maximum(raw_tr, 1e-4), 0.80)),
                float(np.quantile(ye[m_tr], 0.80)),
            )

    det_cache: dict[int, dict[str, Any]] = {}

    def _get_det(ti: int) -> dict[str, Any]:
        if ti not in det_cache:
            det_cache[ti] = compute_rw_price_deterministic_ladder(z_lad, z_pair, solve_ks, ti, horizon_max=H_max)
        return det_cache[ti]

    def _prep_v4(tr_list: list[dict[str, Any]], use_i2: bool):
        out_tr: list[dict[str, Any]] = []
        meta: dict[int, dict[str, Any]] = {}
        snaps: dict[int, list[dict[str, Any]]] = {}
        # Detect same-day dual C1+S1 fires
        d1_dates_by_slv: dict[tuple[str, int], set[str]] = {}
        for t in tr_list:
            slv = _sub_sleeve(str(t.get("reason", "")))
            if slv in ("1D_C1", "1D_S1"):
                d_s = pd.Timestamp(int(t["entry_sec"]), unit="s", tz="UTC").strftime("%Y-%m-%d")
                sd = 1 if t["side"] == "long" else -1
                d1_dates_by_slv.setdefault((d_s, sd), set()).add(slv)

        for pid, t in enumerate(tr_list):
            es, ex_s = int(t["entry_sec"]), int(t["exit_sec"])
            ii_en = int(np.searchsorted(ts_1h_close, es, side="right")) - 1
            d_val = 1 if t["side"] == "long" else -1
            slv = _sub_sleeve(str(t.get("reason", "")))
            k_slv = 5 if slv == "4H_R3" else 7
            S_k = int(ZLEMA_ULTRA_LADDER[k_slv])
            b_en = int(blk_id[ii_en]) if ii_en >= 0 else 1

            f6 = 1.0
            i2 = 1.0
            if ii_en >= 0:
                zib = float(d_val * enh_by_k[k_slv]["enh_z_in_bb_raw"][ii_en])
                ssl = float(d_val * enh_by_k[k_slv]["enh_stoch_slope_raw"][ii_en])
                if np.isfinite(zib) and zib > 0.50 and np.isfinite(ssl) and ssl < 0.0:
                    f6 = 0.65
            if use_i2 and ii_en >= 400 and int(z_pair[k_slv]["order_sign"][ii_en]) != 0 and b_en >= 2 and b_en in vol_models_by_blk and k_slv in vol_models_by_blk[b_en]:
                xv = X_vol[k_slv][ii_en]
                if np.all(np.isfinite(xv)):
                    sc_v, reg_v, cal_q80, base_q80 = vol_models_by_blk[b_en][k_slv]
                    rat = (float(np.exp(np.clip(reg_v.predict(sc_v.transform(xv[None, :]))[0], -3.0, 2.0))) * cal_q80) / max(base_q80, 1e-6)
                    if rat > 0.1:
                        i2 = float(np.clip(1.0 / rat, 0.75, 1.25))

            v4 = exp250.compute_entry_role_mult(
                d_val,
                float(sq144[ii_en]) if ii_en >= 0 else float("nan"),
                float(v8[ii_en]) if ii_en >= 0 else float("nan"),
                float(os144[ii_en]) if ii_en >= 0 else float("nan"),
            )
            w_n = float(t["weight"]) * f6 * i2 * v4
            rr = float(t["gross_ret"])
            tr_n = {**t, "parent_id": pid, "weight": w_n, "net_ret_40": float(rr - FEE_40) * w_n, "net_ret_60": float(rr - FEE_60) * w_n, "exit_tag": "orig"}
            out_tr.append(tr_n)

            m0 = int(np.searchsorted(ts_1m_sec, es, side="left"))
            m1 = int(np.searchsorted(ts_1m_sec, ex_s, side="left"))
            lpe = math.log(max(float(t["p_ent"]), 1e-12))
            if m1 > m0:
                mfe = (math.exp(float(np.max(lh_1m[m0:m1]) - lpe)) - 1.0) if d_val == 1 else (math.exp(float(lpe - np.min(ll_1m[m0:m1]))) - 1.0)
            else:
                mfe = max(0.0, rr)

            d_s = pd.Timestamp(es, unit="s", tz="UTC").strftime("%Y-%m-%d")
            dual_fire = (len(d1_dates_by_slv.get((d_s, d_val), set())) >= 2) if slv in ("1D_C1", "1D_S1") else False

            meta[pid] = {
                "sleeve": slv,
                "dual_fire": dual_fire,
                "blk": b_en,
                "d_val": d_val,
                "entry_date": d_s,
                "h1_pos55": float(d_val * pos55[ii_en]) if ii_en >= 0 else float("nan"),
                "h1_pos144": float(d_val * pos144[ii_en]) if ii_en >= 0 else float("nan"),
                "h1_pre24_atr": float(d_val * pre24_atr[ii_en]) if ii_en >= 24 else float("nan"),
                "h1_dist55": float(d_val * dist55[ii_en]) if ii_en >= 0 else float("nan"),
                "h1_sq144": float(sq144[ii_en]) if ii_en >= 0 else float("nan"),
                "atr21_1h": float(atr21_1h[ii_en]) if ii_en >= 0 else float("nan"),
                "net40_pct": float(tr_n["net_ret_40"] * 100.0),
                "mfe_pct": float(max(0.0, mfe * 100.0)),
                "outcome": "BIG_WIN" if tr_n["net_ret_40"] * 100.0 >= 2.0 else ("LOW_WIN" if tr_n["net_ret_40"] > 0.0 else ("GIVEBACK" if mfe * 100.0 >= 5.0 else "LOSS")),
            }

            i_s = int(np.searchsorted(ts_1h_close, es, side="left"))
            i_e = int(np.searchsorted(ts_1h_close, ex_s, side="left"))
            j_slv = solve_ks.index(k_slv)
            zk_sig = z_lad["scales"][S_k]["sigma"]
            sl_list = []
            for h in range(i_s, i_e):
                sv = float(zk_sig[h])
                if not (np.isfinite(sv) and sv > 1e-8):
                    continue
                rw_dir = float("nan")
                if h >= 400:
                    dh = _get_det(h)
                    rw_dir = float(d_val * int(z_pair[k_slv]["order_sign"][h])) * float(dh["rw_parent_room"][j_slv])
                sl_list.append({
                    "h_idx": h, "h_close_sec": int(ts_1h_close[h]), "sigma_k": sv, "lc_h": float(lc[h]),
                    "sq144": float(sq144[h]), "rw_room_dir": rw_dir, "z_fast_dir": float(d_val) * float(z_fast_gap[h]),
                })
            snaps[pid] = sl_list

        return out_tr, meta, snaps

    tb_v4, meta_v4, snaps_v4 = _prep_v4(tr_c3, use_i2=True)
    tb_p0_v4, meta_p0, snaps_p0 = _prep_v4(tr_p0, use_i2=False)

    ev_v4 = exp248._eval_portfolio_1m_parent_safe(tb_v4, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    ev_p0_v4 = exp248._eval_portfolio_1m_parent_safe(tb_p0_v4, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    print(f"  Parity CS35_V4   : PF40={ev_v4['pf40']:.2f} Tot40={ev_v4['tot40']:+.2f}% 1mDD={ev_v4['mdd_1m']:.2f}% Cal={ev_v4['calmar']:.2f} B26Cal={ev_v4['b26_calmar']:.2f}")
    assert abs(ev_v4["pf40"] - 3.96) <= 0.02 and abs(ev_v4["tot40"] - 166.33) <= 0.15

    # CS35_V6 baseline (V1 + V3b on top of V4)
    legs_v6_base = []
    for t in tb_v4:
        pid = int(t["parent_id"])
        legs_v6_base.extend(exp250.replay_trade_1m_regime_exit(
            t, pid, snaps_v4[pid], ts_1m_sec, o_1m, lh_1m, ll_1m,
            use_rw_lock=True, rw_sq_thr=0.50, rw_unr_gate=1.5, rw_lock_frac=0.35,
            use_vrebound_lock=True, vr_mfe_gate=2.5, vr_retrace_frac=0.45, vr_lock_frac=0.50,
        ))
    ev_v6 = exp248._eval_portfolio_1m_parent_safe(legs_v6_base, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    print(f"  Parity CS35_V6   : PF40={ev_v6['pf40']:.2f} Tot40={ev_v6['tot40']:+.2f}% 1mDD={ev_v6['mdd_1m']:.2f}% Cal={ev_v6['calmar']:.2f} B26Cal={ev_v6['b26_calmar']:.2f}")
    print(f"  Parity P0_CS35_V4: PF40={ev_p0_v4['pf40']:.2f} Tot40={ev_p0_v4['tot40']:+.2f}% 1mDD={ev_p0_v4['mdd_1m']:.2f}% Cal={ev_p0_v4['calmar']:.2f} B26Cal={ev_p0_v4['b26_calmar']:.2f}")

    # ==========================================================================
    # [3/6] H1: 1D_C1 vs 1D_S1 Entry Reason & Pre-Entry 1H Feature Anatomy
    # ==========================================================================
    print("[3/6] Running H1 (1D_C1 vs 1D_S1 Decomposition & Disc vs Conf IC/SMD)...")
    d1_df = pd.DataFrame([m for m in meta_v4.values() if m["sleeve"] in ("1D_C1", "1D_S1")])
    h1_sub_summary: dict[str, Any] = {}
    for lbl, sub in (
        ("ALL_1D", d1_df),
        ("1D_C1_Donch", d1_df[d1_df["sleeve"] == "1D_C1"]),
        ("1D_S1_TSMOM", d1_df[d1_df["sleeve"] == "1D_S1"]),
        ("DualFire_C1+S1", d1_df[d1_df["dual_fire"]]),
        ("Solo_Fire", d1_df[~d1_df["dual_fire"]]),
    ):
        bkt_stats = {}
        for bk in ("BIG_WIN", "LOW_WIN", "GIVEBACK", "LOSS"):
            sb = sub[sub["outcome"] == bk]
            bkt_stats[bk] = {
                "n": int(len(sb)),
                "sum_net40_pct": round(float(sb["net40_pct"].sum()), 2),
                "mean_pos144": round(float(sb["h1_pos144"].mean()), 3) if len(sb) else None,
                "mean_pre24": round(float(sb["h1_pre24_atr"].mean()), 2) if len(sb) else None,
            }
        disc_s = sub[sub["blk"] <= 4]
        conf_s = sub[sub["blk"] >= 5]
        h1_sub_summary[lbl] = {
            "n": int(len(sub)),
            "sum_net40_pct": round(float(sub["net40_pct"].sum()), 2),
            "mean_net40_pct": round(float(sub["net40_pct"].mean()), 3) if len(sub) else 0.0,
            "wr_pct": round(100.0 * float((sub["net40_pct"] > 0).mean()), 1) if len(sub) else 0.0,
            "disc_sum_pct": round(float(disc_s["net40_pct"].sum()), 2),
            "conf_sum_pct": round(float(conf_s["net40_pct"].sum()), 2),
            "buckets": bkt_stats,
        }

    h1_ic_smd: list[dict[str, Any]] = []
    for sl_lbl, sub in (("ALL_1D", d1_df), ("1D_C1", d1_df[d1_df["sleeve"] == "1D_C1"]), ("1D_S1", d1_df[d1_df["sleeve"] == "1D_S1"])):
        for fk in ("h1_pos55", "h1_pos144", "h1_pre24_atr", "h1_dist55", "h1_sq144"):
            ok = np.isfinite(sub[fk].to_numpy(float))
            v = sub[fk].to_numpy(float)[ok]
            y = sub["net40_pct"].to_numpy(float)[ok]
            bl = sub["blk"].to_numpy(int)[ok]
            md = bl <= 4
            mc = bl >= 5
            yw = y > 0.0

            def _smd(m: np.ndarray) -> float | None:
                w, l = v[m & yw], v[m & (~yw)]
                if len(w) < 4 or len(l) < 4:
                    return None
                sd = math.sqrt(0.5 * (float(np.var(w)) + float(np.var(l))))
                return round((float(np.mean(w)) - float(np.mean(l))) / max(sd, 1e-8), 3)

            h1_ic_smd.append({
                "sleeve": sl_lbl, "feature": fk, "n": int(len(v)),
                "ic_all": round(float(spearmanr(v, y).statistic), 3) if len(v) >= 12 else None,
                "ic_disc": round(float(spearmanr(v[md], y[md]).statistic), 3) if int(md.sum()) >= 10 else None,
                "ic_conf": round(float(spearmanr(v[mc], y[mc]).statistic), 3) if int(mc.sum()) >= 8 else None,
                "smd_all": _smd(np.ones(len(v), bool)),
                "smd_disc": _smd(md),
                "smd_conf": _smd(mc),
            })

    # ==========================================================================
    # [4/6] H2: Shorter-TF (1H/1M) Conditional 1D Execution Variants
    # ==========================================================================
    print("[4/6] Running H2 (Shorter-TF Conditional 1D Execution Variants, exact 1m MTM)...")

    def _is_chased(m: dict[str, Any], pos_thr: float = 1.0, pre_thr: float = 3.0) -> bool:
        return bool(
            np.isfinite(m["h1_pos144"]) and m["h1_pos144"] >= pos_thr
            and np.isfinite(m["h1_pre24_atr"]) and m["h1_pre24_atr"] >= pre_thr
        )

    def _build_variant(
        tb: list[dict[str, Any]],
        meta: dict[int, dict[str, Any]],
        *,
        kind: str,
        target_sleeves: tuple[str, ...] = ("1D_C1", "1D_S1"),
        pos_thr: float = 1.0,
        pre_thr: float = 3.0,
        damp: float = 0.65,
        fresh_boost: float = 1.20,
        pb_atr: float = 1.0,
        win_hours: int = 24,
        stop_atr: float = 2.5,
        stop_hours: int = 48,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for t in tb:
            pid = int(t["parent_id"])
            m = meta[pid]
            if m["sleeve"] not in target_sleeves:
                out.append(t)
                continue
            chased = _is_chased(m, pos_thr=pos_thr, pre_thr=pre_thr)
            if kind == "chase_damp":
                mult = damp if chased else 1.0
                wn = float(t["weight"]) * mult
                rr = float(t["gross_ret"])
                out.append({**t, "weight": wn, "net_ret_40": float(rr - FEE_40) * wn, "net_ret_60": float(rr - FEE_60) * wn})
            elif kind == "fresh_boost_chase_damp":
                fresh = (np.isfinite(m["h1_pos144"]) and m["h1_pos144"] < 0.85 and np.isfinite(m["h1_pre24_atr"]) and m["h1_pre24_atr"] < 3.0)
                mult = fresh_boost if fresh else (damp if _is_chased(m, pos_thr=1.05, pre_thr=pre_thr) else 1.0)
                wn = float(t["weight"]) * mult
                rr = float(t["gross_ret"])
                out.append({**t, "weight": wn, "net_ret_40": float(rr - FEE_40) * wn, "net_ret_60": float(rr - FEE_60) * wn})
            elif kind in ("pb_fallback", "pb_skip", "pb_split50"):
                if not chased:
                    out.append(t)
                else:
                    md = "fallback" if kind == "pb_fallback" else ("skip" if kind == "pb_skip" else "split50")
                    out.extend(replay_1m_conditional_pullback_entry(
                        t, pid, m["atr21_1h"], ts_1m_sec, o_1m, lh_1m, ll_1m,
                        pb_atr=pb_atr, win_hours=win_hours, mode=md,
                    ))
            elif kind == "early_stop":
                if not chased:
                    out.append(t)
                else:
                    out.extend(replay_1m_early_window_stop(
                        t, pid, m["atr21_1h"], ts_1m_sec, o_1m, lh_1m, ll_1m,
                        stop_atr=stop_atr, active_hours=stop_hours,
                    ))
            else:
                out.append(t)
        return out

    variant_specs: list[tuple[str, dict[str, Any]]] = [
        ("CS36_D1_ChaseDamp", dict(kind="chase_damp", pos_thr=1.00, pre_thr=3.0, damp=0.65)),
        ("CS36_D1c_C1Only_ChaseDamp", dict(kind="chase_damp", target_sleeves=("1D_C1",), pos_thr=1.00, pre_thr=3.0, damp=0.65)),
        ("CS36_D1s_S1Only_ChaseDamp", dict(kind="chase_damp", target_sleeves=("1D_S1",), pos_thr=1.00, pre_thr=3.0, damp=0.65)),
        ("CS36_D2_FreshBoost_ChaseDamp", dict(kind="fresh_boost_chase_damp", fresh_boost=1.20, damp=0.70, pre_thr=3.0)),
        ("CS36_D3a_Cond1M_LimitOrFB24h", dict(kind="pb_fallback", pb_atr=1.0, win_hours=24)),
        ("CS36_D3b_Cond1M_LimitOrSkip24h", dict(kind="pb_skip", pb_atr=1.0, win_hours=24)),
        ("CS36_D4_Split50_50_1MPullback", dict(kind="pb_split50", pb_atr=1.0, win_hours=24)),
        ("CS36_D5_ChaseEarly48hStop", dict(kind="early_stop", stop_atr=2.5, stop_hours=48)),
        ("CS36_D5c_C1Only_Early48hStop", dict(kind="early_stop", target_sleeves=("1D_C1",), stop_atr=2.5, stop_hours=48)),
        ("CS36_D5s_S1Only_Early48hStop", dict(kind="early_stop", target_sleeves=("1D_S1",), stop_atr=2.5, stop_hours=48)),
    ]

    h2_res: dict[str, Any] = {"CS35_V4_Baseline": ev_v4, "CS35_V6_Baseline": ev_v6}
    v_legs: dict[str, list[dict[str, Any]]] = {}
    for vn, kw in variant_specs:
        lgs = _build_variant(tb_v4, meta_v4, **kw)
        rs = exp248._eval_portfolio_1m_parent_safe(lgs, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
        h2_res[vn] = rs
        v_legs[vn] = lgs
        print(f"  {vn:31s}: Legs={len(lgs):3d} PF={rs['pf40']:.2f} Tot={rs['tot40']:+.2f}% DD={rs['mdd_1m']:.2f}% Cal={rs['calmar']:.2f} B26Cal={rs['b26_calmar']:.2f} B4={rs['blocks_tot40']['B4']:+.2f}% Blk={rs['pos_blocks_of_6']}/6")

    # Pick best D variant (among D1, D2, D3a, D3b, D4, D5) by 6/6 + B26Cal + Full Calmar
    cand_keys = ("CS36_D1_ChaseDamp", "CS36_D2_FreshBoost_ChaseDamp", "CS36_D3a_Cond1M_LimitOrFB24h",
                 "CS36_D3b_Cond1M_LimitOrSkip24h", "CS36_D4_Split50_50_1MPullback", "CS36_D5_ChaseEarly48hStop")
    best_d_name = max(
        cand_keys,
        key=lambda k: (1 if h2_res[k]["pos_blocks_of_6"] == 6 else 0, h2_res[k]["b26_calmar"] + 0.5 * h2_res[k]["calmar"]),
    )
    best_kw = dict(variant_specs)[best_d_name]
    legs_d6_pre = _build_variant(legs_v6_base, meta_v4, **best_kw)
    ev_d6 = exp248._eval_portfolio_1m_parent_safe(legs_d6_pre, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    h2_res["CS36_D6_BestD_Plus_V6"] = ev_d6
    print(f"  Best D={best_d_name} -> D6(+V6): PF={ev_d6['pf40']:.2f} Tot={ev_d6['tot40']:+.2f}% DD={ev_d6['mdd_1m']:.2f}% Cal={ev_d6['calmar']:.2f} B26Cal={ev_d6['b26_calmar']:.2f} B4={ev_d6['blocks_tot40']['B4']:+.2f}% Blk={ev_d6['pos_blocks_of_6']}/6")

    # ==========================================================================
    # [5/6] H3: Strict Invariants, 4x4 Plateaus & Zero-32f P0_CS35_V4 Transfer
    # ==========================================================================
    print("[5/6] Running H3 (Causality 0.0, Log-Dual Symmetry, 4x4 Plateaus & Pure0 Transfer)...")
    t_inv = 25000
    t_sh = t_inv + 300
    df_s = df_1h.iloc[: t_sh + 120].copy()
    df_s.iloc[t_sh:, :] *= 1.45
    sr_s = compute_scale_ladder_state(df_s, ladder=EXTENDED_CASCADE_LADDER, sigma_mode="covariant")
    lc_s = np.log(df_s["close"].to_numpy(float))
    pre_s = (lc_s[t_inv] - lc_s[t_inv - 24]) / max(float(sr_s["scales"][21]["atr_s"][t_inv]), 1e-8)
    caus_err = max(
        abs(float(pos144[t_inv]) - float(sr_s["scales"][144]["pos"][t_inv])),
        abs(float(pre24_atr[t_inv]) - float(pre_s)),
    )

    p0_px = float(df_1h["close"].iloc[0])
    lp0 = math.log(p0_px)
    df_d = invert_ohlc_log_dual(df_1h.iloc[: t_sh + 120], p0=p0_px)
    sr_d = compute_scale_ladder_state(df_d, ladder=EXTENDED_CASCADE_LADDER, sigma_mode="covariant")
    lc_d = np.log(df_d["close"].to_numpy(float))
    pre_d = (lc_d[t_inv] - lc_d[t_inv - 24]) / max(float(sr_d["scales"][21]["atr_s"][t_inv]), 1e-8)
    dual_feat_err = max(
        abs(float(pos144[t_inv]) + float(sr_d["scales"][144]["pos"][t_inv])),
        abs(float(pre24_atr[t_inv]) + float(pre_d)),
    )

    # D5 trade-level diagnostics (chased count, stopped count, delta net40 by sleeve & block)
    d5_legs = v_legs["CS36_D5_ChaseEarly48hStop"]
    d5_chased_n = 0
    d5_stopped: list[dict[str, Any]] = []
    d5_delta_by_sleeve: dict[str, float] = {"1D_C1": 0.0, "1D_S1": 0.0}
    d5_delta_by_blk: dict[str, float] = {f"B{b}": 0.0 for b in range(1, 7)}
    d5_stopped_by_sleeve: dict[str, int] = {"1D_C1": 0, "1D_S1": 0}
    for tb_t, d5_t in zip(tb_v4, d5_legs):
        pid = int(tb_t["parent_id"])
        m = meta_v4[pid]
        if m["sleeve"] in ("1D_C1", "1D_S1") and _is_chased(m, pos_thr=1.00, pre_thr=3.0):
            d5_chased_n += 1
        if d5_t.get("exit_tag") == "early_stp":
            delta_pct = (float(d5_t["net_ret_40"]) - float(tb_t["net_ret_40"])) * 100.0
            d5_delta_by_sleeve[m["sleeve"]] = d5_delta_by_sleeve.get(m["sleeve"], 0.0) + delta_pct
            d5_delta_by_blk[f"B{m['blk']}"] = d5_delta_by_blk.get(f"B{m['blk']}", 0.0) + delta_pct
            d5_stopped_by_sleeve[m["sleeve"]] = d5_stopped_by_sleeve.get(m["sleeve"], 0) + 1
            d5_stopped.append({
                "entry_date": m["entry_date"],
                "sleeve": m["sleeve"],
                "side": str(tb_t["side"]),
                "blk": int(m["blk"]),
                "h1_pos144": round(float(m["h1_pos144"]), 3),
                "h1_pre24_atr": round(float(m["h1_pre24_atr"]), 2),
                "orig_net40_pct": round(float(tb_t["net_ret_40"]) * 100.0, 2),
                "d5_net40_pct": round(float(d5_t["net_ret_40"]) * 100.0, 2),
                "delta_pct": round(delta_pct, 2),
            })
    d5_diag = {
        "n_1d_chased": int(d5_chased_n),
        "n_stopped": int(len(d5_stopped)),
        "stopped_by_sleeve": d5_stopped_by_sleeve,
        "delta_net40_by_sleeve_pct": {k: round(v, 2) for k, v in d5_delta_by_sleeve.items()},
        "delta_net40_by_blk_pct": {k: round(v, 2) for k, v in d5_delta_by_blk.items()},
        "stopped_trades": d5_stopped,
    }
    print(f"  D5 diag: chased={d5_chased_n}, stopped={len(d5_stopped)} {d5_stopped_by_sleeve}, delta_sleeve={d5_diag['delta_net40_by_sleeve_pct']}, delta_blk={d5_diag['delta_net40_by_blk_pct']}")

    # 1m conditional pullback & early stop dual symmetry
    m_sl = (ts_1m_sec >= int(ts_1h_close[t_inv])) & (ts_1m_sec <= int(ts_1h_close[t_inv + 48]))
    ts_ms, o_ms, lh_ms, ll_ms = ts_1m_sec[m_sl], o_1m[m_sl], lh_1m[m_sl], ll_1m[m_sl]
    o_md, lh_md, ll_md = np.exp(2.0 * lp0 - np.log(o_ms)), 2.0 * lp0 - ll_ms, 2.0 * lp0 - lh_ms
    tr_l = {"entry_sec": int(ts_ms[0]), "exit_sec": int(ts_ms[-1]), "side": "long", "p_ent": float(o_ms[0]), "p_ex": float(o_ms[-1]), "weight": 0.25, "gross_ret": (float(o_ms[-1]) - float(o_ms[0])) / float(o_ms[0])}
    tr_s = {"entry_sec": int(ts_ms[0]), "exit_sec": int(ts_ms[-1]), "side": "short", "p_ent": float(o_md[0]), "p_ex": float(o_md[-1]), "weight": 0.25, "gross_ret": (float(o_md[0]) - float(o_md[-1])) / float(o_md[0])}
    atr_t = float(atr21_1h[t_inv])
    lg_la = replay_1m_conditional_pullback_entry(tr_l, 0, atr_t, ts_ms, o_ms, lh_ms, ll_ms, pb_atr=1.0, win_hours=24, mode="split50")
    lg_sd = replay_1m_conditional_pullback_entry(tr_s, 0, atr_t, ts_ms, o_md, lh_md, ll_md, pb_atr=1.0, win_hours=24, mode="split50")
    dual_pb_mismatch = int(len(lg_la) != len(lg_sd) or any(a["entry_sec"] != b["entry_sec"] or a["exit_tag"] != b["exit_tag"] for a, b in zip(lg_la, lg_sd)))
    dual_pb_log_err = max((abs(math.log(a["p_ent"]) + math.log(b["p_ent"]) - 2.0 * lp0) for a, b in zip(lg_la, lg_sd)), default=0.0)

    # Exact dual replay check for D5 early window stop (both triggered & non-triggered windows)
    es_mismatch = 0
    es_log_err = 0.0
    es_hits_checked = 0
    for off in (0, 240, 480, 720, 960, 1200):
        t_c = t_inv + off
        m_es = (ts_1m_sec >= int(ts_1h_close[t_c])) & (ts_1m_sec <= int(ts_1h_close[t_c + 60]))
        if int(m_es.sum()) < 100:
            continue
        t_ms, o_es, lh_es, ll_es = ts_1m_sec[m_es], o_1m[m_es], lh_1m[m_es], ll_1m[m_es]
        o_ed, lh_ed, ll_ed = np.exp(2.0 * lp0 - np.log(o_es)), 2.0 * lp0 - ll_es, 2.0 * lp0 - lh_es
        tl = {"entry_sec": int(t_ms[0]), "exit_sec": int(t_ms[-1]), "side": "long", "p_ent": float(o_es[0]), "p_ex": float(o_es[-1]), "weight": 0.25, "gross_ret": (float(o_es[-1]) - float(o_es[0])) / float(o_es[0])}
        ts = {"entry_sec": int(t_ms[0]), "exit_sec": int(t_ms[-1]), "side": "short", "p_ent": float(o_ed[0]), "p_ex": float(o_ed[-1]), "weight": 0.25, "gross_ret": (float(o_ed[0]) - float(o_ed[-1])) / float(o_ed[0])}
        a_es = float(atr21_1h[t_c])
        el = replay_1m_early_window_stop(tl, 0, a_es, t_ms, o_es, lh_es, ll_es, stop_atr=1.5, active_hours=48)
        es = replay_1m_early_window_stop(ts, 0, a_es, t_ms, o_ed, lh_ed, ll_ed, stop_atr=1.5, active_hours=48)
        if el[0]["exit_tag"] == "early_stp":
            es_hits_checked += 1
        if el[0]["exit_sec"] != es[0]["exit_sec"] or el[0]["exit_tag"] != es[0]["exit_tag"]:
            es_mismatch += 1
        es_log_err = max(es_log_err, abs(math.log(el[0]["p_ex"]) + math.log(es[0]["p_ex"]) - 2.0 * lp0))

    # Grid A: D1 ChaseDamp (pos144_thr x damp)
    pos_grid = (0.80, 0.95, 1.10, 1.25)
    damp_grid = (0.50, 0.60, 0.70, 0.80)
    grid_a, ga_win = [], 0
    for pt in pos_grid:
        for dm in damp_grid:
            lgs = _build_variant(tb_v4, meta_v4, kind="chase_damp", pos_thr=pt, pre_thr=3.0, damp=dm)
            rs = exp248._eval_portfolio_1m_parent_safe(lgs, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
            ok = (rs["calmar"] > ev_v4["calmar"]) and (rs["b26_calmar"] > ev_v4["b26_calmar"]) and (rs["pos_blocks_of_6"] == 6)
            if ok:
                ga_win += 1
            grid_a.append({"pos_thr": pt, "damp": dm, "calmar": rs["calmar"], "b26_calmar": rs["b26_calmar"], "tot40": rs["tot40"], "pf40": rs["pf40"], "mdd": rs["mdd_1m"], "blk": rs["pos_blocks_of_6"], "beat_both": ok})

    # Grid B: D4 Split 50/50 1M Pullback (pb_atr x win_h)
    pb_grid = (0.50, 1.00, 1.50, 2.00)
    wh_grid = (12, 24, 36, 48)
    grid_b, gb_win = [], 0
    for pa in pb_grid:
        for wh in wh_grid:
            lgs = _build_variant(tb_v4, meta_v4, kind="pb_split50", pb_atr=pa, win_hours=wh)
            rs = exp248._eval_portfolio_1m_parent_safe(lgs, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
            ok = (rs["calmar"] > ev_v4["calmar"]) and (rs["b26_calmar"] > ev_v4["b26_calmar"]) and (rs["pos_blocks_of_6"] == 6)
            if ok:
                gb_win += 1
            grid_b.append({"pb_atr": pa, "win_h": wh, "calmar": rs["calmar"], "b26_calmar": rs["b26_calmar"], "tot40": rs["tot40"], "pf40": rs["pf40"], "mdd": rs["mdd_1m"], "blk": rs["pos_blocks_of_6"], "beat_both": ok})

    # Grid C: D5 ChaseEarlyStop (stop_atr x stop_hours) on CS35_V4 and CS35_V6
    es_atr_grid = (1.50, 2.00, 2.50, 3.00)
    es_hr_grid = (24, 36, 48, 72)
    grid_c, gc_win, gc_win_all4 = [], 0, 0
    grid_c_v6, gc_v6_win = [], 0
    for sa in es_atr_grid:
        for sh in es_hr_grid:
            lgs = _build_variant(tb_v4, meta_v4, kind="early_stop", stop_atr=sa, stop_hours=sh)
            rs = exp248._eval_portfolio_1m_parent_safe(lgs, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
            ok = (rs["calmar"] > ev_v4["calmar"]) and (rs["b26_calmar"] > ev_v4["b26_calmar"]) and (rs["pos_blocks_of_6"] == 6)
            ok4 = ok and (rs["tot40"] > ev_v4["tot40"]) and (rs["pf40"] > ev_v4["pf40"])
            if ok:
                gc_win += 1
            if ok4:
                gc_win_all4 += 1
            grid_c.append({"stop_atr": sa, "stop_hours": sh, "calmar": rs["calmar"], "b26_calmar": rs["b26_calmar"], "tot40": rs["tot40"], "pf40": rs["pf40"], "mdd": rs["mdd_1m"], "blk": rs["pos_blocks_of_6"], "beat_both": ok, "beat_all4": ok4})

            lgs6 = _build_variant(legs_v6_base, meta_v4, kind="early_stop", stop_atr=sa, stop_hours=sh)
            rs6 = exp248._eval_portfolio_1m_parent_safe(lgs6, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
            ok6 = (rs6["calmar"] > ev_v6["calmar"]) and (rs6["b26_calmar"] > ev_v6["b26_calmar"]) and (rs6["pos_blocks_of_6"] == 6)
            if ok6:
                gc_v6_win += 1
            grid_c_v6.append({"stop_atr": sa, "stop_hours": sh, "calmar": rs6["calmar"], "b26_calmar": rs6["b26_calmar"], "tot40": rs6["tot40"], "pf40": rs6["pf40"], "mdd": rs6["mdd_1m"], "blk": rs6["pos_blocks_of_6"], "beat_both": ok6})
    print(f"  Grid C (D5 on V4): beat_both={gc_win}/16, beat_all4={gc_win_all4}/16 | Grid C (D5 on V6): beat_both={gc_v6_win}/16")

    # Zero-32f P0_CS35_V4 transfer
    p0_res: dict[str, Any] = {"P0_CS35_V4_Baseline": ev_p0_v4}
    for vn, kw in (
        ("P0_D1_ChaseDamp", dict(kind="chase_damp", pos_thr=1.00, pre_thr=3.0, damp=0.65)),
        ("P0_D2_FreshBoost_ChaseDamp", dict(kind="fresh_boost_chase_damp", fresh_boost=1.20, damp=0.70, pre_thr=3.0)),
        ("P0_D3a_Cond1M_LimitOrFB24h", dict(kind="pb_fallback", pb_atr=1.0, win_hours=24)),
        ("P0_D3b_Cond1M_LimitOrSkip24h", dict(kind="pb_skip", pb_atr=1.0, win_hours=24)),
        ("P0_D4_Split50_50_1MPullback", dict(kind="pb_split50", pb_atr=1.0, win_hours=24)),
        ("P0_D5_ChaseEarly48hStop", dict(kind="early_stop", stop_atr=2.5, stop_hours=48)),
    ):
        lgs = _build_variant(tb_p0_v4, meta_p0, **kw)
        p0_res[vn] = exp248._eval_portfolio_1m_parent_safe(lgs, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
        r = p0_res[vn]
        print(f"  {vn:31s}: PF={r['pf40']:.2f} Tot={r['tot40']:+.2f}% DD={r['mdd_1m']:.2f}% Cal={r['calmar']:.2f} B26Cal={r['b26_calmar']:.2f} Blk={r['pos_blocks_of_6']}/6")

    # ==========================================================================
    # [6/6] Plots & metrics.json
    # ==========================================================================
    print("[6/6] Saving plots & metrics.json...")
    # Plot 1: H1 1D_C1 vs 1D_S1 outcome & 1H pre-entry chase anatomy
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    bkt_order = ["BIG_WIN", "LOW_WIN", "GIVEBACK", "LOSS"]
    bkt_lbls = ["大勝(>=2%)", "薄利(0-2%)", "吐出(GB)", "損切(LOSS)"]
    x = np.arange(4)
    c1_p = [h1_sub_summary["1D_C1_Donch"]["buckets"][b]["mean_pos144"] or 0.0 for b in bkt_order]
    s1_p = [h1_sub_summary["1D_S1_TSMOM"]["buckets"][b]["mean_pos144"] or 0.0 for b in bkt_order]
    axes[0].bar(x - 0.18, c1_p, 0.34, label="1D_C1 (Donchian)", color="#2b6cb0")
    axes[0].bar(x + 0.18, s1_p, 0.34, label="1D_S1 (TSMOM)", color="#1f9d6b")
    axes[0].axhline(1.0, color="#d64550", linestyle="--", linewidth=1.2, label="BB144 外縁 (1.0)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(bkt_lbls)
    axes[0].set_ylabel("直前 1H pos_144 (順方向)")
    axes[0].set_ylim(0, 1.52)
    axes[0].set_title("1D エントリー直前 1H BB144位置 (C1 vs S1)", fontweight="bold")
    axes[0].legend(fontsize=7.2, loc="upper left"); axes[0].grid(axis="y", alpha=0.25)

    c1_r = [h1_sub_summary["1D_C1_Donch"]["buckets"][b]["mean_pre24"] or 0.0 for b in bkt_order]
    s1_r = [h1_sub_summary["1D_S1_TSMOM"]["buckets"][b]["mean_pre24"] or 0.0 for b in bkt_order]
    axes[1].bar(x - 0.18, c1_r, 0.34, label="1D_C1 (Donchian)", color="#2b6cb0")
    axes[1].bar(x + 0.18, s1_r, 0.34, label="1D_S1 (TSMOM)", color="#1f9d6b")
    axes[1].axhline(3.0, color="#d64550", linestyle="--", linewidth=1.2, label="追撃閾値 (3.0 ATR)")
    axes[1].set_xticks(x); axes[1].set_xticklabels(bkt_lbls)
    axes[1].set_ylabel("直前24h 順方向移動 (ATR)")
    axes[1].set_title("1D エントリー直前24h 追撃幅 (C1 vs S1)", fontweight="bold")
    axes[1].legend(fontsize=7.2); axes[1].grid(axis="y", alpha=0.25)

    sl_keys = ["1D_C1_Donch", "1D_S1_TSMOM", "DualFire_C1+S1", "Solo_Fire"]
    sl_lbls = ["1D_C1\n(n=%d)" % h1_sub_summary["1D_C1_Donch"]["n"],
               "1D_S1\n(n=%d)" % h1_sub_summary["1D_S1_TSMOM"]["n"],
               "同日重発火\n(n=%d)" % h1_sub_summary["DualFire_C1+S1"]["n"],
               "単独発火\n(n=%d)" % h1_sub_summary["Solo_Fire"]["n"]]
    sx = np.arange(4)
    axes[2].bar(sx - 0.18, [h1_sub_summary[k]["disc_sum_pct"] for k in sl_keys], 0.34, label="Disc (B1–B4)", color="#3182ce")
    axes[2].bar(sx + 0.18, [h1_sub_summary[k]["conf_sum_pct"] for k in sl_keys], 0.34, label="Conf (B5–B6)", color="#d69e2e")
    axes[2].axhline(0.0, color="#222222", linewidth=0.9)
    axes[2].set_xticks(sx); axes[2].set_xticklabels(sl_lbls)
    axes[2].set_ylabel("累積 Net40 (%)")
    axes[2].set_title("1D 理由別 累積損益 (Disc vs Conf)", fontweight="bold")
    axes[2].legend(fontsize=7.2); axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle("CS-36 H1: 1D_C1 vs 1D_S1 エントリー理由別解剖と直前 1H 過伸長構造 (<2026-04-01)", fontsize=11.4, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOTS_DIR / "obs_cs36_h1_1d_reason_and_chase_anatomy.png")
    plt.close(fig)

    # Plot 2: H2 Portfolio Scorecard (Full Calmar vs B26 Calmar vs Tot40)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    show_k = ["CS35_V4_Baseline", "CS36_D1_ChaseDamp", "CS36_D2_FreshBoost_ChaseDamp",
              "CS36_D3a_Cond1M_LimitOrFB24h", "CS36_D3b_Cond1M_LimitOrSkip24h",
              "CS36_D4_Split50_50_1MPullback", "CS36_D5_ChaseEarly48hStop",
              "CS35_V6_Baseline", "CS36_D6_BestD_Plus_V6"]
    show_l = ["CS35_V4 (基準)", "D1 ChaseDamp", "D2 Fresh+Damp", "D3a 1M指値/FB",
              "D3b 1M指値/見送", "D4 50/50分割指値", "D5 48h早期STP", "CS35_V6 (基準)", "D6 BestD+V6"]
    yp = np.arange(len(show_k))
    axes[0].barh(yp - 0.18, [h2_res[k]["calmar"] for k in show_k], 0.34, label="Full Calmar", color="#2b6cb0")
    axes[0].barh(yp + 0.18, [h2_res[k]["b26_calmar"] for k in show_k], 0.34, label="B26 Calmar", color="#1f9d6b")
    axes[0].axvline(ev_v4["calmar"], color="#2b6cb0", linestyle="--", linewidth=0.9, alpha=0.6)
    axes[0].axvline(ev_v4["b26_calmar"], color="#1f9d6b", linestyle="--", linewidth=0.9, alpha=0.6)
    axes[0].set_yticks(yp); axes[0].set_yticklabels(show_l, fontsize=7.6)
    axes[0].invert_yaxis(); axes[0].set_xlabel("Calmar Ratio")
    axes[0].set_xlim(0, max(max(h2_res[k]["calmar"], h2_res[k]["b26_calmar"]) for k in show_k) * 1.15)
    axes[0].set_title("Full / B26 Calmar 比較", fontweight="bold")
    axes[0].legend(fontsize=7.3, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False); axes[0].grid(axis="x", alpha=0.25)

    tots = [h2_res[k]["tot40"] for k in show_k]
    cols_t = []
    for k in show_k:
        if "Baseline" in k:
            cols_t.append("#718096")
        elif k == "CS36_D6_BestD_Plus_V6":
            cols_t.append("#1f9d6b" if h2_res[k]["tot40"] >= ev_v6["tot40"] else "#e67e22")
        else:
            cols_t.append("#1f9d6b" if h2_res[k]["tot40"] >= ev_v4["tot40"] else "#e67e22")
    bars_t = axes[1].barh(yp, tots, 0.56, color=cols_t, alpha=0.9)
    axes[1].axvline(ev_v4["tot40"], color="#222222", linestyle="--", linewidth=1.0, label=f"V4基準 {ev_v4['tot40']:+.1f}%")
    axes[1].axvline(ev_v6["tot40"], color="#2b6cb0", linestyle=":", linewidth=1.1, label=f"V6基準 {ev_v6['tot40']:+.1f}%")
    for br, val in zip(bars_t, tots):
        axes[1].text(val + 2.0, br.get_y() + br.get_height() / 2.0, f"{val:+.1f}%", va="center", fontsize=7.3)
    axes[1].set_yticks(yp); axes[1].set_yticklabels(show_l, fontsize=7.6)
    axes[1].invert_yaxis(); axes[1].set_xlim(0, max(tots) * 1.20)
    axes[1].set_xlabel("累積 Net40 (%)")
    axes[1].set_title("累積リターン Tot40 比較", fontweight="bold")
    axes[1].legend(fontsize=7.3, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False); axes[1].grid(axis="x", alpha=0.25)

    fig.suptitle("CS-36 H2: 1D 条件付き短期足 (1H/1M) 執行バリアント 1m MTM 比較", fontsize=11.4, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(PLOTS_DIR / "obs_cs36_h2_portfolio_comparison.png")
    plt.close(fig)

    # Plot 3: H3 Three 4x4 Sensitivity Plateaus (Grid A: D1, Grid B: D4, Grid C: D5)
    def _draw_plateau(ax, grid_rows, x_labels, y_labels, x_title, y_title, title, show_all4=False):
        mat = np.array([[c["calmar"] for c in grid_rows[i * 4 : (i + 1) * 4]] for i in range(4)])
        ok_m = np.array([[c["beat_both"] for c in grid_rows[i * 4 : (i + 1) * 4]] for i in range(4)])
        vmin, vmax = float(np.min(mat)), float(np.max(mat))
        span = max(vmax - vmin, 1e-8)
        im = ax.imshow(mat, cmap="YlGn", aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(4)); ax.set_xticklabels(x_labels)
        ax.set_yticks(range(4)); ax.set_yticklabels(y_labels)
        ax.set_xlabel(x_title); ax.set_ylabel(y_title)
        ax.set_title(title, fontweight="bold", fontsize=9.2)
        for i in range(4):
            for j in range(4):
                c = grid_rows[i * 4 + j]
                rel = (mat[i, j] - vmin) / span
                tcol = "#ffffff" if rel >= 0.56 else "#1a202c"
                mark = "★★" if (show_all4 and c.get("beat_all4")) else ("★" if ok_m[i, j] else "")
                ax.text(j, i, f"{c['calmar']:.2f}\nB26:{c['b26_calmar']:.2f}{mark}", ha="center", va="center",
                        fontsize=6.9, color=tcol, fontweight="bold" if ok_m[i, j] else "normal")
        return im

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.1))
    im_a = _draw_plateau(axes[0], grid_a, [f"{d:.2f}" for d in damp_grid], [f"{p:.2f}" for p in pos_grid],
                         "減額倍率 (damp)", "pos_144 閾値", f"Grid A (D1 ChaseDamp): 両軸 {ga_win}/16")
    fig.colorbar(im_a, ax=axes[0], shrink=0.80)
    im_b = _draw_plateau(axes[1], grid_b, [f"{w}h" for w in wh_grid], [f"{p:.2f}" for p in pb_grid],
                         "指値待機窓 (win_h)", "押し目幅 (ATR)", f"Grid B (D4 50/50指値): 両軸 {gb_win}/16")
    fig.colorbar(im_b, ax=axes[1], shrink=0.80)
    im_c = _draw_plateau(axes[2], grid_c, [f"{h}h" for h in es_hr_grid], [f"{a:.1f}" for a in es_atr_grid],
                         "有効窓 (stop_hours)", "早期STP幅 (ATR)", f"Grid C (D5 早期STP): 両軸 {gc_win}/16 (全4軸 {gc_win_all4}/16)",
                         show_all4=True)
    fig.colorbar(im_c, ax=axes[2], shrink=0.80)

    fig.suptitle(f"CS-36 H3: 4×4 感度プラトー (基準 CS35_V4: Full Cal {ev_v4['calmar']:.2f} / B26Cal {ev_v4['b26_calmar']:.2f} / Tot {ev_v4['tot40']:+.1f}%)", fontsize=11.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOTS_DIR / "obs_cs36_h3_4x4_plateaus.png")
    plt.close(fig)

    metrics = {
        "experiment_id": "260-cs36-1d-reason-and-short-tf-exec",
        "issue": 260,
        "holdout_max_utc": str(df_1h.index.max()),
        "invariants": {
            "causality_max_diff": float(caus_err),
            "dual_feat_err": float(dual_feat_err),
            "dual_pb_log_err": float(dual_pb_log_err),
            "dual_pb_discrete_mismatches": dual_pb_mismatch,
            "dual_es_log_err": float(es_log_err),
            "dual_es_discrete_mismatches": es_mismatch,
            "dual_es_hits_checked": int(es_hits_checked),
        },
        "h1_sub_sleeves": h1_sub_summary,
        "h1_ic_smd": h1_ic_smd,
        "h2_portfolios": h2_res,
        "best_d_name": best_d_name,
        "d5_diagnostics": d5_diag,
        "h3_grid_a_d1_wins_of_16": ga_win,
        "h3_grid_a_d1": grid_a,
        "h3_grid_b_d4_wins_of_16": gb_win,
        "h3_grid_b_d4": grid_b,
        "h3_grid_c_d5_wins_of_16": gc_win,
        "h3_grid_c_d5_all4_wins_of_16": gc_win_all4,
        "h3_grid_c_d5": grid_c,
        "h3_grid_c_d5_v6_wins_of_16": gc_v6_win,
        "h3_grid_c_d5_v6": grid_c_v6,
        "h3_p0_transfer": p0_res,
        "elapsed_s": round(time.time() - t0_all, 1),
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(_clean_json(metrics), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE CS-36 in {metrics['elapsed_s']}s | inv={metrics['invariants']} | GridA={ga_win}/16 | GridB={gb_win}/16 | GridC_V4={gc_win}/16 (all4={gc_win_all4}/16) | GridC_V6={gc_v6_win}/16")


if __name__ == "__main__":
    main()
