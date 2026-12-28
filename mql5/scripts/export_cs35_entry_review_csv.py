#!/usr/bin/env python3
"""Export strictly Holdout-sealed (< 2026-04-01) CS-35 Trades & Ex-Post Missed Ideal Entries
for MT5 visual review (`MTF_SA_EntryReview_Overlay.mq5`).

Usage:
    D:\\work\\AI-Trade\\MTF_AI_Trade\\.venv\\Scripts\\python.exe mql5\\scripts\\export_cs35_entry_review_csv.py
    ... --profile CS35_V6 --ideal-move-pct 12.0
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "mql5" / "MQL5" / "Files" / "MTF_AI_Trade" / "cs35_entry_review.csv"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import HOLDOUT_START, WF_DEV_BLOCKS
from src.scale_relative import EXTENDED_CASCADE_LADDER, compute_scale_ladder_state
from src.zlema_sr_field import (
    ZLEMA_ULTRA_LADDER,
    compute_rw_price_deterministic_ladder,
    compute_zlema_log,
    compute_zlema_pair_ladder,
    compute_zlema_sr_ladder,
)

HOLDOUT_CUT_STR = "2026.04.01 00:00"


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


def _fmt_utc_mt5(sec: int) -> str:
    return pd.Timestamp(int(sec), unit="s", tz="UTC").strftime("%Y.%m.%d %H:%M")


def _parse_sleeve(reason: str) -> str:
    rs = str(reason or "")
    if rs.startswith("R3:"):
        return "4H_R3"
    if rs.startswith("C1:") or "C1" in rs:
        return "1D_C1"
    if rs.startswith("S1:") or "S1" in rs:
        return "1D_S1"
    if "Pyr" in rs or "PYR" in rs:
        return "PyrMacro"
    return "1D_Other"


def detect_missed_ideal_entries(
    ts_1h_sec: np.ndarray,
    lc: np.ndarray,
    lh: np.ndarray,
    ll: np.ndarray,
    trades: list[dict[str, Any]],
    *,
    horizon: int = 168,
    ideal_move_pct: float = 12.0,
    max_adverse_frac: float = 0.35,
    start_bar: int = 400,
    pos144: np.ndarray | None = None,
    pre24_atr: np.ndarray | None = None,
    sq144: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Strictly log-dual-symmetric ex-post missed big-move origin detector (review only)."""
    n = len(lc)
    if n <= start_bar + horizon + 1:
        return []

    thr_log = math.log(1.0 + float(ideal_move_pct) / 100.0)
    qual_idx: list[tuple[int, int, float]] = []
    for t in range(int(start_bar), n - horizon):
        fwd = float(lc[t + horizon] - lc[t])
        if not math.isfinite(fwd):
            continue
        if abs(fwd) >= thr_log:
            side = 1 if fwd > 0.0 else -1
            qual_idx.append((t, side, fwd))

    if not qual_idx:
        return []

    # Group qualifying bars with same side within `horizon` bars into episodes
    episodes: list[list[tuple[int, int, float]]] = [[qual_idx[0]]]
    for item in qual_idx[1:]:
        prev_t, prev_s, _ = episodes[-1][-1]
        if item[1] == prev_s and (item[0] - prev_t) <= horizon:
            episodes[-1].append(item)
        else:
            episodes.append([item])

    missed: list[dict[str, Any]] = []
    for ep in episodes:
        side = ep[0][1]
        best_score = float("inf")
        best_t = -1
        best_peak_t = -1
        best_mfe_log = 0.0

        for t, _, _ in ep:
            win_h = lh[t : t + horizon + 1]
            win_l = ll[t : t + horizon + 1]
            if side == 1:
                peak_rel = int(np.argmax(win_h))
                mfe_log = float(win_h[peak_rel] - lc[t])
                # Adverse excursion strictly before peak
                adv_log = float(lc[t] - np.min(win_l[: max(1, peak_rel + 1)]))
            else:
                peak_rel = int(np.argmin(win_l))
                mfe_log = float(lc[t] - win_l[peak_rel])
                adv_log = float(np.max(win_h[: max(1, peak_rel + 1)]) - lc[t])

            if mfe_log < thr_log or mfe_log <= 1e-12:
                continue
            adv_frac = max(0.0, adv_log) / mfe_log
            if adv_frac > max_adverse_frac:
                continue
            # Clean origin: minimize adverse fraction, tie-break by larger MFE
            score = adv_frac - 1e-6 * mfe_log
            if score < best_score:
                best_score = score
                best_t = t
                best_peak_t = t + peak_rel
                best_mfe_log = mfe_log

        if best_t < 0:
            continue

        t0_sec = int(ts_1h_sec[best_t])
        captured = False
        for tr in trades:
            tr_side = int(tr["side_int"])
            if tr_side != side:
                continue
            if int(tr["entry_sec"]) <= t0_sec + 72 * 3600 and int(tr["exit_sec"]) >= t0_sec - 24 * 3600:
                captured = True
                break

        if not captured:
            ent_utc = _fmt_utc_mt5(t0_sec)
            ex_utc = _fmt_utc_mt5(int(ts_1h_sec[best_peak_t]))
            if ent_utc >= HOLDOUT_CUT_STR or ex_utc >= HOLDOUT_CUT_STR:
                continue
            i_pre = max(0, best_t - 1)
            h1_p144 = round(float(side * pos144[i_pre]), 2) if (pos144 is not None and np.isfinite(pos144[i_pre])) else 0.0
            h1_pr24 = round(float(side * pre24_atr[i_pre]), 2) if (pre24_atr is not None and np.isfinite(pre24_atr[i_pre])) else 0.0
            h1_sq = round(float(sq144[i_pre]), 2) if (sq144 is not None and np.isfinite(sq144[i_pre])) else 0.0
            missed.append({
                "kind": "MISSED_IDEAL",
                "entry_utc": ent_utc,
                "exit_utc": ex_utc,
                "side": side,
                "sleeve": "EXPOST_IDEAL",
                "entry_px": round(math.exp(float(lc[best_t])), 2),
                "exit_px": round(math.exp(float(lh[best_peak_t] if side == 1 else ll[best_peak_t])), 2),
                "net40_pct": 0.0,
                "mfe_pct": round((math.exp(best_mfe_log) - 1.0) * 100.0, 2),
                "weight": 0.0,
                "v4_mult": 1.0,
                "f6_mult": 1.0,
                "exit_tag": "expost_peak",
                "outcome": "MISSED",
                "h1_pos144": h1_p144,
                "h1_pre24_atr": h1_pr24,
                "h1_sq144": h1_sq,
                "reason_detail": "EXPOST_7D_GE12PCT",
                "d5_stop_px": 0.0,
                "d5_hit": 0,
                "d5_delta_pct": 0.0,
                "sc_chased": 0,
                "sc_scale_h": 0,
                "sc_stop_px": 0.0,
                "sc_hit": 0,
                "sc_delta_pct": 0.0,
            })

    return missed


def export_cs35_review(
    *,
    profile: str = "CS35_V4",
    out_path: Path = DEFAULT_OUT,
    ideal_move_pct: float = 12.0,
    max_adverse_frac: float = 0.35,
) -> dict[str, Any]:
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    t0_all = time.time()
    exp171 = _load_mod("exp171_er", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
    exp196 = _load_mod("exp196_er", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
    exp236 = _load_mod("exp236_er", "03_KNOWLEDGE/experiments/236-cs28-sitpyr-fast-s3-surgical-audit/run.py")
    exp244 = _load_mod("exp244_er", "03_KNOWLEDGE/experiments/244-cs32-2branch-iterative-zlema-and-ignition-audit/run.py")
    exp246 = _load_mod("exp246_er", "03_KNOWLEDGE/experiments/246-cs33-rw-price-filter-constrained-i2-cone-and-2d-bp-barrier/run.py")
    exp248 = _load_mod("exp248_er", "03_KNOWLEDGE/experiments/248-cs34-in-trade-dynamic-exit-s2d-i2-cone/run.py")
    exp250 = _load_mod("exp250_er", "03_KNOWLEDGE/experiments/250-cs35-vol-regime-role-switch-and-roundtrip-guard/run.py")

    FEE_40 = float(exp196.FEE_40)

    df_1h, df_1m = exp171.load_sealed_wf_universe()
    assert str(df_1h.index.max()) < HOLDOUT_START
    assert str(df_1m.index.max()) < HOLDOUT_START

    ts_1h = pd.DatetimeIndex(df_1h.index)
    ts_1h_open = exp171.to_unix_sec(ts_1h)
    ts_1h_close = ts_1h_open + 3600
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
    solve_ks = (3, 4, 5, 6, 7, 8, 9)
    eval_ks = solve_ks[:-1]
    pair_ks = tuple(range(2, 13))
    H_max = 144

    z_lad = compute_zlema_sr_ladder(df_1h, ladder=ZLEMA_ULTRA_LADDER)
    z_pair = compute_zlema_pair_ladder(z_lad, pair_ks=pair_ks)
    enh_by_k = {k: exp244.compute_enhanced_bb_afs_stoch_k(k, z_lad, z_pair, sr_lad) for k in solve_ks}
    X_vol = {k: exp246.build_even_vol_features(k, z_lad, z_pair, sr_lad, enh_by_k[k]) for k in eval_ks}
    lc = z_lad["lc"]
    lh = np.log(np.maximum(df_1h["high"].to_numpy(float), 1e-12))
    ll = np.log(np.maximum(df_1h["low"].to_numpy(float), 1e-12))

    z8 = z_lad["scales"][8]["z"] if 8 in z_lad["scales"] else compute_zlema_log(lc, 8)
    z13 = z_lad["scales"][13]["z"]
    z21 = z_lad["scales"][21]["z"]
    v8 = np.diff(z8, prepend=np.nan)
    os144 = z_pair[7]["order_sign"].astype(float)
    z_fast_gap = z13 - z21
    sq144 = sr_lad["scales"][144]["sq_pct"]
    pos34_raw = sr_lad["scales"][34]["pos"]
    pos144_raw = sr_lad["scales"][144]["pos"]
    atr21_1h = sr_lad["scales"][21]["atr_s"]
    sig5 = math.sqrt(5.0) * sr_lad["scales"][5]["atr_s"]
    sig21 = math.sqrt(21.0) * sr_lad["scales"][21]["atr_s"]
    pre24_atr_raw = np.full(n_1h, np.nan, dtype=float)
    pre24_atr_raw[24:] = (lc[24:] - lc[:-24]) / np.maximum(atr21_1h[24:], 1e-8)
    pre_sig5_raw = np.full(n_1h, np.nan, dtype=float)
    pre_sig5_raw[5:] = (lc[5:] - lc[:-5]) / np.maximum(sig5[5:], 1e-8)
    pre_sig21_raw = np.full(n_1h, np.nan, dtype=float)
    pre_sig21_raw[21:] = (lc[21:] - lc[:-21]) / np.maximum(sig21[21:], 1e-8)

    # Causal CS-33 I2* vol models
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
                sc_v,
                reg_v,
                float(np.quantile(ye[m_tr] / np.maximum(raw_tr, 1e-4), 0.80)),
                float(np.quantile(ye[m_tr], 0.80)),
            )

    det_cache: dict[int, dict[str, Any]] = {}

    def _get_det(ti: int) -> dict[str, Any]:
        if ti not in det_cache:
            det_cache[ti] = compute_rw_price_deterministic_ladder(z_lad, z_pair, solve_ks, ti, horizon_max=H_max)
        return det_cache[ti]

    tb_v4: list[dict[str, Any]] = []
    meta_by_pid: dict[int, dict[str, Any]] = {}
    snaps: dict[int, list[dict[str, Any]]] = {}

    for pid, t in enumerate(tr_c3):
        es, ex_s = int(t["entry_sec"]), int(t["exit_sec"])
        ii_en = int(np.searchsorted(ts_1h_close, es, side="right")) - 1
        d_val = 1 if t["side"] == "long" else -1
        k_slv = 5 if str(t.get("reason", "")).startswith("R3:") else 7
        S_k = int(ZLEMA_ULTRA_LADDER[k_slv])
        b_en = int(blk_id[ii_en]) if ii_en >= 0 else 1

        f6_mult = 1.0
        i2_mult = 1.0
        if ii_en >= 0:
            zib = float(d_val * enh_by_k[k_slv]["enh_z_in_bb_raw"][ii_en])
            ssl = float(d_val * enh_by_k[k_slv]["enh_stoch_slope_raw"][ii_en])
            if np.isfinite(zib) and zib > 0.50 and np.isfinite(ssl) and ssl < 0.0:
                f6_mult = 0.65
        if ii_en >= 400 and int(z_pair[k_slv]["order_sign"][ii_en]) != 0 and b_en >= 2 and b_en in vol_models_by_blk and k_slv in vol_models_by_blk[b_en]:
            xv = X_vol[k_slv][ii_en]
            if np.all(np.isfinite(xv)):
                sc_v, reg_v, cal_q80, base_q80 = vol_models_by_blk[b_en][k_slv]
                rat = (float(np.exp(np.clip(reg_v.predict(sc_v.transform(xv[None, :]))[0], -3.0, 2.0))) * cal_q80) / max(base_q80, 1e-6)
                if rat > 0.1:
                    i2_mult = float(np.clip(1.0 / rat, 0.75, 1.25))

        v4_mult = exp250.compute_entry_role_mult(
            d_val,
            float(sq144[ii_en]) if ii_en >= 0 else float("nan"),
            float(v8[ii_en]) if ii_en >= 0 else float("nan"),
            float(os144[ii_en]) if ii_en >= 0 else float("nan"),
        )
        w_new = float(t["weight"]) * f6_mult * i2_mult * v4_mult
        raw_r = float(t["gross_ret"])
        tr_n = {
            **t,
            "parent_id": pid,
            "weight": w_new,
            "net_ret_40": float(raw_r - FEE_40) * w_new,
            "net_ret_60": float(raw_r - float(exp196.FEE_60)) * w_new,
            "exit_tag": "orig",
        }
        tb_v4.append(tr_n)

        m0 = int(np.searchsorted(ts_1m_sec, es, side="left"))
        m1 = int(np.searchsorted(ts_1m_sec, ex_s, side="left"))
        lpe = math.log(max(float(t["p_ent"]), 1e-12))
        if m1 > m0:
            mfe = (math.exp(float(np.max(lh_1m[m0:m1]) - lpe)) - 1.0) if d_val == 1 else (math.exp(float(lpe - np.min(ll_1m[m0:m1]))) - 1.0)
        else:
            mfe = max(0.0, raw_r)

        rs_clean = str(t.get("reason", "")).replace(",", ";")[:64]
        raw_p144 = float(d_val * pos144_raw[ii_en]) if (ii_en >= 0 and np.isfinite(pos144_raw[ii_en])) else float("nan")
        raw_pr24 = float(d_val * pre24_atr_raw[ii_en]) if (ii_en >= 24 and np.isfinite(pre24_atr_raw[ii_en])) else float("nan")
        raw_atr21 = float(atr21_1h[ii_en]) if (ii_en >= 0 and np.isfinite(atr21_1h[ii_en])) else float("nan")
        h1_p144 = round(raw_p144, 2) if np.isfinite(raw_p144) else 0.0
        h1_pr24 = round(raw_pr24, 2) if np.isfinite(raw_pr24) else 0.0
        h1_sq = round(float(sq144[ii_en]), 2) if (ii_en >= 0 and np.isfinite(sq144[ii_en])) else 0.0

        slv_name = _parse_sleeve(str(t.get("reason", "")))
        d5_stop_px = 0.0
        d5_hit = 0
        d5_delta_pct = 0.0
        is_d5_chased = (
            slv_name in ("1D_C1", "1D_S1")
            and np.isfinite(raw_p144) and raw_p144 >= 1.00
            and np.isfinite(raw_pr24) and raw_pr24 >= 3.00
            and np.isfinite(raw_atr21) and raw_atr21 > 1e-8
            and w_new > 0.0 and ex_s > es + 60
        )
        if is_d5_chased:
            p_ent_f = float(t["p_ent"])
            lp_ent_f = math.log(max(p_ent_f, 1e-12))
            stp_log = lp_ent_f - float(d_val) * 2.5 * raw_atr21
            d5_stop_px = round(math.exp(stp_log), 2)
            end_w = min(ex_s, es + 48 * 3600)
            i0_m = int(np.searchsorted(ts_1m_sec, es, side="left"))
            i1_m = int(np.searchsorted(ts_1m_sec, end_w, side="left"))
            for mm in range(i0_m, i1_m):
                hit_m = (ll_1m[mm] <= stp_log) if d_val == 1 else (lh_1m[mm] >= stp_log)
                if hit_m:
                    h_px = min(float(o_1m[mm]), math.exp(stp_log)) if d_val == 1 else max(float(o_1m[mm]), math.exp(stp_log))
                    raw_r_es = ((h_px - p_ent_f) / p_ent_f) if d_val == 1 else ((p_ent_f - h_px) / p_ent_f)
                    d5_net40 = float(raw_r_es - FEE_40) * w_new
                    d5_hit = 1
                    d5_delta_pct = round((d5_net40 - float(tr_n["net_ret_40"])) * 100.0, 2)
                    break

        # CS-37 (K-222) Scale-Covariant E5a (1D: S0=21/parent=144, 4H: S0=5/parent=34, 0.55*sigma(S0), 1.0*S0)
        sc_chased = 0
        sc_scale_h = 0
        sc_stop_px = 0.0
        sc_hit = 0
        sc_delta_pct = 0.0
        if ii_en >= 0 and w_new > 0.0 and ex_s > es + 60:
            sc_cand_s = 0
            sc_parent_pos = float("nan")
            sc_pre_sig = float("nan")
            sc_sig_val = float("nan")
            if slv_name in ("1D_C1", "1D_S1"):
                sc_cand_s = 21
                sc_parent_pos = float(d_val * pos144_raw[ii_en])
                sc_pre_sig = float(d_val * pre_sig21_raw[ii_en]) if ii_en >= 21 else float("nan")
                sc_sig_val = float(sig21[ii_en])
            elif slv_name == "4H_R3":
                sc_cand_s = 5
                sc_parent_pos = float(d_val * pos34_raw[ii_en])
                sc_pre_sig = float(d_val * pre_sig5_raw[ii_en]) if ii_en >= 5 else float("nan")
                sc_sig_val = float(sig5[ii_en])
            if (
                sc_cand_s > 0
                and np.isfinite(sc_parent_pos) and sc_parent_pos >= 1.00
                and np.isfinite(sc_pre_sig) and sc_pre_sig >= 0.65
                and np.isfinite(sc_sig_val) and sc_sig_val > 1e-8
            ):
                sc_chased = 1
                sc_scale_h = sc_cand_s
                p_ent_f = float(t["p_ent"])
                lp_ent_f = math.log(max(p_ent_f, 1e-12))
                sc_stp_log = lp_ent_f - float(d_val) * 0.55 * sc_sig_val
                sc_stop_px = round(math.exp(sc_stp_log), 2)
                sc_end_w = min(ex_s, es + int(sc_cand_s) * 3600)
                i0_sc = int(np.searchsorted(ts_1m_sec, es, side="left"))
                i1_sc = int(np.searchsorted(ts_1m_sec, sc_end_w, side="left"))
                for mm in range(i0_sc, i1_sc):
                    hit_sc = (ll_1m[mm] <= sc_stp_log) if d_val == 1 else (lh_1m[mm] >= sc_stp_log)
                    if hit_sc:
                        h_px_sc = min(float(o_1m[mm]), math.exp(sc_stp_log)) if d_val == 1 else max(float(o_1m[mm]), math.exp(sc_stp_log))
                        raw_r_sc = ((h_px_sc - p_ent_f) / p_ent_f) if d_val == 1 else ((p_ent_f - h_px_sc) / p_ent_f)
                        sc_net40 = float(raw_r_sc - FEE_40) * w_new
                        sc_hit = 1
                        sc_delta_pct = round((sc_net40 - float(tr_n["net_ret_40"])) * 100.0, 2)
                        break

        meta_by_pid[pid] = {
            "side_int": d_val,
            "sleeve": slv_name,
            "v4_mult": v4_mult,
            "f6_mult": f6_mult,
            "mfe_pct": max(0.0, mfe * 100.0),
            "h1_pos144": h1_p144,
            "h1_pre24_atr": h1_pr24,
            "h1_sq144": h1_sq,
            "reason_detail": rs_clean,
            "is_d5_chased": is_d5_chased,
            "d5_stop_px": d5_stop_px,
            "d5_hit": d5_hit,
            "d5_delta_pct": d5_delta_pct,
            "sc_chased": sc_chased,
            "sc_scale_h": sc_scale_h,
            "sc_stop_px": sc_stop_px,
            "sc_hit": sc_hit,
            "sc_delta_pct": sc_delta_pct,
        }

        if profile == "CS35_V6":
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
                    "h_idx": h,
                    "h_close_sec": int(ts_1h_close[h]),
                    "sigma_k": sv,
                    "lc_h": float(lc[h]),
                    "sq144": float(sq144[h]),
                    "rw_room_dir": rw_dir,
                    "z_fast_dir": float(d_val) * float(z_fast_gap[h]),
                })
            snaps[pid] = sl_list

    if profile == "CS35_V6":
        legs_out: list[dict[str, Any]] = []
        for t in tb_v4:
            pid = int(t["parent_id"])
            legs_out.extend(
                exp250.replay_trade_1m_regime_exit(
                    t, pid, snaps[pid], ts_1m_sec, o_1m, lh_1m, ll_1m,
                    use_rw_lock=True, rw_sq_thr=0.50, rw_unr_gate=1.5, rw_lock_frac=0.35,
                    use_vrebound_lock=True, vr_mfe_gate=2.5, vr_retrace_frac=0.45, vr_lock_frac=0.50,
                )
            )
    else:
        legs_out = tb_v4

    ev = exp248._eval_portfolio_1m_parent_safe(legs_out, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    print(f"Parity {profile}: PF40={ev['pf40']} Tot40={ev['tot40']}% 1mDD={ev['mdd_1m']}% Cal={ev['calmar']} B26Cal={ev['b26_calmar']}")

    # Aggregate parent trades for clean CSV rows (1 row per parent trade; keeps lock tags)
    by_pid: dict[int, list[dict[str, Any]]] = {}
    for lg in legs_out:
        by_pid.setdefault(int(lg["parent_id"]), []).append(lg)

    trade_rows_for_overlap: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    n_win = n_loss = n_gb = 0
    n_chased_1d = n_d5_hit = 0
    n_sc_ch1d = n_sc_hit1d = n_sc_ch4h = n_sc_hit4h = 0

    max_pre_ho_sec = int(pd.Timestamp("2026-03-31 23:59:00", tz="UTC").timestamp())
    for pid in sorted(by_pid.keys()):
        lgs = by_pid[pid]
        mt = meta_by_pid[pid]
        ent_sec = int(lgs[0]["entry_sec"])
        raw_ex_sec = max(int(x["exit_sec"]) for x in lgs)
        # End-of-sample MTM closes on 2026-03-31 23:59 bar whose close boundary is 2026-04-01 00:00:00Z;
        # clamp display timestamp to 23:59 so every emitted row satisfies strict `< 2026.04.01 00:00`.
        ex_sec = min(raw_ex_sec, max_pre_ho_sec) if raw_ex_sec == max_pre_ho_sec + 60 else raw_ex_sec
        ent_utc = _fmt_utc_mt5(ent_sec)
        ex_utc = _fmt_utc_mt5(ex_sec)
        assert ent_utc < HOLDOUT_CUT_STR and ex_utc < HOLDOUT_CUT_STR, f"Holdout breach: {ent_utc} / {ex_utc}"

        net40_pct = 100.0 * sum(float(x["net_ret_40"]) for x in lgs)
        w_tot = sum(float(x["weight"]) for x in lgs)
        last_lg = max(lgs, key=lambda z: int(z["exit_sec"]))
        tags = "+".join(sorted({str(x.get("exit_tag", "orig")) for x in lgs}))
        mfe_pct = float(mt["mfe_pct"])

        if net40_pct > 0.0:
            outcome = "WIN"
            n_win += 1
        elif mfe_pct >= 5.0:
            outcome = "GIVEBACK"
            n_gb += 1
        else:
            outcome = "LOSS"
            n_loss += 1

        if mt["is_d5_chased"]:
            n_chased_1d += 1
        if mt["d5_hit"]:
            n_d5_hit += 1
        if mt["sc_chased"] == 1:
            if mt["sc_scale_h"] == 21:
                n_sc_ch1d += 1
                if mt["sc_hit"] == 1:
                    n_sc_hit1d += 1
            elif mt["sc_scale_h"] == 5:
                n_sc_ch4h += 1
                if mt["sc_hit"] == 1:
                    n_sc_hit4h += 1
        trade_rows_for_overlap.append({"entry_sec": ent_sec, "exit_sec": ex_sec, "side_int": mt["side_int"]})
        csv_rows.append({
            "kind": "TRADE",
            "entry_utc": ent_utc,
            "exit_utc": ex_utc,
            "side": mt["side_int"],
            "sleeve": mt["sleeve"],
            "entry_px": round(float(lgs[0]["p_ent"]), 2),
            "exit_px": round(float(last_lg["p_ex"]), 2),
            "net40_pct": round(net40_pct, 2),
            "mfe_pct": round(mfe_pct, 2),
            "weight": round(w_tot, 3),
            "v4_mult": round(float(mt["v4_mult"]), 2),
            "f6_mult": round(float(mt["f6_mult"]), 2),
            "exit_tag": tags,
            "outcome": outcome,
            "h1_pos144": mt["h1_pos144"],
            "h1_pre24_atr": mt["h1_pre24_atr"],
            "h1_sq144": mt["h1_sq144"],
            "reason_detail": mt["reason_detail"],
            "d5_stop_px": mt["d5_stop_px"],
            "d5_hit": mt["d5_hit"],
            "d5_delta_pct": mt["d5_delta_pct"],
            "sc_chased": mt["sc_chased"],
            "sc_scale_h": mt["sc_scale_h"],
            "sc_stop_px": mt["sc_stop_px"],
            "sc_hit": mt["sc_hit"],
            "sc_delta_pct": mt["sc_delta_pct"],
        })

    missed_rows = detect_missed_ideal_entries(
        ts_1h_open, lc, lh, ll, trade_rows_for_overlap,
        horizon=168, ideal_move_pct=ideal_move_pct, max_adverse_frac=max_adverse_frac,
        pos144=pos144_raw, pre24_atr=pre24_atr_raw, sq144=sq144,
    )
    csv_rows.extend(missed_rows)
    csv_rows.sort(key=lambda r: r["entry_utc"])

    fieldnames = [
        "kind", "entry_utc", "exit_utc", "side", "sleeve",
        "entry_px", "exit_px", "net40_pct", "mfe_pct",
        "weight", "v4_mult", "f6_mult", "exit_tag", "outcome",
        "h1_pos144", "h1_pre24_atr", "h1_sq144", "reason_detail",
        "d5_stop_px", "d5_hit", "d5_delta_pct",
        "sc_chased", "sc_scale_h", "sc_stop_px", "sc_hit", "sc_delta_pct",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in csv_rows:
            assert row["entry_utc"] < HOLDOUT_CUT_STR and row["exit_utc"] < HOLDOUT_CUT_STR
            writer.writerow(row)

    max_utc = max((r["exit_utc"] for r in csv_rows), default="N/A")
    stats_out = {
        "profile": profile,
        "out_path": str(out_path),
        "n_trades": len(trade_rows_for_overlap),
        "wins": n_win,
        "losses": n_loss,
        "givebacks": n_gb,
        "missed_ideal": len(missed_rows),
        "chased_1d": n_chased_1d,
        "d5_hit": n_d5_hit,
        "sc_chased_1d": n_sc_ch1d,
        "sc_hit_1d": n_sc_hit1d,
        "sc_chased_4h": n_sc_ch4h,
        "sc_hit_4h": n_sc_hit4h,
        "total_rows": len(csv_rows),
        "max_utc": max_utc,
        "pf40": ev["pf40"],
        "tot40": ev["tot40"],
        "elapsed_s": round(time.time() - t0_all, 1),
    }
    print(f"Exported: {stats_out}")
    return stats_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Export pre-Holdout CS-35 + Missed Ideal review CSV for MT5")
    parser.add_argument("--profile", choices=("CS35_V4", "CS35_V6"), default="CS35_V4")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--ideal-move-pct", type=float, default=12.0)
    parser.add_argument("--max-adverse-frac", type=float, default=0.35)
    args = parser.parse_args()
    export_cs35_review(
        profile=args.profile,
        out_path=args.out,
        ideal_move_pct=float(args.ideal_move_pct),
        max_adverse_frac=float(args.max_adverse_frac),
    )


if __name__ == "__main__":
    main()
