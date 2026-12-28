#!/usr/bin/env python3
"""CS-37 (Issue #264): High-Resolution (1M/1H) Fractal Retest vs Breakdown Anatomy
& Scale-Covariant MTF Envelope Reformulation.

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


exp171 = _load_mod("exp171_cs37", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp196 = _load_mod("exp196_cs37", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
exp236 = _load_mod("exp236_cs37", "03_KNOWLEDGE/experiments/236-cs28-sitpyr-fast-s3-surgical-audit/run.py")
exp244 = _load_mod("exp244_cs37", "03_KNOWLEDGE/experiments/244-cs32-2branch-iterative-zlema-and-ignition-audit/run.py")
exp246 = _load_mod("exp246_cs37", "03_KNOWLEDGE/experiments/246-cs33-rw-price-filter-constrained-i2-cone-and-2d-bp-barrier/run.py")
exp248 = _load_mod("exp248_cs37", "03_KNOWLEDGE/experiments/248-cs34-in-trade-dynamic-exit-s2d-i2-cone/run.py")
exp250 = _load_mod("exp250_cs37", "03_KNOWLEDGE/experiments/250-cs35-vol-regime-role-switch-and-roundtrip-guard/run.py")

FEE_40 = float(exp196.FEE_40)
FEE_60 = float(exp196.FEE_60)
STATIC_Q80_STUDT35 = 0.48  # Student-t df=3.5 80% half-width (CS-33 / MT5 Phase 5.1)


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


def replay_1m_log_envelope_stop(
    trade: dict[str, Any],
    parent_id: int,
    bound_log: float,
    active_hours: float,
    ts_1m_sec: np.ndarray,
    o_1m: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    *,
    fav_exit_log: float | None = None,
    tag: str = "env_stp",
) -> list[dict[str, Any]]:
    """Strictly causal, exact log-dual-symmetric 1m log-envelope invalidation replay.
    If fav_exit_log is set, the early danger window closes structurally once
    favorable excursion reaches +fav_exit_log.
    """
    ent_sec = int(trade["entry_sec"])
    ex_sec = int(trade["exit_sec"])
    d_val = 1 if trade["side"] == "long" else -1
    p_ent = float(trade["p_ent"])
    w_tot = float(trade["weight"])
    lp_ent = math.log(max(p_ent, 1e-12))

    if w_tot <= 0.0 or not (np.isfinite(bound_log) and bound_log > 1e-8) or ex_sec <= ent_sec + 60:
        return [{**trade, "parent_id": parent_id, "exit_tag": "orig"}]

    end_w = min(ex_sec, ent_sec + int(round(active_hours * 3600.0)))
    i0 = int(np.searchsorted(ts_1m_sec, ent_sec, side="left"))
    i1 = int(np.searchsorted(ts_1m_sec, end_w, side="left"))
    stp_log = lp_ent - float(d_val) * float(bound_log)
    fav_log = (lp_ent + float(d_val) * float(fav_exit_log)) if (fav_exit_log is not None and fav_exit_log > 0.0) else None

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
                "exit_tag": tag,
            }]
        if fav_log is not None:
            escaped = (lh_1m[m] >= fav_log) if d_val == 1 else (ll_1m[m] <= fav_log)
            if escaped:
                break
    return [{**trade, "parent_id": parent_id, "exit_tag": "orig"}]


def replay_1h_zlema_close_break(
    trade: dict[str, Any],
    parent_id: int,
    z_arr: np.ndarray,
    active_hours: float,
    ts_1h_close: np.ndarray,
    lc_1h: np.ndarray,
    ts_1m_sec: np.ndarray,
    o_1m: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    *,
    outer_bound_log: float | None = None,
) -> list[dict[str, Any]]:
    """Strictly causal, exact log-dual-symmetric 1H ZLEMA CLOSE_BREAK replay
    (executes at next 1m open strictly after the breaking 1H close; optional
    1m outer safety envelope runs simultaneously).
    """
    ent_sec = int(trade["entry_sec"])
    ex_sec = int(trade["exit_sec"])
    d_val = 1 if trade["side"] == "long" else -1
    p_ent = float(trade["p_ent"])
    w_tot = float(trade["weight"])
    lp_ent = math.log(max(p_ent, 1e-12))

    if w_tot <= 0.0 or ex_sec <= ent_sec + 60:
        return [{**trade, "parent_id": parent_id, "exit_tag": "orig"}]

    end_w = min(ex_sec, ent_sec + int(round(active_hours * 3600.0)))
    h0 = int(np.searchsorted(ts_1h_close, ent_sec, side="right"))
    h1 = int(np.searchsorted(ts_1h_close, end_w, side="right"))
    # Earliest 1H close-break execution timestamp
    cb_sec = -1
    cb_px = 0.0
    for h in range(h0, min(h1, len(ts_1h_close))):
        zv = float(z_arr[h])
        cv = float(lc_1h[h])
        if not (np.isfinite(zv) and np.isfinite(cv)):
            continue
        if float(d_val) * (cv - zv) < 0.0:
            hc = int(ts_1h_close[h])
            m_cb = int(np.searchsorted(ts_1m_sec, hc, side="left"))
            if m_cb < len(ts_1m_sec) and int(ts_1m_sec[m_cb]) < ex_sec:
                cb_sec = int(ts_1m_sec[m_cb])
                cb_px = float(o_1m[m_cb])
            break

    # Optional outer 1m envelope (must beat cb_sec if earlier)
    env_sec = -1
    env_px = 0.0
    if outer_bound_log is not None and np.isfinite(outer_bound_log) and outer_bound_log > 1e-8:
        i0 = int(np.searchsorted(ts_1m_sec, ent_sec, side="left"))
        lim_sec = min(end_w, cb_sec) if cb_sec > 0 else end_w
        i1 = int(np.searchsorted(ts_1m_sec, lim_sec, side="left"))
        stp_log = lp_ent - float(d_val) * float(outer_bound_log)
        for m in range(i0, i1):
            hit = (ll_1m[m] <= stp_log) if d_val == 1 else (lh_1m[m] >= stp_log)
            if hit:
                env_sec = int(ts_1m_sec[m]) + 60
                env_px = min(float(o_1m[m]), math.exp(stp_log)) if d_val == 1 else max(float(o_1m[m]), math.exp(stp_log))
                break

    if env_sec > 0 and (cb_sec < 0 or env_sec <= cb_sec):
        raw_r = ((env_px - p_ent) / p_ent) if d_val == 1 else ((p_ent - env_px) / p_ent)
        return [{
            **trade, "parent_id": parent_id, "exit_sec": env_sec, "p_ex": float(env_px),
            "weight": w_tot, "gross_ret": float(raw_r),
            "net_ret_40": float(raw_r - FEE_40) * w_tot,
            "net_ret_60": float(raw_r - FEE_60) * w_tot,
            "exit_tag": "env_outer",
        }]
    if cb_sec > 0:
        raw_r = ((cb_px - p_ent) / p_ent) if d_val == 1 else ((p_ent - cb_px) / p_ent)
        return [{
            **trade, "parent_id": parent_id, "exit_sec": cb_sec, "p_ex": float(cb_px),
            "weight": w_tot, "gross_ret": float(raw_r),
            "net_ret_40": float(raw_r - FEE_40) * w_tot,
            "net_ret_60": float(raw_r - FEE_60) * w_tot,
            "exit_tag": "z_closebrk",
        }]
    return [{**trade, "parent_id": parent_id, "exit_tag": "orig"}]


def _q_summary(vals: list[float]) -> dict[str, Any]:
    arr = np.array([v for v in vals if np.isfinite(v)], dtype=float)
    if len(arr) == 0:
        return {"n": 0, "mean": None, "median": None, "q25": None, "q75": None}
    return {
        "n": int(len(arr)),
        "mean": round(float(np.mean(arr)), 3),
        "median": round(float(np.median(arr)), 3),
        "q25": round(float(np.percentile(arr, 25)), 3),
        "q75": round(float(np.percentile(arr, 75)), 3),
    }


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
    lc_1m = np.log(np.maximum(c_1m, 1e-12))
    i_b2_1m = int(np.searchsorted(ts_1m_sec, int(pd.Timestamp(WF_DEV_BLOCKS[1][1], tz="UTC").timestamp()), side="left"))

    tr_c3 = cs28["trades"]["CS28_C3_Plus_FastS3Damp"]
    tr_p0 = cs28["trades"]["CS28_P2_Pure0_Lap12_Plus_FastS3Damp"]

    solve_ks = (3, 4, 5, 6, 7, 8, 9)
    eval_ks = solve_ks[:-1]
    pair_ks = tuple(range(2, 13))
    H_max = 144

    print("[2/6] Building Pure-ZLEMA ladder, causal S2-C I2* cones & CS35_V4/V6/P0/D5 baselines...")
    z_lad = compute_zlema_sr_ladder(df_1h, ladder=ZLEMA_ULTRA_LADDER)
    z_pair = compute_zlema_pair_ladder(z_lad, pair_ks=pair_ks)
    enh_by_k = {k: exp244.compute_enhanced_bb_afs_stoch_k(k, z_lad, z_pair, sr_lad) for k in solve_ks}
    X_vol = {k: exp246.build_even_vol_features(k, z_lad, z_pair, sr_lad, enh_by_k[k]) for k in eval_ks}
    lc = z_lad["lc"]
    lh_1h = np.log(np.maximum(df_1h["high"].to_numpy(float), 1e-12))
    ll_1h = np.log(np.maximum(df_1h["low"].to_numpy(float), 1e-12))

    z8 = z_lad["scales"][8]["z"] if 8 in z_lad["scales"] else compute_zlema_log(lc, 8)
    z13 = z_lad["scales"][13]["z"]
    z21 = z_lad["scales"][21]["z"]
    z34 = z_lad["scales"][34]["z"]
    z55 = z_lad["scales"][55]["z"]
    z_map = {13: z13, 21: z21, 34: z34, 55: z55}
    v8 = np.diff(z8, prepend=np.nan)
    os144 = z_pair[7]["order_sign"].astype(float)
    z_fast_gap = z13 - z21
    sq144 = sr_lad["scales"][144]["sq_pct"]
    pos144 = sr_lad["scales"][144]["pos"]
    atr21_1h = sr_lad["scales"][21]["atr_s"]

    # Scale-covariant sigma_s and dimensionless pre-move arrays
    def _sigma_s(S: int) -> np.ndarray:
        return math.sqrt(float(S)) * sr_lad["scales"][S]["atr_s"]

    sig_5 = _sigma_s(5)
    sig_8 = _sigma_s(8)
    sig_21 = _sigma_s(21)
    zsig_21 = z_lad["scales"][21]["sigma"].astype(float)

    def _pre_move_sigma(S: int) -> np.ndarray:
        arr = np.full(n_1h, np.nan, dtype=float)
        sig = _sigma_s(S)
        arr[S:] = (lc[S:] - lc[:-S]) / np.maximum(sig[S:], 1e-8)
        return arr

    pre24_atr = np.full(n_1h, np.nan, dtype=float)
    pre24_atr[24:] = (lc[24:] - lc[:-24]) / np.maximum(atr21_1h[24:], 1e-8)
    pre_sig_5 = _pre_move_sigma(5)
    pre_sig_8 = _pre_move_sigma(8)
    pre_sig_21 = _pre_move_sigma(21)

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

    def _causal_s2c_q80_log(ii: int, k_idx: int, use_i2: bool) -> float:
        S_k = int(ZLEMA_ULTRA_LADDER[k_idx])
        sv = float(z_lad["scales"][S_k]["sigma"][ii]) if ii >= 0 else float("nan")
        if not (np.isfinite(sv) and sv > 1e-8):
            return float("nan")
        b_i = int(blk_id[ii]) if ii >= 0 else 1
        if use_i2 and ii >= 400 and b_i >= 2 and b_i in vol_models_by_blk and k_idx in vol_models_by_blk[b_i]:
            xv = X_vol[k_idx][ii]
            if np.all(np.isfinite(xv)):
                sc_v, reg_v, cal_q80, _ = vol_models_by_blk[b_i][k_idx]
                pred_raw = float(np.exp(np.clip(reg_v.predict(sc_v.transform(xv[None, :]))[0], -3.0, 2.0)))
                return float(pred_raw * cal_q80 * sv)
        return float(STATIC_Q80_STUDT35 * sv)

    det_cache: dict[int, dict[str, Any]] = {}

    def _get_det(ti: int) -> dict[str, Any]:
        if ti not in det_cache:
            det_cache[ti] = compute_rw_price_deterministic_ladder(z_lad, z_pair, solve_ks, ti, horizon_max=H_max)
        return det_cache[ti]

    def _prep_v4(tr_list: list[dict[str, Any]], use_i2: bool):
        out_tr: list[dict[str, Any]] = []
        meta: dict[int, dict[str, Any]] = {}
        snaps: dict[int, list[dict[str, Any]]] = {}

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

            meta[pid] = {
                "sleeve": slv,
                "blk": b_en,
                "d_val": d_val,
                "ii_en": ii_en,
                "entry_date": pd.Timestamp(es, unit="s", tz="UTC").strftime("%Y-%m-%d"),
                "h1_pos144": float(d_val * pos144[ii_en]) if ii_en >= 0 else float("nan"),
                "h1_pre24_atr": float(d_val * pre24_atr[ii_en]) if ii_en >= 24 else float("nan"),
                "atr21_1h": float(atr21_1h[ii_en]) if ii_en >= 0 else float("nan"),
                "sig21": float(sig_21[ii_en]) if ii_en >= 0 else float("nan"),
                "zsig21": float(zsig_21[ii_en]) if ii_en >= 0 else float("nan"),
                "pre_sig21": float(d_val * pre_sig_21[ii_en]) if ii_en >= 21 else float("nan"),
                "pos34": float(d_val * sr_lad["scales"][34]["pos"][ii_en]) if ii_en >= 0 else float("nan"),
                "pos55": float(d_val * sr_lad["scales"][55]["pos"][ii_en]) if ii_en >= 0 else float("nan"),
                "sig5": float(sig_5[ii_en]) if ii_en >= 0 else float("nan"),
                "sig8": float(sig_8[ii_en]) if ii_en >= 0 else float("nan"),
                "pre_sig5": float(d_val * pre_sig_5[ii_en]) if ii_en >= 5 else float("nan"),
                "pre_sig8": float(d_val * pre_sig_8[ii_en]) if ii_en >= 8 else float("nan"),
                "cone_q80_21": _causal_s2c_q80_log(ii_en, 3, use_i2=use_i2),
                "net40_pct": float(tr_n["net_ret_40"] * 100.0),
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
    tb_p0_v4, meta_p0, _ = _prep_v4(tr_p0, use_i2=False)

    ev_v4 = exp248._eval_portfolio_1m_parent_safe(tb_v4, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    ev_p0_v4 = exp248._eval_portfolio_1m_parent_safe(tb_p0_v4, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    assert abs(ev_v4["pf40"] - 3.96) <= 0.02 and abs(ev_v4["tot40"] - 166.33) <= 0.15
    assert abs(ev_p0_v4["pf40"] - 3.32) <= 0.02 and abs(ev_p0_v4["tot40"] - 147.34) <= 0.15

    legs_v6_base = []
    for t in tb_v4:
        pid = int(t["parent_id"])
        legs_v6_base.extend(exp250.replay_trade_1m_regime_exit(
            t, pid, snaps_v4[pid], ts_1m_sec, o_1m, lh_1m, ll_1m,
            use_rw_lock=True, rw_sq_thr=0.50, rw_unr_gate=1.5, rw_lock_frac=0.35,
            use_vrebound_lock=True, vr_mfe_gate=2.5, vr_retrace_frac=0.45, vr_lock_frac=0.50,
        ))
    ev_v6 = exp248._eval_portfolio_1m_parent_safe(legs_v6_base, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    assert abs(ev_v6["pf40"] - 3.57) <= 0.02 and abs(ev_v6["tot40"] - 143.59) <= 0.15

    # CS-36 D5 reference parity (fixed 48h, 2.5 ATR)
    legs_d5_ref = []
    for t in tb_v4:
        pid = int(t["parent_id"])
        m = meta_v4[pid]
        if m["sleeve"] in ("1D_C1", "1D_S1") and np.isfinite(m["h1_pos144"]) and m["h1_pos144"] >= 1.0 and np.isfinite(m["h1_pre24_atr"]) and m["h1_pre24_atr"] >= 3.0:
            legs_d5_ref.extend(replay_1m_log_envelope_stop(t, pid, 2.5 * m["atr21_1h"], 48.0, ts_1m_sec, o_1m, lh_1m, ll_1m, tag="d5_ref"))
        else:
            legs_d5_ref.append(t)
    ev_d5_ref = exp248._eval_portfolio_1m_parent_safe(legs_d5_ref, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    print(f"  Parity V4: PF={ev_v4['pf40']:.2f} Tot={ev_v4['tot40']:+.2f}% | V6: PF={ev_v6['pf40']:.2f} Tot={ev_v6['tot40']:+.2f}% | P0: PF={ev_p0_v4['pf40']:.2f} | D5ref: PF={ev_d5_ref['pf40']:.2f} Tot={ev_d5_ref['tot40']:+.2f}%")
    assert abs(ev_d5_ref["pf40"] - 4.72) <= 0.02 and abs(ev_d5_ref["tot40"] - 174.16) <= 0.15

    # ==========================================================================
    # [3/6] H1: High-Resolution (1M/1H) Fractal Anatomy of Chased 1D (n=65)
    # ==========================================================================
    print("[3/6] Running H1 (1M/1H Fractal Retest vs Breakdown Anatomy on 65 Chased 1D Legs)...")
    chased_records: list[dict[str, Any]] = []
    for t in tb_v4:
        pid = int(t["parent_id"])
        m = meta_v4[pid]
        if m["sleeve"] not in ("1D_C1", "1D_S1"):
            continue
        if not (np.isfinite(m["h1_pos144"]) and m["h1_pos144"] >= 1.0 and np.isfinite(m["h1_pre24_atr"]) and m["h1_pre24_atr"] >= 3.0):
            continue
        atr = m["atr21_1h"]
        sig21 = m["sig21"]
        q80 = m["cone_q80_21"]
        if not (np.isfinite(atr) and atr > 1e-8):
            continue

        es, ex_s = int(t["entry_sec"]), int(t["exit_sec"])
        d_val = int(m["d_val"])
        lpe = math.log(max(float(t["p_ent"]), 1e-12))
        end_48 = min(ex_s, es + 48 * 3600)
        i0 = int(np.searchsorted(ts_1m_sec, es, side="left"))
        i1 = int(np.searchsorted(ts_1m_sec, end_48, side="left"))
        if i1 <= i0:
            continue

        if d_val == 1:
            adv_arr = lpe - ll_1m[i0:i1]
        else:
            adv_arr = lh_1m[i0:i1] - lpe
        mae_idx_rel = int(np.argmax(adv_arr))
        mae_log = max(0.0, float(adv_arr[mae_idx_rel]))
        mae_atr = mae_log / atr
        t_mae_h = (int(ts_1m_sec[i0 + mae_idx_rel]) - es) / 3600.0

        # First 1.5 ATR & 2.5 ATR hit timestamps and 1m microstructure
        h15_idx = np.flatnonzero(adv_arr >= 1.5 * atr)
        h25_idx = np.flatnonzero(adv_arr >= 2.5 * atr)
        t_h25_h = ((int(ts_1m_sec[i0 + int(h25_idx[0])]) - es) / 3600.0) if len(h25_idx) else float("nan")
        m1_eff_15 = float("nan")
        m1_rec_60 = float("nan")
        m1_rec_240 = float("nan")
        if len(h15_idx):
            k15 = int(h15_idx[0])
            if k15 >= 5:
                seg = lc_1m[i0 : i0 + k15 + 1]
                path_len = float(np.sum(np.abs(np.diff(seg))))
                if path_len > 1e-12:
                    m1_eff_15 = abs(float(seg[-1] - seg[0])) / path_len
            m15_g = i0 + k15
            if m15_g + 60 < len(lc_1m):
                m1_rec_60 = float(d_val) * float(lc_1m[m15_g + 60] - lc_1m[m15_g]) / atr
            if m15_g + 240 < len(lc_1m):
                m1_rec_240 = float(d_val) * float(lc_1m[m15_g + 240] - lc_1m[m15_g]) / atr

        # High-res 1H ZLEMA support mechanics during first 24h (or up to exit)
        end_24 = min(ex_s, es + 24 * 3600)
        h0 = int(np.searchsorted(ts_1h_close, es, side="right"))
        h1 = min(len(ts_1h_close), int(np.searchsorted(ts_1h_close, end_24, side="right")))
        z21_touch = z21_wick = z21_cb = z55_cb = False
        os_flip_13_21 = os_flip_21_34 = False
        for h in range(h0, h1):
            zv21 = float(z21[h])
            zv55 = float(z55[h])
            if np.isfinite(zv21):
                touched = (ll_1h[h] <= zv21) if d_val == 1 else (lh_1h[h] >= zv21)
                cb = (float(d_val) * (float(lc[h]) - zv21) < 0.0)
                if touched:
                    z21_touch = True
                if cb:
                    z21_cb = True
            if np.isfinite(zv55) and (float(d_val) * (float(lc[h]) - zv55) < 0.0):
                z55_cb = True
            if float(d_val) * float(z_pair[2]["order_sign"][h]) < 0.0:
                os_flip_13_21 = True
            if float(d_val) * float(z_pair[3]["order_sign"][h]) < 0.0:
                os_flip_21_34 = True
        if z21_touch and not z21_cb:
            z21_wick = True

        band = "BandA_CleanRun" if mae_atr < 1.5 else ("BandB_ShallowRetest" if mae_atr < 2.5 else "BandC_OuterBreach")
        chased_records.append({
            "entry_date": m["entry_date"],
            "sleeve": m["sleeve"],
            "side": str(t["side"]),
            "blk": int(m["blk"]),
            "band": band,
            "net40_pct": round(float(m["net40_pct"]), 2),
            "mae_48h_atr": round(mae_atr, 3),
            "mae_over_sig21": round(mae_log / sig21, 3) if (np.isfinite(sig21) and sig21 > 1e-8) else None,
            "mae_over_q80": round(mae_log / q80, 3) if (np.isfinite(q80) and q80 > 1e-8) else None,
            "t_mae_h": round(t_mae_h, 2),
            "t_h25_h": round(t_h25_h, 2) if np.isfinite(t_h25_h) else None,
            "z21_touch": int(z21_touch),
            "z21_wick_reclaim": int(z21_wick),
            "z21_close_break": int(z21_cb),
            "z55_close_break": int(z55_cb),
            "os_flip_13_21": int(os_flip_13_21),
            "os_flip_21_34": int(os_flip_21_34),
            "m1_eff_15": round(m1_eff_15, 3) if np.isfinite(m1_eff_15) else None,
            "m1_rec_60_atr": round(m1_rec_60, 3) if np.isfinite(m1_rec_60) else None,
            "m1_rec_240_atr": round(m1_rec_240, 3) if np.isfinite(m1_rec_240) else None,
        })

    h1_bands: dict[str, Any] = {}
    for bn in ("BandA_CleanRun", "BandB_ShallowRetest", "BandC_OuterBreach"):
        rows = [r for r in chased_records if r["band"] == bn]
        n_b = len(rows)
        uniq_d = len({r["entry_date"] for r in rows})
        t_maes = [r["t_mae_h"] for r in rows]
        t_h25s = [r["t_h25_h"] for r in rows if r["t_h25_h"] is not None]
        q80s = [r["mae_over_q80"] for r in rows if r["mae_over_q80"] is not None]
        h1_bands[bn] = {
            "n_legs": n_b,
            "n_unique_dates": uniq_d,
            "sum_net40_pct": round(sum(r["net40_pct"] for r in rows), 2),
            "mean_net40_pct": round(float(np.mean([r["net40_pct"] for r in rows])), 3) if n_b else 0.0,
            "wr_pct": round(100.0 * float(np.mean([r["net40_pct"] > 0 for r in rows])), 1) if n_b else 0.0,
            "n_big_win_ge2": sum(1 for r in rows if r["net40_pct"] >= 2.0),
            "n_loss_or_gb": sum(1 for r in rows if r["net40_pct"] <= 0.0),
            "t_mae_h": _q_summary(t_maes),
            "t_mae_le_21h_pct": round(100.0 * float(np.mean([x <= 21.0 for x in t_maes])), 1) if n_b else 0.0,
            "t_mae_le_24h_pct": round(100.0 * float(np.mean([x <= 24.0 for x in t_maes])), 1) if n_b else 0.0,
            "t_mae_le_36h_pct": round(100.0 * float(np.mean([x <= 36.0 for x in t_maes])), 1) if n_b else 0.0,
            "t_h25_h": _q_summary(t_h25s),
            "t_h25_le_21h_pct": round(100.0 * float(np.mean([x <= 21.0 for x in t_h25s])), 1) if t_h25s else None,
            "t_h25_le_24h_pct": round(100.0 * float(np.mean([x <= 24.0 for x in t_h25s])), 1) if t_h25s else None,
            "z21_touch_pct": round(100.0 * float(np.mean([r["z21_touch"] for r in rows])), 1) if n_b else 0.0,
            "z21_wick_reclaim_pct": round(100.0 * float(np.mean([r["z21_wick_reclaim"] for r in rows])), 1) if n_b else 0.0,
            "z21_close_break_pct": round(100.0 * float(np.mean([r["z21_close_break"] for r in rows])), 1) if n_b else 0.0,
            "z55_close_break_pct": round(100.0 * float(np.mean([r["z55_close_break"] for r in rows])), 1) if n_b else 0.0,
            "os_flip_13_21_pct": round(100.0 * float(np.mean([r["os_flip_13_21"] for r in rows])), 1) if n_b else 0.0,
            "os_flip_21_34_pct": round(100.0 * float(np.mean([r["os_flip_21_34"] for r in rows])), 1) if n_b else 0.0,
            "m1_eff_15": _q_summary([r["m1_eff_15"] for r in rows if r["m1_eff_15"] is not None]),
            "m1_rec_60_atr": _q_summary([r["m1_rec_60_atr"] for r in rows if r["m1_rec_60_atr"] is not None]),
            "m1_rec_240_atr": _q_summary([r["m1_rec_240_atr"] for r in rows if r["m1_rec_240_atr"] is not None]),
            "mae_over_sig21": _q_summary([r["mae_over_sig21"] for r in rows if r["mae_over_sig21"] is not None]),
            "mae_over_q80": _q_summary(q80s),
            "breach_125q80_pct": round(100.0 * float(np.mean([x >= 1.25 for x in q80s])), 1) if q80s else 0.0,
        }
        print(f"  {bn:20s}: n={n_b:2d} ({uniq_d:2d}d) sum={h1_bands[bn]['sum_net40_pct']:+6.2f}% WR={h1_bands[bn]['wr_pct']:4.1f}% Z21_CB={h1_bands[bn]['z21_close_break_pct']:4.1f}% Z21_WR={h1_bands[bn]['z21_wick_reclaim_pct']:4.1f}% OSflip={h1_bands[bn]['os_flip_13_21_pct']:4.1f}% tMAE<=21h={h1_bands[bn]['t_mae_le_21h_pct']:4.1f}%")

    band_b_details = [r for r in chased_records if r["band"] == "BandB_ShallowRetest"]

    # ==========================================================================
    # [4/6] H2: Scale-Covariant MTF Envelope Variants (No Fixed 48h / 2.5 ATR)
    # ==========================================================================
    print("[4/6] Running H2 (Scale-Covariant MTF Envelope Variants E1..E6, exact 1m MTM)...")

    def _is_sc_chased(m: dict[str, Any], scope: str = "1D") -> bool:
        if scope == "1D":
            return bool(np.isfinite(m["h1_pos144"]) and m["h1_pos144"] >= 1.0 and np.isfinite(m["pre_sig21"]) and m["pre_sig21"] >= 0.65)
        if scope == "4H_S5":
            return bool(np.isfinite(m["pos34"]) and m["pos34"] >= 1.0 and np.isfinite(m["pre_sig5"]) and m["pre_sig5"] >= 0.65)
        if scope == "4H_S8":
            return bool(np.isfinite(m["pos55"]) and m["pos55"] >= 1.0 and np.isfinite(m["pre_sig8"]) and m["pre_sig8"] >= 0.65)
        return False

    def _build_env_variant(
        tb: list[dict[str, Any]],
        meta: dict[int, dict[str, Any]],
        *,
        kind: str,
        c_sig: float = 0.55,
        c_t: float = 1.00,
        cone_mult: float = 1.25,
        z_scale: int = 21,
        apply_1d: bool = True,
        apply_4h: str | None = None,  # None | "S5" | "S8"
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        out: list[dict[str, Any]] = []
        stats = {"chased_1d": 0, "hit_1d": 0, "chased_4h": 0, "hit_4h": 0}
        for t in tb:
            pid = int(t["parent_id"])
            m = meta[pid]
            is_1d = m["sleeve"] in ("1D_C1", "1D_S1")
            is_4h = (m["sleeve"] == "4H_R3")

            if is_1d and apply_1d and _is_sc_chased(m, "1D"):
                stats["chased_1d"] += 1
                win_h = c_t * 21.0
                if kind == "sigma":
                    res = replay_1m_log_envelope_stop(t, pid, c_sig * m["sig21"], win_h, ts_1m_sec, o_1m, lh_1m, ll_1m, tag="sc_sig")
                elif kind == "sigma_struct":
                    res = replay_1m_log_envelope_stop(t, pid, c_sig * m["sig21"], win_h, ts_1m_sec, o_1m, lh_1m, ll_1m, fav_exit_log=c_sig * m["sig21"], tag="sc_sig_st")
                elif kind == "cone":
                    res = replay_1m_log_envelope_stop(t, pid, cone_mult * m["cone_q80_21"], win_h, ts_1m_sec, o_1m, lh_1m, ll_1m, tag="sc_cone")
                elif kind == "close_break":
                    res = replay_1h_zlema_close_break(t, pid, z_map[z_scale], win_h, ts_1h_close, lc, ts_1m_sec, o_1m, lh_1m, ll_1m, outer_bound_log=None)
                elif kind == "dual_guard":
                    res = replay_1h_zlema_close_break(t, pid, z_map[z_scale], win_h, ts_1h_close, lc, ts_1m_sec, o_1m, lh_1m, ll_1m, outer_bound_log=0.65 * m["sig21"])
                else:
                    res = [t]
                if res[0].get("exit_tag", "orig") != "orig":
                    stats["hit_1d"] += 1
                out.extend(res)
            elif is_4h and apply_4h is not None and _is_sc_chased(m, f"4H_{apply_4h}"):
                stats["chased_4h"] += 1
                S_4h = 5.0 if apply_4h == "S5" else 8.0
                sig_4h = m["sig5"] if apply_4h == "S5" else m["sig8"]
                res = replay_1m_log_envelope_stop(t, pid, c_sig * sig_4h, c_t * S_4h, ts_1m_sec, o_1m, lh_1m, ll_1m, tag=f"sc4h_{apply_4h}")
                if res[0].get("exit_tag", "orig") != "orig":
                    stats["hit_4h"] += 1
                out.extend(res)
            else:
                out.append(t)
        return out, stats

    specs: list[tuple[str, dict[str, Any]]] = [
        ("CS37_E1_ScaleCov_SigmaBound", dict(kind="sigma", c_sig=0.55, c_t=1.00)),
        ("CS37_E1b_ScaleCov_StructEnd", dict(kind="sigma_struct", c_sig=0.55, c_t=1.00)),
        ("CS37_E2_Causal_S2C_ConeBound", dict(kind="cone", cone_mult=1.25, c_t=1.00)),
        ("CS37_E3_Zlema21_CloseBreak", dict(kind="close_break", z_scale=21, c_t=1.00)),
        ("CS37_E4_ZlemaCB_Plus_OuterEnv", dict(kind="dual_guard", z_scale=21, c_t=1.00)),
        ("CS37_E5a_CrossScale_1D_4HS5", dict(kind="sigma", c_sig=0.55, c_t=1.00, apply_1d=True, apply_4h="S5")),
        ("CS37_E5b_CrossScale_1D_4HS8", dict(kind="sigma", c_sig=0.55, c_t=1.00, apply_1d=True, apply_4h="S8")),
        ("CS37_E5_4HOnly_S5", dict(kind="sigma", c_sig=0.55, c_t=1.00, apply_1d=False, apply_4h="S5")),
    ]

    h2_res: dict[str, Any] = {
        "CS35_V4_Baseline": ev_v4,
        "CS36_D5_Fixed48h_2.5ATR": ev_d5_ref,
        "CS35_V6_Baseline": ev_v6,
    }
    h2_stats: dict[str, Any] = {}
    for vn, kw in specs:
        lgs, st = _build_env_variant(tb_v4, meta_v4, **kw)
        rs = exp248._eval_portfolio_1m_parent_safe(lgs, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
        h2_res[vn] = rs
        h2_stats[vn] = st
        print(f"  {vn:31s}: ch1D={st['chased_1d']:2d}({st['hit_1d']:2d}) ch4H={st['chased_4h']:2d}({st['hit_4h']:2d}) PF={rs['pf40']:.2f} Tot={rs['tot40']:+.2f}% Cal={rs['calmar']:.2f} B26Cal={rs['b26_calmar']:.2f} B4={rs['blocks_tot40']['B4']:+.2f}% Blk={rs['pos_blocks_of_6']}/6")

    best_e_cands = ("CS37_E1_ScaleCov_SigmaBound", "CS37_E1b_ScaleCov_StructEnd", "CS37_E2_Causal_S2C_ConeBound",
                    "CS37_E3_Zlema21_CloseBreak", "CS37_E4_ZlemaCB_Plus_OuterEnv", "CS37_E5a_CrossScale_1D_4HS5")
    best_e_name = max(best_e_cands, key=lambda k: (1 if h2_res[k]["pos_blocks_of_6"] == 6 else 0, h2_res[k]["b26_calmar"] + 0.5 * h2_res[k]["calmar"]))
    legs_e6, st_e6 = _build_env_variant(legs_v6_base, meta_v4, **dict(specs)[best_e_name])
    ev_e6 = exp248._eval_portfolio_1m_parent_safe(legs_e6, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    h2_res["CS37_E6_BestE_Plus_V6"] = ev_e6
    h2_stats["CS37_E6_BestE_Plus_V6"] = st_e6
    print(f"  Best E={best_e_name} -> E6(+V6): PF={ev_e6['pf40']:.2f} Tot={ev_e6['tot40']:+.2f}% DD={ev_e6['mdd_1m']:.2f}% Cal={ev_e6['calmar']:.2f} B26Cal={ev_e6['b26_calmar']:.2f} Blk={ev_e6['pos_blocks_of_6']}/6")

    # ==========================================================================
    # [5/6] H3: Strict Invariants, Pre-Reg 4x4 Plateaus & Zero-32f Transfer
    # ==========================================================================
    print("[5/6] Running H3 (Causality 0.0, Log-Dual Symmetry, 4x4 Plateaus & Pure0 Transfer)...")
    t_inv = 25000
    t_sh = t_inv + 300
    df_s = df_1h.iloc[: t_sh + 120].copy()
    df_s.iloc[t_sh:, :] *= 1.45
    sr_s = compute_scale_ladder_state(df_s, ladder=EXTENDED_CASCADE_LADDER, sigma_mode="covariant")
    z_s = compute_zlema_sr_ladder(df_s, ladder=ZLEMA_ULTRA_LADDER)
    lc_s = z_s["lc"]
    sig21_s = math.sqrt(21.0) * sr_s["scales"][21]["atr_s"]
    caus_err = max(
        abs(float(pos144[t_inv]) - float(sr_s["scales"][144]["pos"][t_inv])),
        abs(float(sig_21[t_inv]) - float(sig21_s[t_inv])),
        abs(float(pre_sig_21[t_inv]) - float((lc_s[t_inv] - lc_s[t_inv - 21]) / max(sig21_s[t_inv], 1e-8))),
        abs(float(z21[t_inv]) - float(z_s["scales"][21]["z"][t_inv])),
    )

    p0_px = float(df_1h["close"].iloc[0])
    lp0 = math.log(p0_px)
    df_d = invert_ohlc_log_dual(df_1h.iloc[: t_sh + 120], p0=p0_px)
    sr_d = compute_scale_ladder_state(df_d, ladder=EXTENDED_CASCADE_LADDER, sigma_mode="covariant")
    z_d = compute_zlema_sr_ladder(df_d, ladder=ZLEMA_ULTRA_LADDER)
    lc_d = z_d["lc"]
    sig21_d = math.sqrt(21.0) * sr_d["scales"][21]["atr_s"]
    dual_feat_err = max(
        abs(float(pos144[t_inv]) + float(sr_d["scales"][144]["pos"][t_inv])),
        abs(float(sig_21[t_inv]) - float(sig21_d[t_inv])),
        abs(float(pre_sig_21[t_inv]) + float((lc_d[t_inv] - lc_d[t_inv - 21]) / max(sig21_d[t_inv], 1e-8))),
        abs(float(z21[t_inv]) + float(z_d["scales"][21]["z"][t_inv]) - 2.0 * lp0),
    )

    # Dual replay symmetry checks for both 1m log envelope and 1H ZLEMA close-break
    env_mm = 0
    env_err = 0.0
    env_hits = 0
    cb_mm = 0
    cb_err = 0.0
    cb_hits = 0
    for off in (0, 240, 480, 720, 960, 1200):
        tc = t_inv + off
        m_w = (ts_1m_sec >= int(ts_1h_close[tc])) & (ts_1m_sec <= int(ts_1h_close[tc + 48]))
        if int(m_w.sum()) < 100:
            continue
        t_ms, o_e, lh_e, ll_e = ts_1m_sec[m_w], o_1m[m_w], lh_1m[m_w], ll_1m[m_w]
        o_ed, lh_ed, ll_ed = np.exp(2.0 * lp0 - np.log(o_e)), 2.0 * lp0 - ll_e, 2.0 * lp0 - lh_e
        tl = {"entry_sec": int(t_ms[0]), "exit_sec": int(t_ms[-1]), "side": "long", "p_ent": float(o_e[0]), "p_ex": float(o_e[-1]), "weight": 0.25, "gross_ret": (float(o_e[-1]) - float(o_e[0])) / float(o_e[0])}
        ts = {"entry_sec": int(t_ms[0]), "exit_sec": int(t_ms[-1]), "side": "short", "p_ent": float(o_ed[0]), "p_ex": float(o_ed[-1]), "weight": 0.25, "gross_ret": (float(o_ed[0]) - float(o_ed[-1])) / float(o_ed[0])}
        bnd = 0.35 * float(sig_21[tc])
        el = replay_1m_log_envelope_stop(tl, 0, bnd, 21.0, t_ms, o_e, lh_e, ll_e, fav_exit_log=0.55 * float(sig_21[tc]))
        es = replay_1m_log_envelope_stop(ts, 0, bnd, 21.0, t_ms, o_ed, lh_ed, ll_ed, fav_exit_log=0.55 * float(sig_21[tc]))
        if el[0]["exit_tag"] != "orig":
            env_hits += 1
        if el[0]["exit_sec"] != es[0]["exit_sec"] or el[0]["exit_tag"] != es[0]["exit_tag"]:
            env_mm += 1
        env_err = max(env_err, abs(math.log(el[0]["p_ex"]) + math.log(es[0]["p_ex"]) - 2.0 * lp0))

        # 1H ZLEMA CLOSE_BREAK dual check (on sliced arrays matching df_d)
        cl = replay_1h_zlema_close_break(tl, 0, z21[: t_sh + 120], 21.0, ts_1h_close[: t_sh + 120], lc[: t_sh + 120], t_ms, o_e, lh_e, ll_e)
        cs = replay_1h_zlema_close_break(ts, 0, z_d["scales"][21]["z"], 21.0, ts_1h_close[: t_sh + 120], lc_d, t_ms, o_ed, lh_ed, ll_ed)
        if cl[0]["exit_tag"] != "orig":
            cb_hits += 1
        if cl[0]["exit_sec"] != cs[0]["exit_sec"] or cl[0]["exit_tag"] != cs[0]["exit_tag"]:
            cb_mm += 1
        cb_err = max(cb_err, abs(math.log(cl[0]["p_ex"]) + math.log(cs[0]["p_ex"]) - 2.0 * lp0))

    # Grid A: E1 ScaleCov SigmaBound (c_sig x c_t) on CS35_V4 and CS35_V6
    csig_grid = (0.50, 0.55, 0.65, 0.75)
    ct_grid = (0.75, 1.00, 1.50, 2.00)
    grid_a, ga_win, ga_all4 = [], 0, 0
    grid_a_v6, ga_v6_win = [], 0
    for cs in csig_grid:
        for ct in ct_grid:
            lgs, _ = _build_env_variant(tb_v4, meta_v4, kind="sigma", c_sig=cs, c_t=ct)
            rs = exp248._eval_portfolio_1m_parent_safe(lgs, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
            ok = (rs["calmar"] > ev_v4["calmar"]) and (rs["b26_calmar"] > ev_v4["b26_calmar"]) and (rs["pos_blocks_of_6"] == 6)
            ok4 = ok and (rs["pf40"] > ev_v4["pf40"]) and (rs["tot40"] > ev_v4["tot40"])
            if ok:
                ga_win += 1
            if ok4:
                ga_all4 += 1
            grid_a.append({"c_sig": cs, "c_t": ct, "calmar": rs["calmar"], "b26_calmar": rs["b26_calmar"], "tot40": rs["tot40"], "pf40": rs["pf40"], "blk": rs["pos_blocks_of_6"], "beat_both": ok, "beat_all4": ok4})

            lgs6, _ = _build_env_variant(legs_v6_base, meta_v4, kind="sigma", c_sig=cs, c_t=ct)
            rs6 = exp248._eval_portfolio_1m_parent_safe(lgs6, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
            ok6 = (rs6["calmar"] > ev_v6["calmar"]) and (rs6["b26_calmar"] > ev_v6["b26_calmar"]) and (rs6["pos_blocks_of_6"] == 6)
            if ok6:
                ga_v6_win += 1
            grid_a_v6.append({"c_sig": cs, "c_t": ct, "calmar": rs6["calmar"], "b26_calmar": rs6["b26_calmar"], "tot40": rs6["tot40"], "pf40": rs6["pf40"], "blk": rs6["pos_blocks_of_6"], "beat_both": ok6})

    # Grid B: E2 Causal S2-C ConeBound (cone_mult x c_t) on CS35_V4
    cm_grid = (1.00, 1.25, 1.50, 1.75)
    grid_b, gb_win, gb_all4 = [], 0, 0
    for cm in cm_grid:
        for ct in ct_grid:
            lgs, _ = _build_env_variant(tb_v4, meta_v4, kind="cone", cone_mult=cm, c_t=ct)
            rs = exp248._eval_portfolio_1m_parent_safe(lgs, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
            ok = (rs["calmar"] > ev_v4["calmar"]) and (rs["b26_calmar"] > ev_v4["b26_calmar"]) and (rs["pos_blocks_of_6"] == 6)
            ok4 = ok and (rs["pf40"] > ev_v4["pf40"]) and (rs["tot40"] > ev_v4["tot40"])
            if ok:
                gb_win += 1
            if ok4:
                gb_all4 += 1
            grid_b.append({"cone_mult": cm, "c_t": ct, "calmar": rs["calmar"], "b26_calmar": rs["b26_calmar"], "tot40": rs["tot40"], "pf40": rs["pf40"], "blk": rs["pos_blocks_of_6"], "beat_both": ok, "beat_all4": ok4})

    # Grid C: E3 ZLEMA CLOSE_BREAK (z_scale x c_t) on CS35_V4
    zs_grid = (13, 21, 34, 55)
    grid_c, gc_win, gc_all4 = [], 0, 0
    for zs in zs_grid:
        for ct in ct_grid:
            lgs, _ = _build_env_variant(tb_v4, meta_v4, kind="close_break", z_scale=zs, c_t=ct)
            rs = exp248._eval_portfolio_1m_parent_safe(lgs, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
            ok = (rs["calmar"] > ev_v4["calmar"]) and (rs["b26_calmar"] > ev_v4["b26_calmar"]) and (rs["pos_blocks_of_6"] == 6)
            ok4 = ok and (rs["pf40"] > ev_v4["pf40"]) and (rs["tot40"] > ev_v4["tot40"])
            if ok:
                gc_win += 1
            if ok4:
                gc_all4 += 1
            grid_c.append({"z_scale": zs, "c_t": ct, "calmar": rs["calmar"], "b26_calmar": rs["b26_calmar"], "tot40": rs["tot40"], "pf40": rs["pf40"], "blk": rs["pos_blocks_of_6"], "beat_both": ok, "beat_all4": ok4})

    print(f"  Grid A (E1 Sigma on V4): {ga_win}/16 (all4={ga_all4}/16) | on V6: {ga_v6_win}/16 | Grid B (E2 Cone): {gb_win}/16 (all4={gb_all4}/16) | Grid C (E3 ZLEMA CB): {gc_win}/16 (all4={gc_all4}/16)")

    # Zero-32f P0_CS35_V4 transfer
    p0_res: dict[str, Any] = {"P0_CS35_V4_Baseline": ev_p0_v4}
    for vn, kw in (
        ("P0_E1_ScaleCov_SigmaBound", dict(kind="sigma", c_sig=0.55, c_t=1.00)),
        ("P0_E1b_ScaleCov_StructEnd", dict(kind="sigma_struct", c_sig=0.55, c_t=1.00)),
        ("P0_E2_StaticConeBound", dict(kind="cone", cone_mult=1.25, c_t=1.00)),
        ("P0_E3_Zlema21_CloseBreak", dict(kind="close_break", z_scale=21, c_t=1.00)),
        ("P0_E4_ZlemaCB_Plus_OuterEnv", dict(kind="dual_guard", z_scale=21, c_t=1.00)),
        ("P0_E5a_CrossScale_1D_4HS5", dict(kind="sigma", c_sig=0.55, c_t=1.00, apply_1d=True, apply_4h="S5")),
    ):
        lgs, _ = _build_env_variant(tb_p0_v4, meta_p0, **kw)
        p0_res[vn] = exp248._eval_portfolio_1m_parent_safe(lgs, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
        r = p0_res[vn]
        print(f"  {vn:31s}: PF={r['pf40']:.2f} Tot={r['tot40']:+.2f}% Cal={r['calmar']:.2f} B26Cal={r['b26_calmar']:.2f} Blk={r['pos_blocks_of_6']}/6")

    # ==========================================================================
    # [6/6] Plots & metrics.json
    # ==========================================================================
    print("[6/6] Saving plots & metrics.json...")
    # Plot 1: H1 High-Res Fractal Anatomy (Band A / B / C)
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9))
    b_keys = ["BandA_CleanRun", "BandB_ShallowRetest", "BandC_OuterBreach"]
    b_lbls = [
        f"Band A\nCleanRun\n(n={h1_bands[b_keys[0]]['n_legs']}/{h1_bands[b_keys[0]]['n_unique_dates']}d)",
        f"Band B\nShallowRetest\n(n={h1_bands[b_keys[1]]['n_legs']}/{h1_bands[b_keys[1]]['n_unique_dates']}d)",
        f"Band C\nOuterBreach\n(n={h1_bands[b_keys[2]]['n_legs']}/{h1_bands[b_keys[2]]['n_unique_dates']}d)",
    ]
    xb = np.arange(3)
    axes[0].bar(xb - 0.24, [h1_bands[k]["z21_wick_reclaim_pct"] for k in b_keys], 0.22, label="Z21 Wick Reclaim", color="#1f9d6b")
    axes[0].bar(xb,        [h1_bands[k]["z21_close_break_pct"] for k in b_keys], 0.22, label="Z21 Close Break", color="#e67e22")
    axes[0].bar(xb + 0.24, [h1_bands[k]["os_flip_13_21_pct"] for k in b_keys], 0.22, label="13/21 カスケード反転", color="#d64550")
    axes[0].set_xticks(xb); axes[0].set_xticklabels(b_lbls, fontsize=7.6)
    axes[0].set_ylabel("発生率 (%)"); axes[0].set_ylim(0, 112)
    axes[0].set_title("1H ZLEMA 支持力学 (初動24h)", fontweight="bold")
    axes[0].legend(fontsize=7.0, loc="upper left"); axes[0].grid(axis="y", alpha=0.25)

    # Panel 1: Mean MAE / sigma_21 vs Mean MAE / S2-C q80
    axes[1].bar(xb - 0.18, [h1_bands[k]["mae_over_sig21"]["median"] or 0.0 for k in b_keys], 0.34, label="MAE / σ_21 (中央値)", color="#2b6cb0")
    axes[1].bar(xb + 0.18, [h1_bands[k]["mae_over_q80"]["median"] or 0.0 for k in b_keys], 0.34, label="MAE / S2-C q80 (中央値)", color="#805ad5")
    axes[1].axhline(0.55, color="#2b6cb0", linestyle="--", linewidth=1.0, label="E1 境界 0.55σ_21")
    axes[1].axhline(1.25, color="#805ad5", linestyle=":", linewidth=1.1, label="E2 境界 1.25×q80")
    axes[1].set_xticks(xb); axes[1].set_xticklabels(b_lbls, fontsize=7.6)
    axes[1].set_ylabel("スケール相対 MAE 比率")
    axes[1].set_title("スケール共変上下限に対する MAE 位置", fontweight="bold")
    axes[1].legend(fontsize=6.9, loc="upper left"); axes[1].grid(axis="y", alpha=0.25)

    # Panel 2: Time-to-MAE / Time-to-2.5ATR CDF bars
    t21 = [h1_bands[k]["t_mae_le_21h_pct"] for k in b_keys]
    t24 = [h1_bands[k]["t_mae_le_24h_pct"] for k in b_keys]
    t36 = [h1_bands[k]["t_mae_le_36h_pct"] for k in b_keys]
    axes[2].bar(xb - 0.24, t21, 0.22, label="<= 21h (1×S_21)", color="#1f9d6b")
    axes[2].bar(xb,        t24, 0.22, label="<= 24h (日足1本)", color="#3182ce")
    axes[2].bar(xb + 0.24, t36, 0.22, label="<= 36h", color="#718096")
    axes[2].set_xticks(xb); axes[2].set_xticklabels(b_lbls, fontsize=7.6)
    axes[2].set_ylabel("累積到達率 (%)"); axes[2].set_ylim(0, 115)
    axes[2].set_title("初動逆行ピーク (MAE) 到達時刻の集中", fontweight="bold")
    axes[2].legend(fontsize=7.0, loc="upper left"); axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle("CS-37 H1: 追撃 1D (n=65) 高解像度フラクタル解剖 — 正常リテスト (Band B) vs 上下限破壊 (Band C)", fontsize=11.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOTS_DIR / "obs_cs37_h1_fractal_retest_vs_breakdown.png")
    plt.close(fig)

    # Plot 2: H2 Scale-Covariant MTF Envelope Variants Comparison
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.4))
    show_k = ["CS35_V4_Baseline", "CS36_D5_Fixed48h_2.5ATR",
              "CS37_E1_ScaleCov_SigmaBound", "CS37_E1b_ScaleCov_StructEnd",
              "CS37_E2_Causal_S2C_ConeBound", "CS37_E3_Zlema21_CloseBreak",
              "CS37_E4_ZlemaCB_Plus_OuterEnv", "CS37_E5a_CrossScale_1D_4HS5",
              "CS35_V6_Baseline", "CS37_E6_BestE_Plus_V6"]
    show_l = ["CS35_V4 (基準)", "CS36_D5 (固定48h/2.5A)",
              "E1 0.55σ_21/21h", "E1b 構造的離脱終了",
              "E2 因果S2-C 1.25q80", "E3 Z21 CloseBreak",
              "E4 Z21+外縁0.65σ", "E5a 1D+4H(S5)適用",
              "CS35_V6 (基準)", "E6 BestE+V6"]
    yp = np.arange(len(show_k))
    axes[0].barh(yp - 0.18, [h2_res[k]["calmar"] for k in show_k], 0.34, label="Full Calmar", color="#2b6cb0")
    axes[0].barh(yp + 0.18, [h2_res[k]["b26_calmar"] for k in show_k], 0.34, label="B26 Calmar", color="#1f9d6b")
    axes[0].axvline(ev_v4["calmar"], color="#2b6cb0", linestyle="--", linewidth=0.9, alpha=0.6)
    axes[0].axvline(ev_v4["b26_calmar"], color="#1f9d6b", linestyle="--", linewidth=0.9, alpha=0.6)
    axes[0].set_yticks(yp); axes[0].set_yticklabels(show_l, fontsize=7.5)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, max(max(h2_res[k]["calmar"], h2_res[k]["b26_calmar"]) for k in show_k) * 1.15)
    axes[0].set_xlabel("Calmar Ratio")
    axes[0].set_title("Full / B26 Calmar 比較", fontweight="bold")
    axes[0].legend(fontsize=7.3, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False); axes[0].grid(axis="x", alpha=0.25)

    pfs = [h2_res[k]["pf40"] for k in show_k]
    cols_p = []
    for k in show_k:
        if "Baseline" in k:
            cols_p.append("#718096")
        elif "Fixed48h" in k:
            cols_p.append("#805ad5")
        elif k == "CS37_E6_BestE_Plus_V6":
            cols_p.append("#1f9d6b" if h2_res[k]["pf40"] >= ev_v6["pf40"] else "#e67e22")
        else:
            cols_p.append("#1f9d6b" if h2_res[k]["pf40"] >= ev_v4["pf40"] else "#e67e22")
    bars_p = axes[1].barh(yp, pfs, 0.56, color=cols_p, alpha=0.9)
    axes[1].axvline(ev_v4["pf40"], color="#222222", linestyle="--", linewidth=1.0, label=f"V4基準 {ev_v4['pf40']:.2f}")
    axes[1].axvline(ev_d5_ref["pf40"], color="#805ad5", linestyle=":", linewidth=1.1, label=f"D5固定 {ev_d5_ref['pf40']:.2f}")
    for br, val in zip(bars_p, pfs):
        axes[1].text(val + 0.06, br.get_y() + br.get_height() / 2.0, f"{val:.2f}", va="center", fontsize=7.3)
    axes[1].set_yticks(yp); axes[1].set_yticklabels(show_l, fontsize=7.5)
    axes[1].invert_yaxis(); axes[1].set_xlim(0, max(pfs) * 1.18)
    axes[1].set_xlabel("Profit Factor (40bps)")
    axes[1].set_title("PF40 比較 (固定 D5 との対比)", fontweight="bold")
    axes[1].legend(fontsize=7.3, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False); axes[1].grid(axis="x", alpha=0.25)

    fig.suptitle("CS-37 H2: スケール共変 MTF 上下限バリアント 1m MTM 比較 (固定 48h / 2.5 ATR 脱却)", fontsize=11.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(PLOTS_DIR / "obs_cs37_h2_scale_covariant_comparison.png")
    plt.close(fig)

    # Plot 3: H3 Three 4x4 Sensitivity Plateaus (Grid A / B / C)
    def _draw_plateau(ax, grid_rows, x_labels, y_labels, x_title, y_title, title):
        mat = np.array([[c["calmar"] for c in grid_rows[i * 4 : (i + 1) * 4]] for i in range(4)])
        vmin, vmax = float(np.min(mat)), float(np.max(mat))
        span = max(vmax - vmin, 1e-8)
        im = ax.imshow(mat, cmap="YlGn", aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(4)); ax.set_xticklabels(x_labels)
        ax.set_yticks(range(4)); ax.set_yticklabels(y_labels)
        ax.set_xlabel(x_title); ax.set_ylabel(y_title)
        ax.set_title(title, fontweight="bold", fontsize=9.1)
        for i in range(4):
            for j in range(4):
                c = grid_rows[i * 4 + j]
                rel = (mat[i, j] - vmin) / span
                tcol = "#ffffff" if rel >= 0.56 else "#1a202c"
                mark = "★★" if c.get("beat_all4") else ("★" if c.get("beat_both") else "")
                ax.text(j, i, f"{c['calmar']:.2f}\nB26:{c['b26_calmar']:.2f}{mark}", ha="center", va="center",
                        fontsize=6.9, color=tcol, fontweight="bold" if c.get("beat_both") else "normal")
        return im

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.1))
    im_a = _draw_plateau(axes[0], grid_a, [f"{t:.2f}S0" for t in ct_grid], [f"{s:.2f}σ" for s in csig_grid],
                         "相対窓 (×S_21=21h)", "σ_21 倍率", f"Grid A (E1 σ_21): 両軸 {ga_win}/16 (全4軸 {ga_all4}/16)")
    fig.colorbar(im_a, ax=axes[0], shrink=0.80)
    im_b = _draw_plateau(axes[1], grid_b, [f"{t:.2f}S0" for t in ct_grid], [f"{m:.2f}q" for m in cm_grid],
                         "相対窓 (×S_21=21h)", "S2-C q80 倍率", f"Grid B (E2 S2-Cコーン): 両軸 {gb_win}/16 (全4軸 {gb_all4}/16)")
    fig.colorbar(im_b, ax=axes[1], shrink=0.80)
    im_c = _draw_plateau(axes[2], grid_c, [f"{t:.2f}S0" for t in ct_grid], [f"Z_{z}" for z in zs_grid],
                         "相対窓 (×S_21=21h)", "ZLEMA スケール", f"Grid C (E3 CloseBreak): 両軸 {gc_win}/16 (全4軸 {gc_all4}/16)")
    fig.colorbar(im_c, ax=axes[2], shrink=0.80)

    fig.suptitle(f"CS-37 H3: スケール共変 4×4 感度プラトー (基準 CS35_V4: Cal {ev_v4['calmar']:.2f} / B26Cal {ev_v4['b26_calmar']:.2f} | E1 on V6: {ga_v6_win}/16)", fontsize=11.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOTS_DIR / "obs_cs37_h3_scale_covariant_plateaus.png")
    plt.close(fig)

    metrics = {
        "experiment_id": "264-cs37-fractal-retest-and-scale-covariant-bounds",
        "issue": 264,
        "holdout_max_utc": str(df_1h.index.max()),
        "invariants": {
            "causality_max_diff": float(caus_err),
            "dual_feat_err": float(dual_feat_err),
            "dual_env_log_err": float(env_err),
            "dual_env_discrete_mismatches": int(env_mm),
            "dual_env_hits_checked": int(env_hits),
            "dual_cb_log_err": float(cb_err),
            "dual_cb_discrete_mismatches": int(cb_mm),
            "dual_cb_hits_checked": int(cb_hits),
        },
        "h1_bands": h1_bands,
        "h1_band_b_details": band_b_details,
        "h1_all_chased_records": chased_records,
        "h2_portfolios": h2_res,
        "h2_trigger_stats": h2_stats,
        "best_e_name": best_e_name,
        "h3_grid_a_e1_wins_of_16": ga_win,
        "h3_grid_a_e1_all4_of_16": ga_all4,
        "h3_grid_a_e1": grid_a,
        "h3_grid_a_e1_v6_wins_of_16": ga_v6_win,
        "h3_grid_a_e1_v6": grid_a_v6,
        "h3_grid_b_e2_wins_of_16": gb_win,
        "h3_grid_b_e2_all4_of_16": gb_all4,
        "h3_grid_b_e2": grid_b,
        "h3_grid_c_e3_wins_of_16": gc_win,
        "h3_grid_c_e3_all4_of_16": gc_all4,
        "h3_grid_c_e3": grid_c,
        "h3_p0_transfer": p0_res,
        "elapsed_s": round(time.time() - t0_all, 1),
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(_clean_json(metrics), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE CS-37 in {metrics['elapsed_s']}s | inv={metrics['invariants']} | GA={ga_win}/16 (V6={ga_v6_win}/16) | GB={gb_win}/16 | GC={gc_win}/16")


if __name__ == "__main__":
    main()
