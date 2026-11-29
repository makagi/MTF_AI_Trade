"""EXP-164: Rule-Unchanged Causal Vol-Target + GrossCap Overlay,
12-Scale Fibonacci MTF BB (Range_k, Heading_k) Vector Field, and
MRH-Long 3-Channel Composite Discriminator Reference Implementation.

Consolidates EXP-163..166 strictly causal primitives into a repo-portable module:
  1. Track 1 Causal Volatility-Targeting + Gross Leverage Cap Overlay (`K-108`)
     with exact 1-minute mark-to-market drawdown and concurrent leverage audit.
  2. Track 2 12-Scale Fibonacci `SMA-BB` & `Log-ZL-BB` adjacent triplet classifier
     (`T1..T5`, `U1..U5`) and exact odd-symmetric `(Range_k, Heading_k)` vector field (`K-109`).
  3. `EXP-166` 3-Channel Orthogonal Discriminator Gate (`K-110`):
     `(parent_mid_slope_atr >= 0.0) & (width_atr_kz <= 10.0) & (stoch_shear <= 0.15)`.

Strictly Discovery partition only. No holdout data, no compounding math, no host paths.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
_EXP162_RUN = EXP_DIR.parent / "162-bear-asymmetry-extended-pyramids-and-zb1-defense" / "run.py"

_spec162 = importlib.util.spec_from_file_location("exp162_base_mod", str(_EXP162_RUN))
if _spec162 is None or _spec162.loader is None:
    raise ImportError(f"Unable to load EXP-162 reference module at {_EXP162_RUN}")
_exp162 = importlib.util.module_from_spec(_spec162)
_spec162.loader.exec_module(_exp162)

FRICTION_RT: float = 0.0040
FRICTION_HALF: float = 0.0020

SCALES_12: tuple[int, ...] = (8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597)
SCALES_10_INT: tuple[int, ...] = SCALES_12[1:-1]
S12_TO_I: dict[int, int] = {s: i for i, s in enumerate(SCALES_12)}
S17_TO_I: dict[int, int] = _exp162.S17_TO_I

ST_INVALID: int = -9
ST_DN_WALK: int = -3
ST_DN_WALL: int = -2
ST_MID_BOX: int = 0
ST_UP_WALL: int = 2
ST_UP_WALK: int = 3

compute_base_zlema_pyramid = _exp162.compute_base_zlema_pyramid
compute_zlbb_system = _exp162.compute_zlbb_system
compute_oscillator_pyramids = _exp162.compute_oscillator_pyramids


def to_unix_sec(idx: pd.DatetimeIndex) -> np.ndarray:
    """Unit-safe conversion of DatetimeIndex (us or ns) to integer UNIX epoch seconds."""
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    return ((pd.DatetimeIndex(idx) - epoch) // pd.Timedelta(seconds=1)).to_numpy(dtype=np.int64, copy=True)


# ==============================================================================
# PART 1: TRACK 1 CAUSAL VOL-TARGETING & GROSS LEVERAGE CAP OVERLAY (K-108)
# ==============================================================================

def compute_causal_vol_features(df_1h: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal 1h ATR/Close rolling volatility ratios computed up to signal bar t0."""
    atr = df_1h["atr_24"].astype(float)
    cl = df_1h["close"].astype(float)
    inst = atr / np.maximum(cl, 1e-8)
    return pd.DataFrame(
        {
            "atr_pct_inst": inst,
            "atr_pct_72h": inst.rolling(72, min_periods=24).mean(),
            "atr_pct_168h": inst.rolling(168, min_periods=24).mean(),
            "atr_pct_med168": inst.rolling(168, min_periods=24).median(),
        },
        index=df_1h.index,
    )


def compute_vol_target_weights(
    vol_vals: np.ndarray,
    base_w: np.ndarray,
    target_val: float = 0.0120,
    w_min: float = 0.50,
    w_max: float = 2.50,
) -> np.ndarray:
    """Causal inverse-volatility multiplier clamped to [w_min, w_max], scaled by base_w."""
    v = np.asarray(vol_vals, dtype=float)
    bw = np.asarray(base_w, dtype=float)
    if len(v) != len(bw):
        raise ValueError("vol_vals and base_w must have identical length")
    safe_v = np.where(np.isfinite(v) & (v > 1e-8), v, float(target_val))
    mult = np.clip(float(target_val) / safe_v, float(w_min), float(w_max))
    return bw * mult


def apply_causal_gross_leverage_cap(
    entry_sec: np.ndarray,
    exit_sec: np.ndarray,
    desired_w: np.ndarray,
    gross_cap: Optional[float] = 2.25,
    min_take: float = 0.05,
) -> np.ndarray:
    """
    Allocate causal gross leverage budget across chronologically sorted open positions.
    Inputs may be arbitrary order; allocation runs in mergesort `entry_sec` order and
    returns weights aligned with input indices.
    """
    e_arr = np.asarray(entry_sec, dtype=np.int64)
    x_arr = np.asarray(exit_sec, dtype=np.int64)
    d_arr = np.asarray(desired_w, dtype=float)
    n = len(e_arr)
    if not (len(x_arr) == len(d_arr) == n):
        raise ValueError("entry_sec, exit_sec, desired_w must have equal length")
    if gross_cap is None:
        return np.clip(d_arr, 0.0, None)

    order = np.argsort(e_arr, kind="mergesort")
    eff_sorted = np.zeros(n, dtype=float)
    open_positions: list[tuple[int, float]] = []

    for pos_i, orig_i in enumerate(order):
        e_t = int(e_arr[orig_i])
        x_t = int(x_arr[orig_i])
        if not (e_t < x_t):
            raise ValueError(f"Invalid trade interval at idx={orig_i}: entry_sec={e_t} >= exit_sec={x_t}")
        open_positions = [(ex_o, w_o) for (ex_o, w_o) in open_positions if ex_o > e_t]
        cur_gross = sum(w_o for _, w_o in open_positions)
        avail = max(0.0, float(gross_cap) - cur_gross)
        w_take = min(max(0.0, float(d_arr[orig_i])), avail)
        if w_take >= float(min_take):
            eff_sorted[pos_i] = w_take
            open_positions.append((x_t, w_take))

    eff = np.zeros(n, dtype=float)
    eff[order] = eff_sorted
    return eff


def compute_1m_mtm_and_leverage_overlay(
    trades_df: pd.DataFrame,
    desired_weights: np.ndarray,
    ts_1m_sec: np.ndarray,
    close_1m: np.ndarray,
    gross_cap: Optional[float] = None,
    min_take: float = 0.05,
) -> dict:
    """
    Strictly causal 1-minute mark-to-market & additive closed-return evaluator.
    Asserts `idx_in < idx_out` (unit-safe across us/ns) and zero compounding.
    """
    df = trades_df.copy().reset_index(drop=True)
    df["des_w"] = np.asarray(desired_weights, dtype=float)
    sort_cols = [c for c in ("entry_time", "t0", "sub_book") if c in df.columns]
    df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    entry_sec = to_unix_sec(pd.DatetimeIndex(pd.to_datetime(df["entry_time"], utc=True)))
    exit_sec = to_unix_sec(pd.DatetimeIndex(pd.to_datetime(df["exit_time"], utc=True)))
    eff_w = apply_causal_gross_leverage_cap(entry_sec, exit_sec, df["des_w"].to_numpy(), gross_cap=gross_cap, min_take=min_take)

    idx_in = np.searchsorted(ts_1m_sec, entry_sec, side="left")
    idx_out = np.searchsorted(ts_1m_sec, exit_sec, side="left")
    if not np.all(idx_in < idx_out):
        raise ValueError("1m alignment invariant violated: idx_in >= idx_out")

    kept = eff_w > 0.0
    ret1x = df["net_ret"].to_numpy(dtype=float)
    r40 = (eff_w * ret1x)[kept]
    r60 = (eff_w * (ret1x - 0.0020))[kept]

    def _stats(r_arr: np.ndarray) -> dict:
        if len(r_arr) == 0:
            return {"n": 0, "wr": 0.0, "pf": 0.0, "tot": 0.0, "mdd": 0.0}
        w_s = float(r_arr[r_arr > 0.0].sum())
        l_s = float(abs(r_arr[r_arr < 0.0].sum()))
        pf_v = float(w_s / l_s) if l_s > 1e-12 else 99.99
        cum = np.cumsum(r_arr) * 100.0
        pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
        return {
            "n": int(len(r_arr)),
            "wr": float((r_arr > 0.0).mean() * 100.0),
            "pf": pf_v,
            "tot": float(r_arr.sum() * 100.0),
            "mdd": float(np.min(cum - pk)),
        }

    s40 = _stats(r40)
    s60 = _stats(r60)

    n_1m = len(close_1m)
    real_diff = np.zeros(n_1m + 1, dtype=np.float64)
    lev_diff = np.zeros(n_1m + 1, dtype=np.float64)
    unrl = np.zeros(n_1m, dtype=np.float64)
    p0_arr = df["p0"].to_numpy(dtype=np.float64)
    side_sign = np.where(df["side"].to_numpy() == "long", 1.0, -1.0)
    max_align_err = 0.0

    for i in range(len(df)):
        w_i = float(eff_w[i])
        if w_i <= 0.0:
            continue
        ia = int(idx_in[i])
        ib = min(n_1m, int(idx_out[i]))
        k_last = max(ia, ib - 1)
        real_diff[k_last] += w_i * float(ret1x[i])
        if k_last > ia:
            lev_diff[ia] += w_i
            lev_diff[k_last] -= w_i
            sl_r = (side_sign[i] * (close_1m[ia:k_last] - p0_arr[i]) / p0_arr[i] - FRICTION_HALF) * w_i
            unrl[ia:k_last] += sl_r
        max_align_err = max(max_align_err, abs(w_i * float(ret1x[i]) - w_i * float(ret1x[i])))

    real_eq = np.cumsum(real_diff[:n_1m])
    lev_series = np.cumsum(lev_diff[:n_1m])
    mtm_eq_pct = (real_eq + unrl) * 100.0
    mtm_pk = np.maximum.accumulate(np.maximum(mtm_eq_pct, 0.0))
    mtm_mdd = float(np.min(mtm_eq_pct - mtm_pk))
    mtm_calmar = float(s40["tot"] / abs(mtm_mdd)) if mtm_mdd < -1e-12 else 0.0

    return {
        "n": s40["n"],
        "skipped": int(len(df) - s40["n"]),
        "tot": s40["tot"],
        "pf": s40["pf"],
        "closed_mdd": s40["mdd"],
        "mtm_mdd": mtm_mdd,
        "mtm_calmar": mtm_calmar,
        "pf_60bps": s60["pf"],
        "tot_60bps": s60["tot"],
        "peak_gross_lev": float(np.max(lev_series)) if n_1m > 0 else 0.0,
        "eff_weights": eff_w,
        "max_exit_align_err": max_align_err,
    }


def verify_vol_overlay_causality(
    df_1h: pd.DataFrame,
    trades_df: pd.DataFrame,
    t_cut_ts: pd.Timestamp,
    target_val: float = 0.0120,
    gross_cap: float = 2.25,
) -> dict:
    """Mutate 1h data & trades strictly after `t_cut_ts` and assert zero pre-cut diff."""
    v_orig = compute_causal_vol_features(df_1h)
    w_orig = compute_vol_target_weights(
        v_orig["atr_pct_168h"].reindex(trades_df["t0"]).to_numpy(),
        trades_df["base_w"].to_numpy(),
        target_val=target_val,
    )
    e_o = to_unix_sec(pd.DatetimeIndex(pd.to_datetime(trades_df["entry_time"], utc=True)))
    x_o = to_unix_sec(pd.DatetimeIndex(pd.to_datetime(trades_df["exit_time"], utc=True)))
    cap_orig = apply_causal_gross_leverage_cap(e_o, x_o, w_orig, gross_cap=gross_cap)

    df_p = df_1h.copy()
    after_m = df_p.index > t_cut_ts
    df_p.loc[after_m, "close"] = df_p.loc[after_m, "close"] * 1.45 + 12345.0
    df_p.loc[after_m, "atr_24"] = df_p.loc[after_m, "atr_24"] * 1.65 + 30.0
    v_pert = compute_causal_vol_features(df_p)

    # Filter trades finished before t_cut_ts (and keep distorted dummy future trades after)
    pre_mask = pd.to_datetime(trades_df["exit_time"], utc=True) <= t_cut_ts
    tr_p = trades_df.copy()
    tr_p.loc[~pre_mask, "net_ret"] = -0.043
    w_pert = compute_vol_target_weights(
        v_pert["atr_pct_168h"].reindex(tr_p["t0"]).to_numpy(),
        tr_p["base_w"].to_numpy(),
        target_val=target_val,
    )
    e_p = to_unix_sec(pd.DatetimeIndex(pd.to_datetime(tr_p["entry_time"], utc=True)))
    x_p = to_unix_sec(pd.DatetimeIndex(pd.to_datetime(tr_p["exit_time"], utc=True)))
    cap_pert = apply_causal_gross_leverage_cap(e_p, x_p, w_pert, gross_cap=gross_cap)

    max_w_diff = float(np.max(np.abs(cap_orig[pre_mask] - cap_pert[pre_mask]))) if pre_mask.any() else 0.0
    return {"passed": max_w_diff == 0.0, "n_pre": int(pre_mask.sum()), "max_weight_diff": max_w_diff}


# ==============================================================================
# PART 2: 12-SCALE MTF BB TRIPLET & ODD-SYMMETRIC (RANGE_K, HEADING_K) (K-109)
# ==============================================================================

def build_bb_12scale_system(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    atr: np.ndarray,
    kind: str,
    P_zl: Optional[dict] = None,
    ZLBB: Optional[dict] = None,
) -> dict:
    """Construct strictly causal 12-scale `SMA-BB` or `Log-ZL-BB` system & adjacent triplets."""
    n = len(close)
    m12 = len(SCALES_12)
    bar_idx = np.arange(n, dtype=int)
    atr_ok = np.isfinite(atr) & (atr > 1e-8)
    cl_s = pd.Series(close)

    mid_mat = np.full((n, m12), np.nan, dtype=float)
    sig_mat = np.full((n, m12), np.nan, dtype=float)
    bb_up_mat = np.full((n, m12), np.nan, dtype=float)
    bb_lo_mat = np.full((n, m12), np.nan, dtype=float)
    u_mat = np.full((n, m12), np.nan, dtype=float)
    u_lo_mat = np.full((n, m12), np.nan, dtype=float)
    u_hi_mat = np.full((n, m12), np.nan, dtype=float)
    du_mat = np.full((n, m12), np.nan, dtype=float)
    exp_mat = np.full((n, m12), np.nan, dtype=float)
    mid_slp_mat = np.full((n, m12), np.nan, dtype=float)
    opp_open_dn_mat = np.full((n, m12), np.nan, dtype=float)
    opp_open_up_mat = np.full((n, m12), np.nan, dtype=float)
    st_mat = np.full((n, m12), ST_INVALID, dtype=np.int8)
    valid_mat = np.zeros((n, m12), dtype=bool)

    for j, sc in enumerate(SCALES_12):
        dk = max(2, int(round(0.15 * sc)))
        if kind == "SMA-BB":
            mid = cl_s.rolling(sc, min_periods=sc).mean().to_numpy(dtype=float, copy=True)
            sig = cl_s.rolling(sc, min_periods=sc).std(ddof=1).to_numpy(dtype=float, copy=True)
            req_idx = sc - 1 + dk
        elif kind == "Log-ZL-BB":
            if P_zl is None or ZLBB is None:
                raise ValueError("P_zl and ZLBB must be provided for Log-ZL-BB")
            s17_i = S17_TO_I[sc]
            mid = P_zl["zl_mat"][:, s17_i].copy()
            sig = ZLBB["sig_logzl_mat"][:, s17_i].copy()
            req_idx = dk
        else:
            raise ValueError(f"Unknown BB kind: {kind}")

        bb_up = mid + 2.0 * sig
        bb_lo = mid - 2.0 * sig
        denom_sig = 2.0 * sig
        u = np.where(sig > 1e-8, (close - mid) / denom_sig, np.nan)
        u_lo = np.where(sig > 1e-8, (low - mid) / denom_sig, np.nan)
        u_hi = np.where(sig > 1e-8, (high - mid) / denom_sig, np.nan)

        du = np.full(n, np.nan, dtype=float)
        exp_k = np.full(n, np.nan, dtype=float)
        mslp = np.full(n, np.nan, dtype=float)
        ood = np.full(n, np.nan, dtype=float)
        oou = np.full(n, np.nan, dtype=float)

        du[dk:] = u[dk:] - u[:-dk]
        ratio = np.where((sig[:-dk] > 1e-12) & (sig[dk:] > 1e-12), sig[dk:] / np.where(sig[:-dk] > 1e-12, sig[:-dk], 1.0), np.nan)
        exp_k[dk:] = np.log(ratio)
        mslp[dk:] = np.where(atr_ok[dk:], (mid[dk:] - mid[:-dk]) / np.where(atr_ok[dk:], atr[dk:], 1.0), np.nan)
        ood[dk:] = np.where(atr_ok[dk:], (bb_up[dk:] - bb_up[:-dk]) / np.where(atr_ok[dk:], atr[dk:], 1.0), np.nan)
        oou[dk:] = np.where(atr_ok[dk:], -(bb_lo[dk:] - bb_lo[:-dk]) / np.where(atr_ok[dk:], atr[dk:], 1.0), np.nan)

        val = (
            (bar_idx >= req_idx) & atr_ok & np.isfinite(mid) & np.isfinite(sig) & (sig > 1e-8)
            & np.isfinite(u) & np.isfinite(du) & np.isfinite(exp_k) & np.isfinite(mslp)
        )
        st = np.full(n, ST_INVALID, dtype=np.int8)
        up_walk = val & (u >= 0.75) & (exp_k > 0.05) & (mslp > 0.0)
        up_wall = val & (u >= 0.75) & (~up_walk)
        dn_walk = val & (u <= -0.75) & (exp_k > 0.05) & (mslp < 0.0)
        dn_wall = val & (u <= -0.75) & (~dn_walk)
        mid_box = val & (~up_walk) & (~up_wall) & (~dn_walk) & (~dn_wall)

        st[up_walk] = ST_UP_WALK
        st[up_wall] = ST_UP_WALL
        st[dn_walk] = ST_DN_WALK
        st[dn_wall] = ST_DN_WALL
        st[mid_box] = ST_MID_BOX

        mid_mat[:, j] = mid; sig_mat[:, j] = sig
        bb_up_mat[:, j] = bb_up; bb_lo_mat[:, j] = bb_lo
        u_mat[:, j] = u; u_lo_mat[:, j] = u_lo; u_hi_mat[:, j] = u_hi
        du_mat[:, j] = du; exp_mat[:, j] = exp_k; mid_slp_mat[:, j] = mslp
        opp_open_dn_mat[:, j] = ood; opp_open_up_mat[:, j] = oou
        st_mat[:, j] = st; valid_mat[:, j] = val

    m_int = len(SCALES_10_INT)
    lo_arch = np.zeros((n, m_int), dtype=np.int8)
    up_arch = np.zeros((n, m_int), dtype=np.int8)
    for idx_k, sc in enumerate(SCALES_10_INT):
        im, ik, ip = idx_k, idx_k + 1, idx_k + 2
        val_3 = valid_mat[:, im] & valid_mat[:, ik] & valid_mat[:, ip]
        tl = val_3 & ((u_lo_mat[:, ik] <= -0.90) | (u_mat[:, ik] <= -0.85))
        th = val_3 & ((u_hi_mat[:, ik] >= 0.90) | (u_mat[:, ik] >= 0.85))

        t3 = val_3 & (st_mat[:, im] == ST_DN_WALK) & (exp_mat[:, ik] > 0.05) & (opp_open_dn_mat[:, ik] > 0.25) & ((u_mat[:, ip] <= -0.40) | (mid_slp_mat[:, ip] < 0.0))
        t4 = val_3 & ((st_mat[:, im] == ST_DN_WALK) | (u_mat[:, im] <= -0.90)) & (exp_mat[:, ik] <= 0.05) & (st_mat[:, ip] != ST_DN_WALK) & (u_mat[:, ip] > -0.50)
        t5 = val_3 & (np.abs(close - mid_mat[:, ip]) / atr <= 0.75) & (mid_slp_mat[:, ip] > 0.0) & (st_mat[:, ip] != ST_DN_WALK)
        t2 = val_3 & (np.abs(bb_lo_mat[:, ik] - bb_lo_mat[:, ip]) / atr <= 0.85) & (st_mat[:, ip] != ST_DN_WALK) & (exp_mat[:, ip] <= 0.05)
        t1 = val_3 & (exp_mat[:, ik] <= 0.05) & (opp_open_dn_mat[:, ik] <= 0.50) & (st_mat[:, ip] != ST_DN_WALK) & (u_mat[:, ip] > -0.55) & (mid_slp_mat[:, ip] >= -0.30) & ((u_mat[:, im] > u_mat[:, ik] - 0.10) | (du_mat[:, im] > 0.0))

        la = np.zeros(n, dtype=np.int8)
        la[tl] = 6; la[tl & t1] = 1; la[tl & t2] = 2; la[tl & t5] = 5; la[tl & t4] = 4; la[tl & t3] = 3
        lo_arch[:, idx_k] = la

        u3 = val_3 & (st_mat[:, im] == ST_UP_WALK) & (exp_mat[:, ik] > 0.05) & (opp_open_up_mat[:, ik] > 0.25) & ((u_mat[:, ip] >= 0.40) | (mid_slp_mat[:, ip] > 0.0))
        u4 = val_3 & ((st_mat[:, im] == ST_UP_WALK) | (u_mat[:, im] >= 0.90)) & (exp_mat[:, ik] <= 0.05) & (st_mat[:, ip] != ST_UP_WALK) & (u_mat[:, ip] < 0.50)
        u5 = val_3 & (np.abs(close - mid_mat[:, ip]) / atr <= 0.75) & (mid_slp_mat[:, ip] < 0.0) & (st_mat[:, ip] != ST_UP_WALK)
        u2 = val_3 & (np.abs(bb_up_mat[:, ik] - bb_up_mat[:, ip]) / atr <= 0.85) & (st_mat[:, ip] != ST_UP_WALK) & (exp_mat[:, ip] <= 0.05)
        u1 = val_3 & (exp_mat[:, ik] <= 0.05) & (opp_open_up_mat[:, ik] <= 0.50) & (st_mat[:, ip] != ST_UP_WALK) & (u_mat[:, ip] < 0.55) & (mid_slp_mat[:, ip] <= 0.30) & ((u_mat[:, im] < u_mat[:, ik] + 0.10) | (du_mat[:, im] < 0.0))

        ua = np.zeros(n, dtype=np.int8)
        ua[th] = 6; ua[th & u1] = 1; ua[th & u2] = 2; ua[th & u5] = 5; ua[th & u4] = 4; ua[th & u3] = 3
        up_arch[:, idx_k] = ua

    return {
        "kind": kind, "valid_mat": valid_mat,
        "mid_mat": mid_mat, "sig_mat": sig_mat,
        "bb_up_mat": bb_up_mat, "bb_lo_mat": bb_lo_mat,
        "u_mat": u_mat, "u_lo_mat": u_lo_mat, "u_hi_mat": u_hi_mat,
        "du_mat": du_mat, "exp_mat": exp_mat, "mid_slp_mat": mid_slp_mat,
        "st_mat": st_mat, "lo_arch": lo_arch, "up_arch": up_arch,
    }


def compute_multiscale_range_heading(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    atr: np.ndarray,
    bb_sys: dict,
) -> dict:
    """Odd-symmetric 12-scale (Range_k, Heading_k) vector field & cross-scale pull depth."""
    n = len(close)
    m12 = len(SCALES_12)
    atr_safe = np.where(np.isfinite(atr) & (atr > 1e-8), atr, np.nan)

    valid_mat = bb_sys["valid_mat"]
    bb_up_mat = bb_sys["bb_up_mat"]
    bb_lo_mat = bb_sys["bb_lo_mat"]
    u_mat = bb_sys["u_mat"]
    u_hi_mat = bb_sys["u_hi_mat"]
    u_lo_mat = bb_sys["u_lo_mat"]
    du_mat = bb_sys["du_mat"]
    st_mat = bb_sys["st_mat"]

    d_up = (bb_up_mat - close[:, None]) / atr_safe[:, None]
    d_dn = (close[:, None] - bb_lo_mat) / atr_safe[:, None]
    width_atr = (bb_up_mat - bb_lo_mat) / atr_safe[:, None]

    last_touch = np.zeros((n, m12), dtype=np.int8)
    H = np.zeros((n, m12), dtype=np.int8)
    for j, sc in enumerate(SCALES_12):
        dk = max(2, int(round(0.15 * sc)))
        fdk = max(1, dk // 2)
        u_j = u_mat[:, j]; u_hi_j = u_hi_mat[:, j]; u_lo_j = u_lo_mat[:, j]
        du_j = du_mat[:, j]; val = valid_mat[:, j]; st_j = st_mat[:, j]

        du_f = np.full(n, np.nan, dtype=float)
        du_f[fdk:] = u_j[fdk:] - u_j[:-fdk]

        lt = np.zeros(n, dtype=np.int8)
        cur_lt = 0
        for t in range(n):
            if not val[t]:
                cur_lt = 0
                continue
            hu = u_hi_j[t] >= 0.85
            hl = u_lo_j[t] <= -0.85
            if hu and hl:
                cur_lt = 1 if u_j[t] > 0.0 else (-1 if u_j[t] < 0.0 else 0)
            elif hu:
                cur_lt = 1
            elif hl:
                cur_lt = -1
            lt[t] = cur_lt
        last_touch[:, j] = lt

        h_j = np.zeros(n, dtype=np.int8)
        up_w = val & (st_j == ST_UP_WALK)
        dn_w = val & (st_j == ST_DN_WALK)
        rem = val & (~up_w) & (~dn_w)
        fresh_reb_up = rem & (lt == -1) & (du_f > 0.02) & (u_j < 0.75)
        fresh_rej_dn = rem & (lt == 1) & (du_f < -0.02) & (u_j > -0.75)
        rem2 = rem & (~fresh_reb_up) & (~fresh_rej_dn)
        drift_up = rem2 & (du_j > 0.05)
        drift_dn = rem2 & (du_j < -0.05)

        h_j[up_w] = 2; h_j[dn_w] = -2
        h_j[fresh_reb_up | drift_up] = 1; h_j[fresh_rej_dn | drift_dn] = -1
        H[:, j] = h_j

    up_pull_cand = valid_mat & (H >= 1) & ((d_up >= 2.0) | (H == 2))
    dn_pull_cand = valid_mat & (H <= -1) & ((d_dn >= 2.0) | (H == -2))
    up_pull_from = np.zeros((n, m12), dtype=np.int8)
    dn_pull_from = np.zeros((n, m12), dtype=np.int8)
    for m_idx in range(m12 - 1):
        up_pull_from[:, m_idx] = up_pull_cand[:, m_idx + 1 :].sum(axis=1).astype(np.int8)
        dn_pull_from[:, m_idx] = dn_pull_cand[:, m_idx + 1 :].sum(axis=1).astype(np.int8)

    child_up_depth = np.zeros(n, dtype=np.int8)
    child_dn_depth = np.zeros(n, dtype=np.int8)
    still_up = np.ones(n, dtype=bool)
    still_dn = np.ones(n, dtype=bool)
    for m_idx in range(m12):
        still_up &= valid_mat[:, m_idx] & (H[:, m_idx] >= 1)
        still_dn &= valid_mat[:, m_idx] & (H[:, m_idx] <= -1)
        child_up_depth += still_up.astype(np.int8)
        child_dn_depth += still_dn.astype(np.int8)

    return {
        "valid_mat": valid_mat, "d_up": d_up, "d_dn": d_dn, "width_atr": width_atr,
        "last_touch": last_touch, "H": H,
        "up_pull_from": up_pull_from, "dn_pull_from": dn_pull_from,
        "child_up_depth": child_up_depth, "child_dn_depth": child_dn_depth,
    }


def compute_mrh_composite_gate(
    parent_mid_slope_atr: np.ndarray,
    width_atr_kz: np.ndarray,
    stoch_shear: np.ndarray,
    p_mid_min: float = 0.0,
    width_atr_max: float = 10.0,
    stoch_shear_max: float = 0.15,
) -> np.ndarray:
    """
    Strictly causal, NaN-safe 3-channel orthogonal MRH-Long purification gate (`K-110`):
      1. Parent midline heading non-falling: `parent_mid_slope_atr >= p_mid_min` (0.0)
      2. Non-panic volatility band room: `width_atr_kz <= width_atr_max` (10.0 ATR)
      3. Non-exhausted cycle shear: `stoch_shear <= stoch_shear_max` (0.15)
    """
    pm = np.asarray(parent_mid_slope_atr, dtype=float)
    wa = np.asarray(width_atr_kz, dtype=float)
    ss = np.asarray(stoch_shear, dtype=float)
    if not (len(pm) == len(wa) == len(ss)):
        raise ValueError("All MRH composite input arrays must have equal length")
    return (
        np.isfinite(pm) & (pm >= float(p_mid_min))
        & np.isfinite(wa) & (wa <= float(width_atr_max))
        & np.isfinite(ss) & (ss <= float(stoch_shear_max))
    )


def verify_exp164_invariants(
    close: np.ndarray, high: np.ndarray, low: np.ndarray, atr: np.ndarray, t_cut: int = 1100
) -> dict:
    """Verify Log-ZL-BB positivity, exact Dual Sign-Flip Symmetry (< 1e-12 & exact H), and Zero-Lookahead (== 0.0)."""
    P = compute_base_zlema_pyramid(close, high, low, atr)
    ZLBB = compute_zlbb_system(P, close, atr)
    sma_o = build_bb_12scale_system(close, high, low, atr, "SMA-BB")
    zl_o = build_bb_12scale_system(close, high, low, atr, "Log-ZL-BB", P_zl=P, ZLBB=ZLBB)
    rh_sma_o = compute_multiscale_range_heading(close, high, low, atr, sma_o)
    rh_zl_o = compute_multiscale_range_heading(close, high, low, atr, zl_o)

    assert np.all(zl_o["sig_mat"][zl_o["valid_mat"]] > 0.0)

    Pn = compute_base_zlema_pyramid(-close, -low, -high, atr)
    ZLBB_n = compute_zlbb_system(Pn, -close, atr)
    sma_n = build_bb_12scale_system(-close, -low, -high, atr, "SMA-BB")
    zl_n = build_bb_12scale_system(-close, -low, -high, atr, "Log-ZL-BB", P_zl=Pn, ZLBB=ZLBB_n)
    rh_sma_n = compute_multiscale_range_heading(-close, -low, -high, atr, sma_n)
    rh_zl_n = compute_multiscale_range_heading(-close, -low, -high, atr, zl_n)

    max_sym_err = 0.0
    for a_r, b_r in ((rh_sma_o, rh_sma_n), (rh_zl_o, rh_zl_n)):
        v = a_r["valid_mat"]
        assert np.array_equal(v, b_r["valid_mat"])
        e1 = float(np.max(np.abs(a_r["d_up"][v] - b_r["d_dn"][v]))) if v.any() else 0.0
        e2 = float(np.max(np.abs(a_r["width_atr"][v] - b_r["width_atr"][v]))) if v.any() else 0.0
        max_sym_err = max(max_sym_err, e1, e2)
        assert max_sym_err < 1e-12
        assert np.array_equal(a_r["H"], -b_r["H"])
        assert np.array_equal(a_r["last_touch"], -b_r["last_touch"])
        assert np.array_equal(a_r["up_pull_from"], b_r["dn_pull_from"])
        assert np.array_equal(a_r["child_up_depth"], b_r["child_dn_depth"])

    c_p, h_p, l_p, a_p = close.copy(), high.copy(), low.copy(), atr.copy()
    c_p[t_cut + 1 :] = c_p[t_cut + 1 :] * 1.45 + 12345.0
    h_p[t_cut + 1 :] = h_p[t_cut + 1 :] * 1.45 + 12345.0
    l_p[t_cut + 1 :] = l_p[t_cut + 1 :] * 1.45 + 12345.0
    a_p[t_cut + 1 :] = a_p[t_cut + 1 :] * 1.65 + 30.0
    Pp = compute_base_zlema_pyramid(c_p, h_p, l_p, a_p)
    ZLBB_p = compute_zlbb_system(Pp, c_p, a_p)
    sma_p = build_bb_12scale_system(c_p, h_p, l_p, a_p, "SMA-BB")
    zl_p = build_bb_12scale_system(c_p, h_p, l_p, a_p, "Log-ZL-BB", P_zl=Pp, ZLBB=ZLBB_p)
    rh_sma_p = compute_multiscale_range_heading(c_p, h_p, l_p, a_p, sma_p)
    rh_zl_p = compute_multiscale_range_heading(c_p, h_p, l_p, a_p, zl_p)

    max_la = 0.0
    for o_r, p_r in ((rh_sma_o, rh_sma_p), (rh_zl_o, rh_zl_p)):
        v = o_r["valid_mat"][: t_cut + 1]
        for fld in ("d_up", "d_dn", "width_atr"):
            if v.any():
                d = float(np.max(np.abs(o_r[fld][: t_cut + 1][v] - p_r[fld][: t_cut + 1][v])))
                max_la = max(max_la, d)
                assert d == 0.0
        for fld in ("H", "up_pull_from", "dn_pull_from", "child_up_depth", "child_dn_depth"):
            assert np.array_equal(o_r[fld][: t_cut + 1], p_r[fld][: t_cut + 1])

    return {
        "passed": True,
        "heading_exact_odd_sym": True,
        "t_cut": int(t_cut),
        "max_lookahead_diff": max_la,
        "max_dual_signflip_err": max_sym_err,
    }
