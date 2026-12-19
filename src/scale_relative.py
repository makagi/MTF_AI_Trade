"""Scale-Relative Universal Model library (`CONC-SCL-001`, Dev Issue #209).

Provides strictly causal, strictly dual log-symmetric (`P_tilde = P0^2 / P`,
swapping `high <-> low`), timeframe-agnostic primitives for:
  1. Log-geometric scale ladder state (`compute_scale_ladder_state`)
  2. Focal-scale relative stencil extraction with zero absolute timeframe/period
     names and explicit Even / Odd parity separation (`build_scale_relative_stencil`)
  3. Scale-covariant dual log-symmetric ZigZag (`compute_scale_covariant_zigzag`)
  4. Scale-covariant ideal-information Oracle targets `I1*..I5*` with explicit
     `confirm_idx` arrays for exact Purged Walk-Forward (`build_scale_covariant_targets`)
  5. Universal cross-scale weight-shared linear/logistic models & LOSO /
     Extrapolation / Per-Scale Purged Expanding WF audit
  6. Focal-scale 5-state situational spectrum (`S1_Trend..S5_CounterTide`) and
     non-fractal friction-viability boundary (`classify_scale_k_situation`).
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from src.config import STANDARD_FRICTION_COST
from src.mtf_bb_field import TRIAD_KERNEL, calc_log_atr, convolve_triad_layer, invert_ohlc_log_dual

# ==============================================================================
# 1. CONSTANTS
# ==============================================================================

DEFAULT_SCALE_LADDER: tuple[int, ...] = (
    5,
    8,
    13,
    21,
    34,
    55,
    89,
    144,
    233,
    377,
    610,
    987,
    1597,
)
DEFAULT_FOCAL_INDICES: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)
EXTENDED_CASCADE_LADDER: tuple[int, ...] = (
    5,
    8,
    13,
    21,
    34,
    55,
    89,
    144,
    233,
    377,
    610,
    987,
    1597,
    2584,
    4181,
)
EXTENDED_FOCAL_INDICES: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9, 10)
RELATIVE_OFFSETS: tuple[int, ...] = (-2, -1, 0, 1, 2, 3, 4)

FEATURE_FAMILIES: tuple[str, ...] = (
    "F1_Local_Geom",
    "F2_Sub_VolEnergy",
    "F3_Parent_TriadRel",
    "F4_Rel_PhaseOsc",
    "F5_Rel_BandMem",
)

# Feature-Role Specialization per CONC-SCL-001 §4.2
TARGET_SPECIALIZED_FAMILIES: dict[str, tuple[str, ...]] = {
    "I2": ("F2_Sub_VolEnergy", "F1_Local_Geom", "F5_Rel_BandMem"),
    "I3": ("F1_Local_Geom", "F3_Parent_TriadRel", "F5_Rel_BandMem"),
    "I4": ("F1_Local_Geom", "F3_Parent_TriadRel", "F4_Rel_PhaseOsc", "F5_Rel_BandMem"),
    "I5": ("F2_Sub_VolEnergy", "F3_Parent_TriadRel", "F5_Rel_BandMem"),
}

TARGET_SPECS: dict[str, dict[str, str]] = {
    "Y_I1_ret": {"group": "I1", "kind": "reg", "parity": "odd"},
    "Y_I2_log_rv": {"group": "I2", "kind": "reg", "parity": "even"},
    "Y_I2_sym_mae": {"group": "I2", "kind": "reg", "parity": "even"},
    "Y_I3_lvl_hold": {"group": "I3", "kind": "clf", "parity": "even"},
    "Y_I4_rev_near": {"group": "I4", "kind": "clf", "parity": "even"},
    "Y_I4_exhaust": {"group": "I4", "kind": "clf", "parity": "even"},
    "Y_I4_swing_rev": {"group": "I4", "kind": "clf", "parity": "even"},
    "Y_I4_whipsaw": {"group": "I4", "kind": "clf", "parity": "even"},
    "Y_I5_eff_ratio": {"group": "I5", "kind": "reg", "parity": "even"},
    "Y_I5_macro_trend": {"group": "I5", "kind": "clf", "parity": "even"},
}

FIVE_STATE_NAMES: tuple[str, ...] = (
    "S1_Trend",
    "S2_MacroBox",
    "S3_Exhaust",
    "S4_Turbulence",
    "S5_CounterTide",
)

FRICTION_MIN_MARGIN: float = 8.0


# ==============================================================================
# 2. STRICTLY CAUSAL, DUAL-SYMMETRIC LOW-LEVEL NUMERICAL PRIMITIVES
# ==============================================================================

def _shift_causal(arr: np.ndarray, lag: int) -> np.ndarray:
    """Strictly causal lag shift (`out[t] = arr[t - lag]`, NaN for `t < lag`)."""
    n = len(arr)
    out = np.full(n, np.nan, dtype=float)
    if lag <= 0:
        return arr.astype(float, copy=True)
    if lag < n:
        out[lag:] = arr[:-lag]
    return out


def _two_pass_rolling_mean_std(arr: np.ndarray, win: int) -> tuple[np.ndarray, np.ndarray]:
    """Chunked vectorized two-pass centered rolling mean & population std.

    Avoids cumulative rolling drift and preserves exact dual log-symmetry
    (`std(C - x) == std(x)` to machine precision) even for large `win` and `n`.
    """
    n = len(arr)
    mid = np.full(n, np.nan, dtype=float)
    std = np.full(n, np.nan, dtype=float)
    if win < 1 or n < win:
        return mid, std

    view = np.lib.stride_tricks.sliding_window_view(arr, win)
    m = view.shape[0]
    chunk = max(128, int(2_000_000 // max(win, 1)))
    for i0 in range(0, m, chunk):
        i1 = min(m, i0 + chunk)
        blk = view[i0:i1]
        mu = np.mean(blk, axis=1)
        diff = blk - mu[:, None]
        sd = np.sqrt(np.mean(diff * diff, axis=1))
        mid[i0 + win - 1 : i1 + win - 1] = mu
        std[i0 + win - 1 : i1 + win - 1] = sd
    return mid, std


def _two_pass_rolling_mean(arr: np.ndarray, win: int) -> np.ndarray:
    """Chunked vectorized exact rolling mean requiring all `win` entries finite."""
    n = len(arr)
    out = np.full(n, np.nan, dtype=float)
    if win < 1 or n < win:
        return out
    view = np.lib.stride_tricks.sliding_window_view(arr, win)
    m = view.shape[0]
    chunk = max(128, int(2_000_000 // max(win, 1)))
    for i0 in range(0, m, chunk):
        i1 = min(m, i0 + chunk)
        blk = view[i0:i1]
        ok = np.all(np.isfinite(blk), axis=1)
        safe = np.where(ok[:, None], blk, 0.0)
        out[i0 + win - 1 : i1 + win - 1] = np.where(ok, np.mean(safe, axis=1), np.nan)
    return out


def _rolling_causal_pct_rank_vec(arr: np.ndarray, win: int, tol: float = 1e-12) -> np.ndarray:
    """Vectorized strictly causal rolling percentile rank in `[0, 1]` with `1e-12` mid-rank."""
    n = len(arr)
    out = np.full(n, np.nan, dtype=float)
    if win < 2 or n < win:
        return out
    view = np.lib.stride_tricks.sliding_window_view(arr, win)
    m = view.shape[0]
    denom = float(win - 1)
    chunk = max(128, int(1_500_000 // max(win, 1)))
    for i0 in range(0, m, chunk):
        i1 = min(m, i0 + chunk)
        blk = view[i0:i1]
        ok = np.all(np.isfinite(blk), axis=1)
        cur = blk[:, -1:]
        prev = blk[:, :-1]
        n_lt = np.sum(prev < cur - tol, axis=1)
        n_eq = np.sum(np.abs(prev - cur) <= tol, axis=1)
        out[i0 + win - 1 : i1 + win - 1] = np.where(ok, (n_lt + 0.5 * n_eq) / denom, np.nan)
    return out


def _expanding_causal_z(arr: np.ndarray, min_samples: int = 30, clip_abs: float = 3.0) -> np.ndarray:
    """Strictly causal online Welford z-score over finite observations (NaN before warmup)."""
    n = len(arr)
    out = np.full(n, np.nan, dtype=float)
    cnt = 0
    mean = 0.0
    m2 = 0.0
    for i in range(n):
        v = float(arr[i])
        if not np.isfinite(v):
            continue
        cnt += 1
        d1 = v - mean
        mean += d1 / float(cnt)
        d2 = v - mean
        m2 += d1 * d2
        if cnt >= min_samples:
            sd = float(np.sqrt(m2 / float(cnt))) if m2 > 1e-24 else 1.0
            out[i] = float(np.clip((v - mean) / max(sd, 1e-12), -clip_abs, clip_abs))
    return out


def _safe_nanmean_cols(mat: np.ndarray) -> np.ndarray:
    """Row-wise mean ignoring NaNs without RuntimeWarning on all-NaN rows."""
    fin = np.isfinite(mat)
    cnt = np.sum(fin, axis=1)
    s = np.sum(np.where(fin, mat, 0.0), axis=1)
    return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)


def _safe_nanmax_cols(mat: np.ndarray) -> np.ndarray:
    """Row-wise max ignoring NaNs without RuntimeWarning on all-NaN rows."""
    fin = np.isfinite(mat)
    cnt = np.sum(fin, axis=1)
    filled = np.where(fin, mat, -np.inf)
    mx = np.max(filled, axis=1)
    return np.where(cnt > 0, mx, np.nan)


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35.0, 35.0)))


# ==============================================================================
# 3. SCALE LADDER STATE COMPUTATION
# ==============================================================================

def compute_scale_ladder_state(
    df: pd.DataFrame,
    ladder: tuple[int, ...] = DEFAULT_SCALE_LADDER,
    atr_period: int = 20,
    band_sigma: float = 2.0,
    sigma_mode: str = "covariant",
) -> dict[str, Any]:
    """Compute strictly causal, dual log-symmetric per-scale ladder state.

    Works agnostically across any OHLC timeframe (`1m`, `1H`, `4H`, `1D`, ...)
    and any strictly increasing integer scale tuple `ladder`.
    When ``sigma_mode == "covariant"``, uses scale-covariant ``atr_s = rolling_mean(tr_log, S)``
    so ``sigma_s = sqrt(S) * atr_s`` tracks scale-matched volatility; ``"fixed_atr"``
    uses global ``atr20`` for backward compatibility / ablation.
    """
    if len(ladder) < 7:
        raise ValueError(f"Scale ladder must contain at least 7 scales for offsets -2..+4; got {ladder}")
    if any(int(s) < 3 for s in ladder) or list(ladder) != sorted(set(int(s) for s in ladder)):
        raise ValueError(f"Scale ladder must be strictly increasing integers >= 3; got {ladder}")
    if sigma_mode not in ("covariant", "fixed_atr"):
        raise ValueError(f"Unsupported sigma_mode '{sigma_mode}'; expected 'covariant' or 'fixed_atr'")

    close = df["close"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    n = len(close)

    lc = np.log(close)
    lh = np.log(high)
    ll = np.log(low)
    tr_log = np.empty(n, dtype=float)
    if n > 0:
        tr_log[0] = lh[0] - ll[0]
    if n > 1:
        pc = lc[:-1]
        tr_log[1:] = np.maximum(
            lh[1:] - ll[1:],
            np.maximum(np.abs(lh[1:] - pc), np.abs(ll[1:] - pc)),
        )
    atr20 = calc_log_atr(lh, ll, lc, period=atr_period)

    r1 = np.full(n, np.nan, dtype=float)
    if n > 1:
        r1[1:] = lc[1:] - lc[:-1]
    r1_sq = r1 * r1
    abs_r1 = np.abs(r1)

    s_lh = pd.Series(lh)
    s_ll = pd.Series(ll)
    s_abs_r1 = pd.Series(abs_r1)

    vol_z_base = _expanding_causal_z(np.log(np.maximum(atr20, 1e-8)), min_samples=30, clip_abs=3.0)
    sigma_mult = float(band_sigma)

    scales_dict: dict[int, dict[str, Any]] = {}
    for s in ladder:
        S = int(s)
        d_s = max(1, int(round(S / 5.0)))
        win_sq = min(600, max(12, int(round(2.5 * S))))
        sm_st = max(1, int(round(0.10 * S)))
        min_z_s = max(20, min(300, S))

        atr_s = _two_pass_rolling_mean(tr_log, S) if sigma_mode == "covariant" else atr20
        fin_atr_s = np.isfinite(atr_s)
        atr_s_safe = np.maximum(atr_s, 1e-8)

        # Two-pass centered rolling mean and std in log-price space
        mid, raw_std = _two_pass_rolling_mean_std(lc, S)
        std = np.where(np.isfinite(raw_std), np.maximum(raw_std, 1e-8), np.nan)

        sigma_s = np.where(fin_atr_s, np.sqrt(float(S)) * atr_s, np.nan)
        sigma_s_safe = np.maximum(sigma_s, 1e-8)

        width_raw = 2.0 * sigma_mult * std
        width_norm = np.where(
            np.isfinite(width_raw) & fin_atr_s,
            width_raw / (sigma_s_safe + 1e-8),
            np.nan,
        )
        sq_pct = _rolling_causal_pct_rank_vec(width_raw, win_sq, tol=1e-12)

        w_shift = _shift_causal(width_raw, d_s)
        exp_rate = np.where(
            np.isfinite(width_raw) & np.isfinite(w_shift),
            (width_raw - w_shift) / (w_shift + 1e-8),
            np.nan,
        )

        pos = np.where(
            np.isfinite(mid) & np.isfinite(std),
            (lc - mid) / (sigma_mult * std + 1e-8),
            np.nan,
        )

        mid_s1 = _shift_causal(mid, d_s)
        mid_s2 = _shift_causal(mid, 2 * d_s)
        # Scale-invariant Brownian normalization: std(mid[t] - mid[t-d_s]) ~ sqrt(d_s) * atr_s
        denom_slope = np.sqrt(float(d_s)) * atr_s_safe + 1e-8
        slope_mid = np.where(
            np.isfinite(mid) & np.isfinite(mid_s1) & fin_atr_s,
            (mid - mid_s1) / denom_slope,
            np.nan,
        )
        curv_mid = np.where(
            np.isfinite(mid) & np.isfinite(mid_s1) & np.isfinite(mid_s2) & fin_atr_s,
            (mid - 2.0 * mid_s1 + mid_s2) / denom_slope,
            np.nan,
        )

        # Exact dual-symmetric rolling log-high/low swings & smoothed stochastic
        l_swing_up = s_lh.rolling(S, min_periods=S).max().to_numpy(dtype=float)
        l_swing_dn = s_ll.rolling(S, min_periods=S).min().to_numpy(dtype=float)
        span_sw = l_swing_up - l_swing_dn
        # Cancellation-free symmetric formula: ((lc - lo) - (hi - lc)) / (2 * (hi - lo))
        raw_stoch = np.where(
            np.isfinite(span_sw),
            np.where(
                span_sw > 1e-12,
                np.clip(((lc - l_swing_dn) - (l_swing_up - lc)) / (2.0 * np.maximum(span_sw, 1e-12)), -0.5, 0.5),
                0.0,
            ),
            np.nan,
        )
        stoch_d = _two_pass_rolling_mean(raw_stoch, sm_st)

        # Scale-covariant dual-odd AFS = SMA(K(S), S) centered in [-0.5, +0.5], plus slope & curv
        afs_s = _two_pass_rolling_mean(raw_stoch, S)
        afs_s1 = _shift_causal(afs_s, d_s)
        afs_s2 = _shift_causal(afs_s, 2 * d_s)
        sqrt_ds = float(np.sqrt(float(d_s)))
        afs_slope_s = np.where(
            np.isfinite(afs_s) & np.isfinite(afs_s1),
            (afs_s - afs_s1) / sqrt_ds,
            np.nan,
        )
        afs_curv_s = np.where(
            np.isfinite(afs_s) & np.isfinite(afs_s1) & np.isfinite(afs_s2),
            (afs_s - 2.0 * afs_s1 + afs_s2) / sqrt_ds,
            np.nan,
        )

        # Scale-specific realized volatility & causal expanding vol-z
        rv_sq_mean = _two_pass_rolling_mean(r1_sq, S)
        rv_s = np.where(np.isfinite(rv_sq_mean), np.sqrt(np.maximum(rv_sq_mean, 1e-16)), np.nan)
        vol_z_s = _expanding_causal_z(np.log(np.maximum(std, 1e-8)), min_samples=min_z_s, clip_abs=3.0)

        # Strictly causal, even trailing-edge drop-out cliff magnitude at scale S
        w_cliff = min(max(1, int(round(0.05 * S))), max(1, (S - 1) // 2))
        t_min_cliff = (S - 1) + w_cliff
        cliff_mag = np.full(n, np.nan, dtype=float)
        if t_min_cliff < n:
            idx_c = np.arange(t_min_cliff, n)
            t_drop = idx_c - (S - 1)
            pre_c = np.abs(lc[t_drop] - lc[t_drop - w_cliff])
            post_c = np.abs(lc[t_drop + w_cliff] - lc[t_drop])
            denom_c = np.sqrt(float(w_cliff)) * atr_s_safe[idx_c]
            cliff_mag[idx_c] = np.where(fin_atr_s[idx_c], np.maximum(pre_c, post_c) / denom_c, np.nan)

        # Scale-covariant box-chop primitives: KER, box containment, scale-invariant flip rate
        lc_lag_s = _shift_causal(lc, S)
        path_s = s_abs_r1.rolling(S, min_periods=S).sum().to_numpy(dtype=float)
        ker_s = np.where(
            np.isfinite(lc_lag_s) & np.isfinite(path_s),
            np.clip(np.abs(lc - lc_lag_s) / np.maximum(path_s, 1e-12), 0.0, 1.0),
            np.nan,
        )
        # Box containment in [0, 1]: 1 at midpoint, 0 at high/low extreme (strictly EVEN)
        box_in_s = np.where(
            np.isfinite(span_sw),
            np.where(
                span_sw > 1e-12,
                1.0 - np.abs(np.clip(((lc - l_swing_dn) - (l_swing_up - lc)) / np.maximum(span_sw, 1e-12), -1.0, 1.0)),
                1.0,
            ),
            np.nan,
        )
        # Scale-invariant sign-flip rate across consecutive d_flp returns (0.5 for random walk at ALL scales)
        d_flp = max(1, int(round(0.10 * S)))
        r_d = lc - _shift_causal(lc, d_flp)
        r_d_prev = _shift_causal(r_d, d_flp)
        ok_flp = np.isfinite(r_d) & np.isfinite(r_d_prev)
        flp_ind = np.where(ok_flp, np.where(r_d * r_d_prev < -1e-24, 1.0, 0.0), np.nan)
        flip_rate_s = _two_pass_rolling_mean(flp_ind, S)

        box_chop_s = np.where(
            np.isfinite(ker_s) & np.isfinite(box_in_s) & np.isfinite(flip_rate_s),
            ((1.0 - ker_s) + box_in_s + flip_rate_s) / 3.0,
            np.nan,
        )

        scales_dict[S] = {
            "scale": S,
            "d_k": d_s,
            "win_sq": win_sq,
            "sm_st": sm_st,
            "atr_s": atr_s,
            "mid": mid,
            "std": std,
            "width_raw": width_raw,
            "width_norm": width_norm,
            "sq_pct": sq_pct,
            "exp_rate": exp_rate,
            "pos": pos,
            "slope_mid": slope_mid,
            "curv_mid": curv_mid,
            "l_swing_up": l_swing_up,
            "l_swing_dn": l_swing_dn,
            "stoch_d": stoch_d,
            "afs": afs_s,
            "afs_slope": afs_slope_s,
            "afs_curv": afs_curv_s,
            "sigma": sigma_s,
            "rv": rv_s,
            "vol_z": vol_z_s,
            "cliff_mag": cliff_mag,
            "ker": ker_s,
            "box_in": box_in_s,
            "flip_rate": flip_rate_s,
            "box_chop": box_chop_s,
        }

    return {
        "index": pd.DatetimeIndex(df.index),
        "n": n,
        "ladder": tuple(int(s) for s in ladder),
        "atr_period": int(atr_period),
        "band_sigma": sigma_mult,
        "sigma_mode": sigma_mode,
        "close": close,
        "lc": lc,
        "lh": lh,
        "ll": ll,
        "atr20": atr20,
        "vol_z_base": vol_z_base,
        "scales": scales_dict,
    }


# ==============================================================================
# 4. FOCAL-SCALE RELATIVE STENCIL BUILDER (ZERO ABSOLUTE PERIOD NAMES)
# ==============================================================================

def _compute_scale_leg_maturity(
    pos_k: np.ndarray,
    lc: np.ndarray,
    sigma_k: np.ndarray,
    scale_k: int,
    tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal, scale-normalized leg log-age (EVEN) and signed excursion (ODD)."""
    n = len(lc)
    log_age = np.full(n, np.nan, dtype=float)
    leg_exc_signed = np.full(n, np.nan, dtype=float)
    inv_sk = 1.0 / float(scale_k)
    last_flip = -1
    prev_sign = 0

    for t in range(n):
        p = float(pos_k[t])
        sig = float(sigma_k[t])
        if not (np.isfinite(p) and np.isfinite(sig) and sig > 1e-12):
            continue
        if p > tol:
            sgn = 1
        elif p < -tol:
            sgn = -1
        else:
            sgn = prev_sign if prev_sign != 0 else 0
        if sgn == 0:
            continue
        if prev_sign == 0 or sgn != prev_sign:
            last_flip = t
            prev_sign = sgn
        dt_age = float(t - last_flip)
        log_age[t] = float(np.log1p(dt_age * inv_sk))
        leg_exc_signed[t] = (float(lc[t]) - float(lc[last_flip])) / max(sig, 1e-8)
    return log_age, leg_exc_signed


def build_scale_relative_stencil(
    ladder_state: dict[str, Any],
    k_idx: int,
    include_f6: bool = False,
) -> dict[str, Any]:
    """Extract focal-scale `k_idx` relative stencil with strict Even/Odd parity separation.

    Validates `k_idx - 2 >= 0` and `k_idx + 4 < len(ladder)`.
    Produces ZERO absolute timeframe or period tokens in feature names.
    When `include_f6=True`, appends 44 strictly EVEN `F6_Cascade_Pyramid` features
    (HAR-style cascade log-RV/log-ATR ratios, local 7-scale Gaussian+Laplacian pyramid,
    and squeeze-to-expansion cascade differentials) established in CS-23 (`K-169`).
    """
    ladder: tuple[int, ...] = ladder_state["ladder"]
    if k_idx - 2 < 0 or k_idx + 4 >= len(ladder):
        raise ValueError(
            f"k_idx={k_idx} out of valid stencil range [2, {len(ladder) - 5}] for ladder of length {len(ladder)}"
        )

    n = int(ladder_state["n"])
    lc: np.ndarray = ladder_state["lc"]
    scales = ladder_state["scales"]

    s_sub2 = scales[ladder[k_idx - 2]]
    s_sub1 = scales[ladder[k_idx - 1]]
    s_self = scales[ladder[k_idx]]
    s_par1 = scales[ladder[k_idx + 1]]
    s_par2 = scales[ladder[k_idx + 2]]
    s_par3 = scales[ladder[k_idx + 3]]
    s_par4 = scales[ladder[k_idx + 4]]

    S_k = int(ladder[k_idx])
    d_k = int(s_self["d_k"])
    sigma_k = s_self["sigma"]
    sigma_k_safe = np.maximum(sigma_k, 1e-8)
    fin_sig = np.isfinite(sigma_k)

    # --- F1_Local_Geom ---
    self_leg_log_age, self_leg_exc_signed = _compute_scale_leg_maturity(
        s_self["pos"], lc, sigma_k, S_k
    )
    f1_even: dict[str, np.ndarray] = {
        "self_width_norm": s_self["width_norm"],
        "self_sq_pct": s_self["sq_pct"],
        "self_exp_rate": s_self["exp_rate"],
        "self_abs_pos": np.abs(s_self["pos"]),
        "self_abs_slope": np.abs(s_self["slope_mid"]),
        "self_abs_curv": np.abs(s_self["curv_mid"]),
        "self_pos_x_slope": s_self["pos"] * s_self["slope_mid"],
        "self_slope_x_curv": s_self["slope_mid"] * s_self["curv_mid"],
        "self_leg_log_age": self_leg_log_age,
        "self_abs_leg_exc": np.abs(self_leg_exc_signed),
    }
    f1_odd: dict[str, np.ndarray] = {
        "self_pos": s_self["pos"],
        "self_slope": s_self["slope_mid"],
        "self_curv": s_self["curv_mid"],
        "self_leg_exc_signed": self_leg_exc_signed,
    }

    # --- F2_Sub_VolEnergy ---
    sub2_self_vol_ratio = np.where(
        np.isfinite(s_sub2["rv"]) & np.isfinite(s_self["rv"]),
        np.log(np.maximum(s_sub2["rv"], 1e-8) / np.maximum(s_self["rv"], 1e-8)),
        np.nan,
    )
    sub1_self_width_ratio = np.where(
        np.isfinite(s_sub1["width_norm"]) & np.isfinite(s_self["width_norm"]),
        s_sub1["width_norm"] / np.maximum(s_self["width_norm"], 1e-6),
        np.nan,
    )
    sub2_self_width_ratio = np.where(
        np.isfinite(s_sub2["width_norm"]) & np.isfinite(s_self["width_norm"]),
        s_sub2["width_norm"] / np.maximum(s_self["width_norm"], 1e-6),
        np.nan,
    )
    f2_even: dict[str, np.ndarray] = {
        "sub2_width_norm": s_sub2["width_norm"],
        "sub1_width_norm": s_sub1["width_norm"],
        "sub2_sq_pct": s_sub2["sq_pct"],
        "sub1_sq_pct": s_sub1["sq_pct"],
        "sub2_exp_rate": s_sub2["exp_rate"],
        "sub2_vol_z": s_sub2["vol_z"],
        "sub1_vol_z": s_sub1["vol_z"],
        "self_vol_z": s_self["vol_z"],
        "sub2_self_vol_ratio": sub2_self_vol_ratio,
        "sub1_self_width_ratio": sub1_self_width_ratio,
        "sub2_self_width_ratio": sub2_self_width_ratio,
    }
    f2_odd: dict[str, np.ndarray] = {
        "sub2_pos": s_sub2["pos"],
        "sub2_slope": s_sub2["slope_mid"],
        "sub1_slope": s_sub1["slope_mid"],
    }

    # --- F3_Parent_TriadRel (2-scale & 3+ scale relational primitives) ---
    t_sub2 = np.tanh(s_sub2["slope_mid"])
    t_self = np.tanh(s_self["slope_mid"])
    t_par2 = np.tanh(s_par2["slope_mid"])
    t_par4 = np.tanh(s_par4["slope_mid"])

    rel_tide_align = t_self * t_par2
    rel_macro_tide_align = t_self * t_par4
    triad_coh_sub_self_par = (t_sub2 * t_self + t_self * t_par2 + t_sub2 * t_par2) / 3.0
    triad_coh_self_par_macro = (t_self * t_par2 + t_par2 * t_par4 + t_self * t_par4) / 3.0

    sub_self_pos_shear_signed = s_sub2["pos"] - s_self["pos"]
    sub_self_slope_shear_signed = s_sub2["slope_mid"] - s_self["slope_mid"]
    triad_curv_diff_signed = s_sub1["curv_mid"] - 2.0 * s_self["curv_mid"] + s_par1["curv_mid"]

    f3_even: dict[str, np.ndarray] = {
        "par2_width_norm": s_par2["width_norm"],
        "par4_width_norm": s_par4["width_norm"],
        "par2_sq_pct": s_par2["sq_pct"],
        "par4_sq_pct": s_par4["sq_pct"],
        "par2_abs_pos": np.abs(s_par2["pos"]),
        "par4_abs_pos": np.abs(s_par4["pos"]),
        "par2_abs_slope": np.abs(s_par2["slope_mid"]),
        "par4_abs_slope": np.abs(s_par4["slope_mid"]),
        "rel_tide_align": rel_tide_align,
        "rel_macro_tide_align": rel_macro_tide_align,
        "triad_coh_sub_self_par": triad_coh_sub_self_par,
        "triad_coh_self_par_macro": triad_coh_self_par_macro,
        "triad_curv_diff": np.abs(triad_curv_diff_signed),
        "sub_self_pos_shear": np.abs(sub_self_pos_shear_signed),
        "sub_self_slope_shear": np.abs(sub_self_slope_shear_signed),
        "abs_pos_self_x_par2": np.abs(s_self["pos"]) * np.abs(s_par2["pos"]),
        "abs_pos_par2_x_par4": np.abs(s_par2["pos"]) * np.abs(s_par4["pos"]),
    }
    f3_odd: dict[str, np.ndarray] = {
        "par2_pos": s_par2["pos"],
        "par2_slope": s_par2["slope_mid"],
        "par4_pos": s_par4["pos"],
        "par4_slope": s_par4["slope_mid"],
        "sub_self_pos_shear_signed": sub_self_pos_shear_signed,
        "sub_self_slope_shear_signed": sub_self_slope_shear_signed,
        "triad_curv_diff_signed": triad_curv_diff_signed,
    }

    # --- F4_Rel_PhaseOsc ---
    st_stack = np.column_stack(
        [s_sub2["stoch_d"], s_sub1["stoch_d"], s_self["stoch_d"], s_par1["stoch_d"], s_par2["stoch_d"]]
    )
    rel_stoch_shear_signed = s_sub2["stoch_d"] - s_par2["stoch_d"]
    self_stoch_vel = s_self["stoch_d"] - _shift_causal(s_self["stoch_d"], d_k)
    f4_even: dict[str, np.ndarray] = {
        "self_abs_stoch": np.abs(s_self["stoch_d"]),
        "sub2_abs_stoch": np.abs(s_sub2["stoch_d"]),
        "par2_abs_stoch": np.abs(s_par2["stoch_d"]),
        "rel_mean_abs_stoch": _safe_nanmean_cols(np.abs(st_stack)),
        "rel_abs_stoch_shear": np.abs(rel_stoch_shear_signed),
        "self_abs_stoch_vel": np.abs(self_stoch_vel),
        "rel_stoch_align_sub_par": s_sub2["stoch_d"] * s_par2["stoch_d"],
    }
    f4_odd: dict[str, np.ndarray] = {
        "self_stoch": s_self["stoch_d"],
        "rel_stoch_shear_signed": rel_stoch_shear_signed,
    }

    # --- F5_Rel_BandMem (Band-integrated [k+1 .. k+4] memory operators) ---
    upper_band = (s_par1, s_par2, s_par3, s_par4)

    # 1) Multi-scale cliff density & max magnitude across [k+1 .. k+4]
    cliff_mat = np.column_stack([sc["cliff_mag"] for sc in upper_band])
    cliff_fin = np.isfinite(cliff_mat)
    cliff_cnt = np.sum(cliff_fin, axis=1)
    cliff_hits = np.sum(cliff_fin & (cliff_mat >= 1.0), axis=1)
    band_cliff_density = np.where(cliff_cnt > 0, cliff_hits / np.maximum(cliff_cnt, 1), np.nan)
    band_cliff_max = _safe_nanmax_cols(cliff_mat)

    # 2) Symmetric opposing wall density across [k+1 .. k+4]
    wall_lg_cols: list[np.ndarray] = []
    wall_sh_cols: list[np.ndarray] = []
    for sc in upper_band:
        mj = sc["mid"]
        sj = sc["slope_mid"]
        ok_w = np.isfinite(mj) & np.isfinite(sj) & fin_sig
        d_up = np.maximum(0.0, (mj - lc) / sigma_k_safe)
        d_dn = np.maximum(0.0, (lc - mj) / sigma_k_safe)
        w_lg = np.where(
            ok_w,
            np.where((mj > lc + 1e-12) & (sj < -1e-12), np.exp(-d_up) * np.tanh(np.abs(sj)), 0.0),
            np.nan,
        )
        w_sh = np.where(
            ok_w,
            np.where((lc > mj + 1e-12) & (sj > 1e-12), np.exp(-d_dn) * np.tanh(np.abs(sj)), 0.0),
            np.nan,
        )
        wall_lg_cols.append(w_lg)
        wall_sh_cols.append(w_sh)
    opp_wall_long = _safe_nanmean_cols(np.column_stack(wall_lg_cols))
    opp_wall_short = _safe_nanmean_cols(np.column_stack(wall_sh_cols))
    band_opp_wall_sym = opp_wall_long + opp_wall_short
    band_opp_wall_asym = opp_wall_long - opp_wall_short

    # 3) Macro-parent box chop across [k+1 .. k+4]
    band_macro_box_chop = _safe_nanmean_cols(np.column_stack([sc["box_chop"] for sc in upper_band]))
    band_macro_ker = _safe_nanmean_cols(np.column_stack([sc["ker"] for sc in upper_band]))
    band_macro_box_in = _safe_nanmean_cols(np.column_stack([sc["box_in"] for sc in upper_band]))

    # 4) Adjacent-pair opposite-slope future intersection urgency across (k-1..k+4)
    pair_chain = (
        (s_sub1, s_self),
        (s_self, s_par1),
        (s_par1, s_par2),
        (s_par2, s_par3),
        (s_par3, s_par4),
    )
    urg_cols: list[np.ndarray] = []
    room_cols: list[np.ndarray] = []
    for sa, sb in pair_chain:
        ms = sa["mid"]
        ml = sb["mid"]
        da = float(sa["d_k"])
        db = float(sb["d_k"])
        Sl = float(sb["scale"])
        vs = (ms - _shift_causal(ms, int(da))) / da
        vl = (ml - _shift_causal(ml, int(db))) / db
        dv = vs - vl
        warm = np.isfinite(vs) & np.isfinite(vl) & fin_sig
        opp = warm & (vs * vl < -1e-24) & (np.abs(dv) > 1e-12)
        tau = np.where(opp, -(ms - ml) / np.where(opp, dv, 1.0), np.nan)
        valid_ix = opp & (tau > 0.0) & (tau <= 4.0 * Sl)
        urg_k = np.where(valid_ix, 1.0 / (1.0 + tau / Sl), 0.0)
        p_star = ms + vs * np.where(valid_ix, tau, 0.0)
        room_k = np.where(valid_ix, np.tanh(((p_star - lc) / sigma_k_safe) / 1.5), 0.0)
        urg_cols.append(np.where(warm, urg_k, np.nan))
        room_cols.append(np.where(warm, room_k, np.nan))
    band_ix_urgency = _safe_nanmean_cols(np.column_stack(urg_cols))
    band_ix_room_signed = _safe_nanmean_cols(np.column_stack(room_cols))

    # 5) Ribbon spread & boundary asymmetry over [k .. k+4]
    rib_mat = np.column_stack([s_self["mid"], s_par1["mid"], s_par2["mid"], s_par3["mid"], s_par4["mid"]])
    rib_fin = np.all(np.isfinite(rib_mat), axis=1) & fin_sig
    rib_safe = np.where(rib_fin[:, None], rib_mat, 0.0)
    rib_mean = np.where(rib_fin, np.mean(rib_safe, axis=1), np.nan)
    rib_diff = np.where(rib_fin[:, None], rib_safe - np.where(rib_fin, rib_mean, 0.0)[:, None], 0.0)
    rib_std = np.where(rib_fin, np.sqrt(np.mean(rib_diff * rib_diff, axis=1)), np.nan)
    band_ribbon_spread = np.where(rib_fin, rib_std / sigma_k_safe, np.nan)
    band_ribbon_asym = np.where(rib_fin, (lc - rib_mean) / sigma_k_safe, np.nan)

    lu = s_self["l_swing_up"]
    ld = s_self["l_swing_dn"]
    sw_span = lu - ld
    band_bnd_bias = np.where(
        np.isfinite(lu) & np.isfinite(ld),
        np.where(sw_span > 1e-12, ((lu - lc) - (lc - ld)) / np.maximum(sw_span, 1e-12), 0.0),
        np.nan,
    )

    f5_even: dict[str, np.ndarray] = {
        "band_cliff_density": band_cliff_density,
        "band_cliff_max": band_cliff_max,
        "band_opp_wall_sym": band_opp_wall_sym,
        "band_macro_box_chop": band_macro_box_chop,
        "band_macro_ker": band_macro_ker,
        "band_macro_box_in": band_macro_box_in,
        "band_ix_urgency": band_ix_urgency,
        "band_ribbon_spread": band_ribbon_spread,
    }
    f5_odd: dict[str, np.ndarray] = {
        "band_ribbon_asym": band_ribbon_asym,
        "band_bnd_bias": band_bnd_bias,
        "band_opp_wall_asym": band_opp_wall_asym,
        "band_ix_room_signed": band_ix_room_signed,
    }

    even_by_fam = {
        "F1_Local_Geom": f1_even,
        "F2_Sub_VolEnergy": f2_even,
        "F3_Parent_TriadRel": f3_even,
        "F4_Rel_PhaseOsc": f4_even,
        "F5_Rel_BandMem": f5_even,
    }
    odd_by_fam = {
        "F1_Local_Geom": f1_odd,
        "F2_Sub_VolEnergy": f2_odd,
        "F3_Parent_TriadRel": f3_odd,
        "F4_Rel_PhaseOsc": f4_odd,
        "F5_Rel_BandMem": f5_odd,
    }

    even_names: list[str] = []
    even_cols: list[np.ndarray] = []
    families: dict[str, list[str]] = {}
    for fam in FEATURE_FAMILIES:
        f_names = list(even_by_fam[fam].keys())
        families[fam] = f_names
        for nm in f_names:
            even_names.append(nm)
            even_cols.append(even_by_fam[fam][nm])

    odd_names: list[str] = []
    odd_cols: list[np.ndarray] = []
    odd_families: dict[str, list[str]] = {}
    for fam in FEATURE_FAMILIES:
        f_names = list(odd_by_fam[fam].keys())
        odd_families[fam] = f_names
        for nm in f_names:
            odd_names.append(nm)
            odd_cols.append(odd_by_fam[fam][nm])

    if include_f6:
        atr_k_safe = np.maximum(s_self["atr_s"], 1e-8)
        rv_k_safe = np.maximum(s_self["rv"], 1e-8)
        f6_even: dict[str, np.ndarray] = {}
        for d_off in (-2, -1, 1, 2, 3, 4):
            s_d = scales[ladder[k_idx + d_off]]
            rv_d = np.maximum(s_d["rv"], 1e-8)
            atr_d = np.maximum(s_d["atr_s"], 1e-8)
            f6_even[f"casc_log_rv_ratio_{d_off:+d}"] = np.where(
                np.isfinite(s_d["rv"]) & np.isfinite(s_self["rv"]),
                np.log(rv_d / rv_k_safe),
                np.nan,
            )
            f6_even[f"casc_log_atr_ratio_{d_off:+d}"] = np.where(
                np.isfinite(s_d["atr_s"]) & np.isfinite(s_self["atr_s"]),
                np.log(atr_d / atr_k_safe),
                np.nan,
            )

        def _loc7(extractor) -> np.ndarray:
            return np.column_stack([extractor(scales[ladder[k_idx + d_off]]) for d_off in (-2, -1, 0, 1, 2, 3, 4)])

        f6_mats = {
            "logrv": _loc7(
                lambda sd: np.where(
                    np.isfinite(sd["rv"]) & np.isfinite(s_self["atr_s"]),
                    np.log(np.maximum(sd["rv"], 1e-8) / atr_k_safe),
                    np.nan,
                )
            ),
            "wnorm": _loc7(lambda sd: sd["width_norm"]),
            "sq": _loc7(lambda sd: sd["sq_pct"]),
            "chop": _loc7(lambda sd: sd["box_chop"]),
        }
        for cname, l0 in f6_mats.items():
            l1 = convolve_triad_layer(l0, kernel=TRIAD_KERNEL)
            l2 = convolve_triad_layer(l1, kernel=TRIAD_KERNEL)
            l3 = convolve_triad_layer(l2, kernel=TRIAD_KERNEL)
            f6_even[f"pyr_{cname}_l1c"] = l1[:, 2]
            f6_even[f"pyr_{cname}_l2c"] = l2[:, 1]
            f6_even[f"pyr_{cname}_l3r"] = l3[:, 0]
            f6_even[f"pyr_{cname}_lap01"] = l0[:, 2] - l1[:, 2]
            f6_even[f"pyr_{cname}_lap12"] = l1[:, 2] - l2[:, 1]
            f6_even[f"pyr_{cname}_lap23"] = l2[:, 1] - l3[:, 0]
            f6_even[f"pyr_{cname}_par_sub"] = _safe_nanmean_cols(l0[:, 3:7]) - _safe_nanmean_cols(l0[:, 0:2])

        f6_even["casc_sq_diff_p2"] = s_self["sq_pct"] - s_par2["sq_pct"]
        f6_even["casc_sq_diff_p4"] = s_self["sq_pct"] - s_par4["sq_pct"]
        f6_even["casc_exp_diff_p2"] = s_self["exp_rate"] - s_par2["exp_rate"]
        f6_even["casc_exp_diff_p4"] = s_self["exp_rate"] - s_par4["exp_rate"]

        f6_names = list(f6_even.keys())
        families["F6_Cascade_Pyramid"] = f6_names
        for nm in f6_names:
            even_names.append(nm)
            even_cols.append(f6_even[nm])

    even_mat = np.column_stack(even_cols) if even_cols else np.zeros((n, 0), dtype=float)
    odd_mat = np.column_stack(odd_cols) if odd_cols else np.zeros((n, 0), dtype=float)

    return {
        "k_idx": int(k_idx),
        "scale_k": S_k,
        "even_names": even_names,
        "even_mat": even_mat,
        "odd_names": odd_names,
        "odd_mat": odd_mat,
        "families": families,
        "odd_families": odd_families,
        "target_specialized_families": TARGET_SPECIALIZED_FAMILIES,
    }


def select_stencil_matrix(
    stencil: dict[str, Any],
    families: tuple[str, ...] | list[str] | str | None = None,
    parity: str = "even",
) -> tuple[list[str], np.ndarray]:
    """Slice a stencil's `even_mat` or `odd_mat` by feature family list."""
    if parity == "even":
        all_names: list[str] = stencil["even_names"]
        mat: np.ndarray = stencil["even_mat"]
        fam_map: dict[str, list[str]] = stencil["families"]
    elif parity == "odd":
        all_names = stencil["odd_names"]
        mat = stencil["odd_mat"]
        fam_map = stencil["odd_families"]
    else:
        raise ValueError(f"Unsupported parity: {parity}")

    if families is None or families == "all":
        return list(all_names), mat

    wanted: list[str] = []
    seen: set[str] = set()
    for fam in families:
        if fam not in fam_map:
            raise ValueError(f"Unknown feature family '{fam}'; expected subset of {list(fam_map.keys())}")
        for nm in fam_map[fam]:
            if nm not in seen:
                wanted.append(nm)
                seen.add(nm)
    name_to_idx = {nm: i for i, nm in enumerate(all_names)}
    cols = [name_to_idx[nm] for nm in wanted]
    if not cols:
        return [], np.zeros((mat.shape[0], 0), dtype=float)
    return wanted, mat[:, cols]


# ==============================================================================
# 5. SCALE-COVARIANT DUAL LOG-SYMMETRIC ZIGZAG & TARGETS (I1*..I5*)
# ==============================================================================

def compute_scale_covariant_zigzag(
    lh: np.ndarray,
    ll: np.ndarray,
    lc: np.ndarray,
    delta_arr: np.ndarray,
) -> dict[str, Any]:
    """Exact dual log-symmetric ZigZag with time-varying scale-covariant threshold `delta_arr`.

    Guarantees `0` pivot index/confirm mismatches and exact direction flips (`+1 <-> -1`)
    under `invert_ohlc_log_dual`, with zero lookahead in warmup handling.
    """
    lh_a = np.asarray(lh, dtype=float)
    ll_a = np.asarray(ll, dtype=float)
    lc_a = np.asarray(lc, dtype=float)
    d_a = np.asarray(delta_arr, dtype=float)
    n = len(lc_a)

    empty = {
        "pivots": [],
        "leg_dir": np.zeros(n, dtype=float),
        "next_piv_idx": np.full(n, -1, dtype=int),
        "next_confirm_idx": np.full(n, -1, dtype=int),
        "time_to_rev": np.full(n, np.nan, dtype=float),
        "rem_amp_frac": np.full(n, np.nan, dtype=float),
    }
    if n < 3 or len(d_a) != n:
        return empty

    # Strictly causal start at first finite positive delta (never backfill!)
    valid_d = np.isfinite(d_a) & (d_a > 1e-10)
    if not np.any(valid_d):
        return empty
    t0 = int(np.argmax(valid_d))
    if t0 >= n - 2:
        return empty

    eps = 1e-12
    hi0 = float(lh_a[t0])
    hi_idx = t0
    lo0 = float(ll_a[t0])
    lo_idx = t0
    direction = 0
    pivots: list[dict[str, Any]] = []

    cur_ext = 0.0
    cur_idx = t0
    last_dt = float(d_a[t0])

    for t in range(t0 + 1, n):
        ht = float(lh_a[t])
        lt = float(ll_a[t])
        dt_raw = float(d_a[t])
        if np.isfinite(dt_raw) and dt_raw > 1e-10:
            last_dt = dt_raw
        dt = last_dt

        if direction == 0:
            if ht > hi0 + eps:
                hi0 = ht
                hi_idx = t
            if lt < lo0 - eps:
                lo0 = lt
                lo_idx = t
            up_from_lo = ht - lo0
            dn_from_hi = hi0 - lt
            up_trig = up_from_lo >= dt + eps
            dn_trig = dn_from_hi >= dt + eps
            if up_trig and dn_trig:
                if up_from_lo > dn_from_hi + eps:
                    direction = 1
                    pivots.append({"idx": lo_idx, "px": lo0, "dir": -1, "confirm_idx": t, "delta": dt})
                    cur_ext = ht
                    cur_idx = t
                elif dn_from_hi > up_from_lo + eps:
                    direction = -1
                    pivots.append({"idx": hi_idx, "px": hi0, "dir": 1, "confirm_idx": t, "delta": dt})
                    cur_ext = lt
                    cur_idx = t
                # Exact tie: defer direction lock to next bar to preserve 100% dual symmetry
            elif up_trig:
                direction = 1
                pivots.append({"idx": lo_idx, "px": lo0, "dir": -1, "confirm_idx": t, "delta": dt})
                cur_ext = ht
                cur_idx = t
            elif dn_trig:
                direction = -1
                pivots.append({"idx": hi_idx, "px": hi0, "dir": 1, "confirm_idx": t, "delta": dt})
                cur_ext = lt
                cur_idx = t
        elif direction == 1:
            if ht > cur_ext + eps:
                cur_ext = ht
                cur_idx = t
            if cur_ext - lt >= dt + eps:
                pivots.append({"idx": cur_idx, "px": cur_ext, "dir": 1, "confirm_idx": t, "delta": dt})
                direction = -1
                cur_ext = lt
                cur_idx = t
        else:
            if lt < cur_ext - eps:
                cur_ext = lt
                cur_idx = t
            if ht - cur_ext >= dt + eps:
                pivots.append({"idx": cur_idx, "px": cur_ext, "dir": -1, "confirm_idx": t, "delta": dt})
                direction = 1
                cur_ext = ht
                cur_idx = t

    leg_dir = np.zeros(n, dtype=float)
    next_piv_idx = np.full(n, -1, dtype=int)
    next_confirm_idx = np.full(n, -1, dtype=int)
    time_to_rev = np.full(n, np.nan, dtype=float)
    rem_amp_frac = np.full(n, np.nan, dtype=float)

    for j in range(len(pivots) - 1):
        p0 = pivots[j]
        p1 = pivots[j + 1]
        i0 = int(p0["idx"])
        i1 = int(p1["idx"])
        ld = float(-p0["dir"])
        leg_amp = max(abs(float(p1["px"]) - float(p0["px"])), float(p1["delta"]), 1e-8)
        c1 = int(p1["confirm_idx"])
        px1 = float(p1["px"])
        for t in range(i0, i1):
            leg_dir[t] = ld
            next_piv_idx[t] = i1
            next_confirm_idx[t] = c1
            time_to_rev[t] = float(i1 - t)
            rem_amp_frac[t] = float(np.clip(((px1 - float(lc_a[t])) * ld) / leg_amp, 0.0, 1.5))

    return {
        "pivots": pivots,
        "leg_dir": leg_dir,
        "next_piv_idx": next_piv_idx,
        "next_confirm_idx": next_confirm_idx,
        "time_to_rev": time_to_rev,
        "rem_amp_frac": rem_amp_frac,
    }


def build_scale_covariant_targets(
    df: pd.DataFrame,
    ladder_state: dict[str, Any],
    k_idx: int,
    horizon_mult: float = 1.0,
    zz_sigma_mult: float = 1.0,
    swing_rev_sigma_mult: float = 1.5,
    whipsaw_sigma_mult: float = 0.50,
    barrier_sigma_mult: float = 0.50,
    trend_sigma_mult: float = 0.65,
) -> dict[str, Any]:
    """Compute strictly dual-symmetric, scale-covariant Oracle targets `I1*..I5*` for focal scale `k_idx`.

    Every target is accompanied by an exact `confirm_idx` array so strict Purged
    Walk-Forward (`confirm_idx <= cut_idx`) is enforced with zero leakage.
    """
    ladder: tuple[int, ...] = ladder_state["ladder"]
    if k_idx < 0 or k_idx >= len(ladder):
        raise ValueError(f"k_idx={k_idx} out of range for ladder length {len(ladder)}")

    S_k = int(ladder[k_idx])
    H_k = max(4, int(round(float(horizon_mult) * float(S_k))))

    lc = np.log(df["close"].to_numpy(dtype=float))
    lh = np.log(df["high"].to_numpy(dtype=float))
    ll = np.log(df["low"].to_numpy(dtype=float))
    n = len(lc)

    s_self = ladder_state["scales"][S_k]
    sigma_k = s_self["sigma"]
    l_swing_up = s_self["l_swing_up"]
    l_swing_dn = s_self["l_swing_dn"]

    y_i1_ret = np.full(n, np.nan, dtype=float)
    y_i2_log_rv = np.full(n, np.nan, dtype=float)
    y_i2_sym_mae = np.full(n, np.nan, dtype=float)
    y_i5_eff_ratio = np.full(n, np.nan, dtype=float)
    y_i5_macro_trend = np.full(n, np.nan, dtype=float)
    conf_h = np.full(n, -1, dtype=int)

    if n > H_k + 1:
        m = n - H_k
        idx_t = np.arange(m)
        sig_t = sigma_k[:m]
        ok_t = np.isfinite(sig_t) & (sig_t > 1e-8)

        ret_log = lc[H_k:] - lc[:m]
        y_i1_ret[:m] = np.where(ok_t, ret_log / np.where(ok_t, sig_t, 1.0), np.nan)

        # Forward [t+1 .. t+H_k] max high, min low, and path length via sliding_window_view
        hi_win = np.lib.stride_tricks.sliding_window_view(lh[1:], H_k)
        lo_win = np.lib.stride_tricks.sliding_window_view(ll[1:], H_k)
        max_hi = np.max(hi_win, axis=1)
        min_lo = np.min(lo_win, axis=1)

        rng_norm = np.maximum((max_hi - min_lo) / np.where(ok_t, sig_t, 1.0), 1e-4)
        y_i2_log_rv[:m] = np.where(ok_t, np.log(rng_norm), np.nan)

        up_amp = np.maximum(0.0, (max_hi - lc[:m]) / np.where(ok_t, sig_t, 1.0))
        dn_amp = np.maximum(0.0, (lc[:m] - min_lo) / np.where(ok_t, sig_t, 1.0))
        y_i2_sym_mae[:m] = np.where(ok_t, np.minimum(up_amp, dn_amp), np.nan)

        abs_step = np.abs(np.diff(lc))
        path_len = np.sum(np.lib.stride_tricks.sliding_window_view(abs_step, H_k), axis=1)
        y_i5_eff_ratio[:m] = np.where(
            ok_t,
            np.minimum(1.0, np.abs(ret_log) / np.maximum(path_len, 1e-8)),
            np.nan,
        )
        y_i5_macro_trend[:m] = np.where(
            ok_t,
            np.where(np.abs(ret_log) >= float(trend_sigma_mult) * sig_t + 1e-12, 1.0, 0.0),
            np.nan,
        )
        conf_h[:m] = np.where(ok_t, idx_t + H_k, -1)

    # I3*: Boundary Hold vs Break at scale-k swing boundary contact events
    l_up_prev = _shift_causal(l_swing_up, 1)
    l_dn_prev = _shift_causal(l_swing_dn, 1)
    y_i3_lvl_hold = np.full(n, np.nan, dtype=float)
    lvl_test_dir = np.zeros(n, dtype=int)
    conf_i3 = np.full(n, -1, dtype=int)
    c_b = float(barrier_sigma_mult)

    for t in range(1, max(1, n - H_k)):
        sig = float(sigma_k[t])
        lu = float(l_up_prev[t])
        ld = float(l_dn_prev[t])
        if not (np.isfinite(sig) and sig > 1e-8 and np.isfinite(lu) and np.isfinite(ld)):
            continue
        tol_c = 0.05 * sig
        test_res = (lh[t] >= lu - tol_c) and (lc[t - 1] < lu - 1e-12)
        test_sup = (ll[t] <= ld + tol_c) and (lc[t - 1] > ld + 1e-12)
        if test_sup and not test_res:
            d_b = 1
            lvl = ld
        elif test_res and not test_sup:
            d_b = -1
            lvl = lu
        else:
            continue

        lvl_test_dir[t] = d_b
        ref_t = float(lc[t])
        hold_val = np.nan
        for m_step in range(1, H_k + 1):
            if d_b == 1:
                fav = (float(lh[t + m_step]) - ref_t) / sig
                adv = (lvl - float(ll[t + m_step])) / sig
            else:
                fav = (ref_t - float(ll[t + m_step])) / sig
                adv = (float(lh[t + m_step]) - lvl) / sig
            if adv >= c_b + 1e-12:
                hold_val = 0.0
                break
            if fav >= c_b + 1e-12:
                hold_val = 1.0
                break
        if not np.isfinite(hold_val):
            end_ex = ((float(lc[t + H_k]) - lvl) * float(d_b)) / sig
            hold_val = 1.0 if end_ex > 1e-12 else 0.0
        y_i3_lvl_hold[t] = hold_val
        conf_i3[t] = t + H_k

    # I4*: Scale-covariant dual-symmetric ZigZag reversal hazard & exhaustion
    delta_arr = float(zz_sigma_mult) * sigma_k
    zz = compute_scale_covariant_zigzag(lh, ll, lc, delta_arr)
    t_rev = zz["time_to_rev"]
    rem_f = zz["rem_amp_frac"]
    y_i4_rev_near = np.where(np.isfinite(t_rev), np.where(t_rev <= 0.5 * float(H_k), 1.0, 0.0), np.nan)
    y_i4_exhaust = np.where(np.isfinite(rem_f), np.where(rem_f < 0.25, 1.0, 0.0), np.nan)
    conf_i4 = zz["next_confirm_idx"].copy()

    # I4_v2: Structural 2*sigma_k swing reversal + scale-covariant two-sided whipsaw
    zz_struct = compute_scale_covariant_zigzag(lh, ll, lc, float(swing_rev_sigma_mult) * sigma_k)
    t_rev_struct = zz_struct["time_to_rev"]
    y_i4_swing_rev = np.where(
        np.isfinite(t_rev_struct), np.where(t_rev_struct <= float(H_k), 1.0, 0.0), np.nan
    )
    conf_i4_struct = zz_struct["next_confirm_idx"].copy()
    y_i4_whipsaw = np.where(
        np.isfinite(y_i2_sym_mae),
        np.where(y_i2_sym_mae >= float(whipsaw_sigma_mult) + 1e-12, 1.0, 0.0),
        np.nan,
    )

    return {
        "k_idx": int(k_idx),
        "scale_k": S_k,
        "horizon": H_k,
        "sigma_k": sigma_k,
        "Y_I1_ret": y_i1_ret,
        "Y_I2_log_rv": y_i2_log_rv,
        "Y_I2_sym_mae": y_i2_sym_mae,
        "Y_I3_lvl_hold": y_i3_lvl_hold,
        "lvl_test_dir": lvl_test_dir,
        "Y_I4_rev_near": y_i4_rev_near,
        "Y_I4_exhaust": y_i4_exhaust,
        "Y_I4_swing_rev": y_i4_swing_rev,
        "Y_I4_whipsaw": y_i4_whipsaw,
        "Y_I5_eff_ratio": y_i5_eff_ratio,
        "Y_I5_macro_trend": y_i5_macro_trend,
        "confirm_idx": {
            "Y_I1_ret": conf_h,
            "Y_I2_log_rv": conf_h,
            "Y_I2_sym_mae": conf_h,
            "Y_I3_lvl_hold": conf_i3,
            "Y_I4_rev_near": conf_i4,
            "Y_I4_exhaust": conf_i4,
            "Y_I4_swing_rev": conf_i4_struct,
            "Y_I4_whipsaw": conf_h,
            "Y_I5_eff_ratio": conf_h,
            "Y_I5_macro_trend": conf_h,
        },
        "zigzag": zz,
        "zigzag_struct": zz_struct,
    }


# ==============================================================================
# 6. UNIVERSAL EVEN / ODD LINEAR & LOGISTIC MODELS
# ==============================================================================

def _normalize_weights(n: int, sample_weight: np.ndarray | None) -> np.ndarray:
    if sample_weight is None:
        return np.ones(n, dtype=float)
    w = np.asarray(sample_weight, dtype=float)
    if len(w) != n:
        raise ValueError(f"sample_weight length {len(w)} != n={n}")
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        return np.ones(n, dtype=float)
    return w * (float(n) / w_sum)


def fit_even_ridge(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    lam: float = 25.0,
    sample_weight: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit standardized Ridge regression with intercept on EVEN features."""
    x_a = np.asarray(x_tr, dtype=float)
    y_a = np.asarray(y_tr, dtype=float)
    n, p = x_a.shape
    sw = _normalize_weights(n, sample_weight)
    sw_norm = sw / float(n)

    mu_x = sw_norm @ x_a
    var_x = sw_norm @ ((x_a - mu_x) ** 2)
    sd_x = np.where(np.sqrt(var_x) > 1e-12, np.sqrt(var_x), 1.0)
    mu_y = float(np.dot(sw_norm, y_a))

    x_s = (x_a - mu_x) / sd_x
    yc = y_a - mu_y
    wx = x_s * sw[:, None]
    gram = wx.T @ x_s + float(lam) * np.eye(p, dtype=float)
    w = np.linalg.solve(gram, wx.T @ yc)
    return {
        "kind": "even_ridge",
        "mu_x": mu_x,
        "sd_x": sd_x,
        "mu_y": mu_y,
        "w": w,
        "lam": float(lam),
    }


def predict_even_ridge(model: dict[str, Any], x_te: np.ndarray) -> np.ndarray:
    """Predict with fitted `even_ridge` model."""
    x_a = np.asarray(x_te, dtype=float)
    x_s = (x_a - model["mu_x"]) / model["sd_x"]
    return float(model["mu_y"]) + x_s @ model["w"]


def fit_odd_ridge(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    lam: float = 25.0,
    sample_weight: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit zero-intercept RMS-scaled Ridge regression preserving exact ODD symmetry."""
    x_a = np.asarray(x_tr, dtype=float)
    y_a = np.asarray(y_tr, dtype=float)
    n, p = x_a.shape
    sw = _normalize_weights(n, sample_weight)
    sw_norm = sw / float(n)

    rms = np.sqrt(sw_norm @ (x_a * x_a))
    rms = np.where(rms > 1e-12, rms, 1.0)
    x_s = x_a / rms
    wx = x_s * sw[:, None]
    gram = wx.T @ x_s + float(lam) * np.eye(p, dtype=float)
    w = np.linalg.solve(gram, wx.T @ y_a)
    return {
        "kind": "odd_ridge",
        "rms": rms,
        "w": w,
        "lam": float(lam),
    }


def predict_odd_ridge(model: dict[str, Any], x_te: np.ndarray) -> np.ndarray:
    """Predict with fitted `odd_ridge` model (strictly odd: `f(-x) == -f(x)`)."""
    x_a = np.asarray(x_te, dtype=float)
    x_s = x_a / model["rms"]
    return x_s @ model["w"]


def fit_even_logreg(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    l2: float = 25.0,
    max_iter: int = 35,
    sample_weight: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit exact Newton-IRLS L2 logistic regression on standardized EVEN features."""
    x_a = np.asarray(x_tr, dtype=float)
    y_a = np.asarray(y_tr, dtype=float)
    n, p = x_a.shape
    sw = _normalize_weights(n, sample_weight)
    sw_norm = sw / float(n)

    mu_x = sw_norm @ x_a
    var_x = sw_norm @ ((x_a - mu_x) ** 2)
    sd_x = np.where(np.sqrt(var_x) > 1e-12, np.sqrt(var_x), 1.0)
    x_s = (x_a - mu_x) / sd_x

    # Constant-target guard
    y_bar = float(np.dot(sw_norm, y_a))
    if y_bar <= 1e-12 or y_bar >= 1.0 - 1e-12:
        p_cl = float(np.clip(y_bar, 1e-6, 1.0 - 1e-6))
        return {
            "kind": "even_logreg",
            "mu_x": mu_x,
            "sd_x": sd_x,
            "w": np.zeros(p, dtype=float),
            "b": float(np.log(p_cl / (1.0 - p_cl))),
            "l2": float(l2),
        }

    x_aug = np.column_stack([x_s, np.ones(n, dtype=float)])
    reg = np.diag(np.concatenate([np.full(p, float(l2) / float(n)), [0.0]]))
    theta = np.zeros(p + 1, dtype=float)
    eye = 1e-12 * np.eye(p + 1, dtype=float)

    for _ in range(max_iter):
        logits = np.clip(x_aug @ theta, -35.0, 35.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        grad = (x_aug.T @ (sw_norm * (probs - y_a))) + reg @ theta
        if float(np.max(np.abs(grad))) < 1e-13:
            break
        w_ir = sw_norm * np.maximum(probs * (1.0 - probs), 1e-12)
        hess = (x_aug.T * w_ir) @ x_aug + reg + eye
        step = np.linalg.solve(hess, grad)
        theta -= step
        if float(np.max(np.abs(step))) < 1e-13:
            break

    return {
        "kind": "even_logreg",
        "mu_x": mu_x,
        "sd_x": sd_x,
        "w": theta[:-1],
        "b": float(theta[-1]),
        "l2": float(l2),
    }


def predict_even_logreg(model: dict[str, Any], x_te: np.ndarray) -> np.ndarray:
    """Predict probabilities in `(0, 1)` with fitted `even_logreg` model."""
    x_a = np.asarray(x_te, dtype=float)
    x_s = (x_a - model["mu_x"]) / model["sd_x"]
    logits = np.clip(x_s @ model["w"] + float(model["b"]), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-logits))


# ==============================================================================
# 7. UNIVERSAL CROSS-SCALE PURGED WALK-FORWARD AUDIT (LOSO / EXTRAPOLATE / PER-SCALE)
# ==============================================================================

def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float) > 0.5
    n_pos = int(np.sum(y))
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(np.asarray(y_score, dtype=float), method="average")
    return float((np.sum(ranks[y]) - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def _brier_skill_pct(y_bin: np.ndarray, p_hat: np.ndarray) -> float:
    base = float(np.mean(y_bin))
    bs_ref = float(np.mean((y_bin - base) ** 2))
    if bs_ref <= 1e-12:
        return 0.0
    bs_mod = float(np.mean((y_bin - p_hat) ** 2))
    return float((1.0 - bs_mod / bs_ref) * 100.0)


def _safe_spearman(y_score: np.ndarray, y_true: np.ndarray) -> float:
    if len(y_score) < 3 or np.std(y_score) <= 1e-12 or np.std(y_true) <= 1e-12:
        return 0.0
    val = float(spearmanr(y_score, y_true).statistic)
    return val if np.isfinite(val) else 0.0


def _compute_eval_metrics(kind: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    ic = _safe_spearman(y_pred, y_true)
    if kind == "reg":
        var_y = float(np.var(y_true))
        r2 = float(1.0 - np.mean((y_true - y_pred) ** 2) / max(var_y, 1e-12)) if var_y > 1e-12 else 0.0
        return {"ic": ic, "r2": r2}
    auc = _roc_auc(y_true, y_pred)
    bs = _brier_skill_pct(y_true, y_pred)
    return {"ic": ic, "auroc": auc, "brier_skill_pct": bs}


def _default_fold_bounds(n: int, n_folds: int, eval_start_frac: float = 0.40) -> list[tuple[int, int]]:
    """Deterministic data-independent expanding WF test fold bounds `(te0, te1)`."""
    if n_folds < 1:
        raise ValueError(f"n_folds must be >= 1; got {n_folds}")
    s0 = max(1, int(round(float(eval_start_frac) * float(n))))
    edges = np.linspace(s0, n, n_folds + 1, dtype=int)
    bounds: list[tuple[int, int]] = []
    for i in range(n_folds):
        if edges[i + 1] > edges[i]:
            bounds.append((int(edges[i]), int(edges[i + 1])))
    return bounds


def run_universal_cross_scale_audit(
    stencils_by_k: Mapping[int, dict[str, Any]],
    targets_by_k: Mapping[int, dict[str, Any]],
    target_name: str,
    mode: str = "loso",
    train_ks: tuple[int, ...] | list[int] | None = None,
    test_ks: tuple[int, ...] | list[int] | None = None,
    families: tuple[str, ...] | list[str] | str | None = None,
    n_folds: int = 4,
    fold_bounds: list[tuple[int, int]] | None = None,
    extra_purge_bars: int = 0,
    reg_lambda: float = 25.0,
    min_train_rows: int = 60,
    min_test_rows: int = 10,
    equal_scale_weight: bool = True,
    scale_reg_by_pool: bool = True,
) -> dict[str, Any]:
    """Run strictly purged expanding walk-forward universal cross-scale audit.

    Modes:
      - `"loso"`: Leave-One-Scale-Out — for each `k*`, train on `K \\ {k*}`, predict on `k*`.
      - `"pooled"`: Train ONE weight-shared universal model on `train_ks` (default all `all_ks`),
        predict OOS in time on `test_ks` (default all `all_ks`).
      - `"extrapolate"`: Train on `train_ks`, predict on disjoint `test_ks`.
      - `"per_scale"`: Train and predict on each `k*` independently (baseline comparison).

    Purging invariant: every training row `(t, k_tr)` must satisfy
    `0 <= confirm_idx[k_tr][t] <= te0 - 1 - extra_purge_bars` (and `t < te0`),
    guaranteeing zero lookahead and exact `0.0` causality shock difference.
    """
    if target_name not in TARGET_SPECS:
        raise ValueError(f"Unknown target '{target_name}'; expected one of {list(TARGET_SPECS.keys())}")
    if mode not in ("loso", "pooled", "extrapolate", "per_scale"):
        raise ValueError(f"Unsupported mode '{mode}'; expected 'loso', 'pooled', 'extrapolate', or 'per_scale'")

    spec = TARGET_SPECS[target_name]
    kind = spec["kind"]
    parity = spec["parity"]
    group = spec["group"]

    all_ks = sorted(int(k) for k in stencils_by_k.keys())
    if not all_ks:
        raise ValueError("stencils_by_k must not be empty")
    for k in all_ks:
        if k not in targets_by_k:
            raise ValueError(f"Missing k_idx={k} in targets_by_k")

    # Determine feature families
    if families is None:
        if parity == "even" and group in TARGET_SPECIALIZED_FAMILIES:
            used_families: tuple[str, ...] | str = TARGET_SPECIALIZED_FAMILIES[group]
        else:
            used_families = "all"
    elif isinstance(families, str):
        used_families = families
    else:
        used_families = tuple(families)

    # Pre-slice feature matrices and target/confirm arrays per scale
    x_by_k: dict[int, np.ndarray] = {}
    y_by_k: dict[int, np.ndarray] = {}
    conf_by_k: dict[int, np.ndarray] = {}
    x_ok_by_k: dict[int, np.ndarray] = {}
    row_ok_by_k: dict[int, np.ndarray] = {}
    feat_names: list[str] = []

    n = int(stencils_by_k[all_ks[0]]["even_mat"].shape[0])
    for k in all_ks:
        fnm, x_mat = select_stencil_matrix(stencils_by_k[k], families=used_families, parity=parity)
        if not feat_names:
            feat_names = fnm
        y_arr = np.asarray(targets_by_k[k][target_name], dtype=float)
        c_arr = np.asarray(targets_by_k[k]["confirm_idx"][target_name], dtype=int)
        x_ok = np.all(np.isfinite(x_mat), axis=1) if x_mat.shape[1] > 0 else np.zeros(n, dtype=bool)
        row_ok = x_ok & np.isfinite(y_arr) & (c_arr >= 0)
        x_by_k[k] = x_mat
        y_by_k[k] = y_arr
        conf_by_k[k] = c_arr
        x_ok_by_k[k] = x_ok
        row_ok_by_k[k] = row_ok

    bounds = list(fold_bounds) if fold_bounds is not None else _default_fold_bounds(n, n_folds)
    idx_all = np.arange(n, dtype=int)

    # Build (test_k -> train_ks) evaluation plan
    eval_plan: list[tuple[int, tuple[int, ...]]] = []
    if mode == "loso":
        eval_ks = sorted(int(k) for k in test_ks) if test_ks is not None else all_ks
        pool_ks = sorted(int(k) for k in train_ks) if train_ks is not None else all_ks
        for k_te in eval_ks:
            tr_set = tuple(k for k in pool_ks if k != k_te)
            if not tr_set:
                raise ValueError(f"LOSO has empty training set for k_idx={k_te}")
            eval_plan.append((k_te, tr_set))
    elif mode == "pooled":
        tr_tuple = tuple(sorted(int(k) for k in train_ks)) if train_ks is not None else tuple(all_ks)
        te_list = sorted(int(k) for k in test_ks) if test_ks is not None else list(all_ks)
        if not tr_tuple:
            raise ValueError("mode='pooled' requires a non-empty train_ks pool")
        for k_te in te_list:
            eval_plan.append((k_te, tr_tuple))
    elif mode == "per_scale":
        eval_ks = sorted(int(k) for k in test_ks) if test_ks is not None else all_ks
        for k_te in eval_ks:
            eval_plan.append((k_te, (k_te,)))
    else:  # extrapolate
        if train_ks is None or test_ks is None:
            raise ValueError("mode='extrapolate' requires explicit train_ks and test_ks")
        tr_tuple = tuple(sorted(int(k) for k in train_ks))
        te_list = sorted(int(k) for k in test_ks)
        if not set(tr_tuple).isdisjoint(set(te_list)):
            raise ValueError(f"train_ks={tr_tuple} and test_ks={te_list} must be disjoint in extrapolate mode")
        for k_te in te_list:
            eval_plan.append((k_te, tr_tuple))

    # Cache fitted models per (train_ks_tuple, fold_idx) so extrapolate mode fits once per fold
    model_cache: dict[tuple[tuple[int, ...], int], dict[str, Any] | None] = {}

    def _fit_for_fold(tr_ks_tuple: tuple[int, ...], fold_idx: int, te0: int) -> dict[str, Any] | None:
        key = (tr_ks_tuple, fold_idx)
        if key in model_cache:
            return model_cache[key]

        cut_idx = te0 - 1 - int(extra_purge_bars)
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        ws: list[np.ndarray] = []
        for k_tr in tr_ks_tuple:
            m_tr = (idx_all < te0) & row_ok_by_k[k_tr] & (conf_by_k[k_tr] <= cut_idx)
            cnt_k = int(np.sum(m_tr))
            if cnt_k == 0:
                continue
            xs.append(x_by_k[k_tr][m_tr])
            ys.append(y_by_k[k_tr][m_tr])
            if equal_scale_weight:
                ws.append(np.full(cnt_k, 1.0 / float(cnt_k), dtype=float))
            else:
                ws.append(np.ones(cnt_k, dtype=float))

        if not xs:
            model_cache[key] = None
            return None

        x_pool = np.vstack(xs)
        y_pool = np.concatenate(ys)
        w_pool = np.concatenate(ws)
        if len(y_pool) < min_train_rows:
            model_cache[key] = None
            return None

        eff_reg = float(reg_lambda) * float(len(xs)) if scale_reg_by_pool else float(reg_lambda)
        if kind == "reg":
            if parity == "odd":
                mod = fit_odd_ridge(x_pool, y_pool, lam=eff_reg, sample_weight=w_pool)
            else:
                mod = fit_even_ridge(x_pool, y_pool, lam=eff_reg, sample_weight=w_pool)
        else:
            if len(np.unique(y_pool)) < 2:
                model_cache[key] = None
                return None
            mod = fit_even_logreg(x_pool, y_pool, l2=eff_reg, sample_weight=w_pool)
        model_cache[key] = mod
        return mod

    per_scale_out: dict[int, dict[str, Any]] = {}
    for k_te, tr_ks_tuple in eval_plan:
        pred_arr = np.full(n, np.nan, dtype=float)
        fold_metrics: list[dict[str, Any]] = []

        for f_idx, (te0, te1) in enumerate(bounds):
            mod = _fit_for_fold(tr_ks_tuple, f_idx, te0)
            if mod is None:
                continue
            te_x_mask = (idx_all >= te0) & (idx_all < te1) & x_ok_by_k[k_te]
            if not np.any(te_x_mask):
                continue
            x_te = x_by_k[k_te][te_x_mask]
            if kind == "reg":
                yhat = predict_odd_ridge(mod, x_te) if parity == "odd" else predict_even_ridge(mod, x_te)
            else:
                yhat = predict_even_logreg(mod, x_te)
            pred_arr[te_x_mask] = yhat

            eval_mask = te_x_mask & np.isfinite(y_by_k[k_te])
            n_eval = int(np.sum(eval_mask))
            if n_eval >= min_test_rows:
                fm = _compute_eval_metrics(kind, y_by_k[k_te][eval_mask], pred_arr[eval_mask])
                fold_metrics.append({"fold": f_idx, "te0": te0, "te1": te1, "n": n_eval, **fm})

        oos_mask = np.isfinite(pred_arr) & np.isfinite(y_by_k[k_te])
        n_oos = int(np.sum(oos_mask))
        if n_oos >= min_test_rows:
            overall = _compute_eval_metrics(kind, y_by_k[k_te][oos_mask], pred_arr[oos_mask])
        else:
            overall = {"ic": np.nan, "r2": np.nan} if kind == "reg" else {"ic": np.nan, "auroc": np.nan, "brier_skill_pct": np.nan}

        pos_ic_folds = int(sum(1 for fm in fold_metrics if np.isfinite(fm["ic"]) and fm["ic"] > 0.0))
        per_scale_out[k_te] = {
            "k_idx": k_te,
            "scale_k": int(stencils_by_k[k_te]["scale_k"]),
            "train_ks": list(tr_ks_tuple),
            "oos_preds": pred_arr,
            "n_oos": n_oos,
            **overall,
            "fold_metrics": fold_metrics,
            "pos_ic_folds": pos_ic_folds,
            "n_valid_folds": len(fold_metrics),
        }

    ics = [v["ic"] for v in per_scale_out.values() if np.isfinite(v["ic"])]
    summary: dict[str, Any] = {
        "n_scales_evaluated": len(ics),
        "mean_ic": float(np.mean(ics)) if ics else np.nan,
    }
    if kind == "reg":
        r2s = [v["r2"] for v in per_scale_out.values() if np.isfinite(v["r2"])]
        summary["mean_r2"] = float(np.mean(r2s)) if r2s else np.nan
        summary["mean_auroc"] = None
    else:
        aucs = [v["auroc"] for v in per_scale_out.values() if np.isfinite(v["auroc"])]
        summary["mean_auroc"] = float(np.mean(aucs)) if aucs else np.nan
        summary["mean_r2"] = None

    return {
        "mode": mode,
        "target": target_name,
        "kind": kind,
        "parity": parity,
        "families": list(used_families) if isinstance(used_families, tuple) else used_families,
        "feature_names": feat_names,
        "scale_reg_by_pool": bool(scale_reg_by_pool),
        "fold_bounds": bounds,
        "per_scale": per_scale_out,
        "summary": summary,
    }


# ==============================================================================
# 8. 5-STATE SITUATIONAL SPECTRUM & NON-FRACTAL FRICTION BOUNDARY
# ==============================================================================

def _extract_stencil_feature(
    stencil_row_or_mat: Mapping[str, Any],
    name: str,
    n: int,
    default: float = 0.0,
) -> np.ndarray:
    """Extract a 1D feature array of length `n` from either a stencil dict or raw feature mapping."""
    if "even_names" in stencil_row_or_mat and "even_mat" in stencil_row_or_mat:
        even_names = stencil_row_or_mat["even_names"]
        if name in even_names:
            j = even_names.index(name)
            col = np.asarray(stencil_row_or_mat["even_mat"][:, j], dtype=float)
            return col
        odd_names = stencil_row_or_mat.get("odd_names", [])
        if name in odd_names:
            j = odd_names.index(name)
            col = np.asarray(stencil_row_or_mat["odd_mat"][:, j], dtype=float)
            return col
    if name in stencil_row_or_mat:
        val = np.asarray(stencil_row_or_mat[name], dtype=float)
        if val.ndim == 0:
            return np.full(n, float(val), dtype=float)
        return val
    return np.full(n, float(default), dtype=float)


def _extract_pred_score(
    pred_scores: Mapping[str, Any] | None,
    keys: tuple[str, ...],
    n: int,
    neutral: float,
) -> np.ndarray:
    """Look up first matching prediction score array; substitute `neutral` where missing/NaN."""
    if pred_scores is None:
        return np.full(n, neutral, dtype=float)
    for k in keys:
        if k in pred_scores and pred_scores[k] is not None:
            arr = np.asarray(pred_scores[k], dtype=float)
            if arr.ndim == 0:
                arr = np.full(n, float(arr), dtype=float)
            return np.where(np.isfinite(arr), arr, neutral)
    return np.full(n, neutral, dtype=float)


def classify_scale_k_situation(
    stencil_row_or_mat: Mapping[str, Any],
    pred_scores: Mapping[str, Any] | None,
    sigma_k: np.ndarray | float,
    friction_cost: float = STANDARD_FRICTION_COST,
    min_friction_margin: float = FRICTION_MIN_MARGIN,
    i2_center: float = 0.50,
    calibrate_causal: bool = False,
    min_calib_samples: int = 720,
) -> dict[str, np.ndarray]:
    """Classify focal-scale `k` continuous 5-state situational affinities & friction viability.

    Implements `CONC-SCL-001 §5 & §6.2` and `SPEC-EVAL-001 Gate 5`:
      - `S1_Trend`: With parent tide, non-box macro, high efficiency, low exhaustion
      - `S2_MacroBox`: High macro-parent box chop, low efficiency
      - `S3_Exhaust`: High reversal/exhaustion hazard, mature/extended focal leg
      - `S4_Turbulence`: Sub-scale vol surge, high cliff density, dense opposing walls, low hold prob
      - `S5_CounterTide`: Counter to parent tide under normal/non-turbulent conditions
      - `friction_margin = sigma_k / friction_cost`, `is_executable = friction_margin >= 8.0`

    When `calibrate_causal=True`, each raw state logit is standardized via strictly causal
    expanding z-score (`min_samples=min_calib_samples`, `clip_abs=3.0`) before sigmoid/normalization
    so long-scale `KER ~ 1/sqrt(S)` drift cannot collapse `dominant_state` into `S2_MacroBox`.
    Default `calibrate_causal=False` is 100% backward compatible.

    All outputs are strictly causal and strictly EVEN under dual log-inversion.
    """
    sig_arr = np.asarray(sigma_k, dtype=float)
    scalar_input = sig_arr.ndim == 0
    if "even_mat" in stencil_row_or_mat:
        n = int(np.asarray(stencil_row_or_mat["even_mat"]).shape[0])
    elif not scalar_input:
        n = len(sig_arr)
    else:
        n = 1
    if scalar_input:
        sig_arr = np.full(n, float(sig_arr), dtype=float)

    # Strictly EVEN relative stencil observables
    tide_align = _extract_stencil_feature(stencil_row_or_mat, "rel_tide_align", n, default=0.0)
    triad_coh = _extract_stencil_feature(stencil_row_or_mat, "triad_coh_self_par_macro", n, default=0.0)
    box_chop = _extract_stencil_feature(stencil_row_or_mat, "band_macro_box_chop", n, default=0.5)
    macro_ker = _extract_stencil_feature(stencil_row_or_mat, "band_macro_ker", n, default=0.3)
    cliff_den = _extract_stencil_feature(stencil_row_or_mat, "band_cliff_density", n, default=0.0)
    opp_wall = _extract_stencil_feature(stencil_row_or_mat, "band_opp_wall_sym", n, default=0.0)
    sub_vol_z = _extract_stencil_feature(stencil_row_or_mat, "sub2_vol_z", n, default=0.0)
    sub_vol_rat = _extract_stencil_feature(stencil_row_or_mat, "sub2_self_vol_ratio", n, default=0.0)
    leg_age = _extract_stencil_feature(stencil_row_or_mat, "self_leg_log_age", n, default=0.5)
    overext = _extract_stencil_feature(stencil_row_or_mat, "abs_pos_self_x_par2", n, default=0.5)

    # Universal model predicted scores (all strictly EVEN)
    p_i2 = _extract_pred_score(pred_scores, ("I2", "Y_I2_log_rv"), n, neutral=float(i2_center))
    p_i3 = _extract_pred_score(pred_scores, ("I3", "Y_I3_lvl_hold"), n, neutral=0.5)
    has_rev = bool(
        pred_scores and any(k in pred_scores and pred_scores[k] is not None for k in ("I4", "I4_rev", "Y_I4_rev_near"))
    )
    has_exh = bool(
        pred_scores and any(k in pred_scores and pred_scores[k] is not None for k in ("I4_exhaust", "Y_I4_exhaust"))
    )
    if has_rev and has_exh:
        raw_rev = _extract_pred_score(pred_scores, ("I4", "I4_rev", "Y_I4_rev_near"), n, neutral=np.nan)
        raw_exh = _extract_pred_score(pred_scores, ("I4_exhaust", "Y_I4_exhaust"), n, neutral=np.nan)
        fin_r = np.isfinite(raw_rev)
        fin_e = np.isfinite(raw_exh)
        p_i4 = np.where(
            fin_r & fin_e,
            0.5 * (raw_rev + raw_exh),
            np.where(fin_r, raw_rev, np.where(fin_e, raw_exh, 0.5)),
        )
    elif has_rev:
        p_i4 = _extract_pred_score(pred_scores, ("I4", "I4_rev", "Y_I4_rev_near"), n, neutral=0.5)
    elif has_exh:
        p_i4 = _extract_pred_score(pred_scores, ("I4_exhaust", "Y_I4_exhaust"), n, neutral=0.5)
    else:
        p_i4 = np.full(n, 0.5, dtype=float)
    p_i5 = _extract_pred_score(pred_scores, ("I5", "Y_I5_eff_ratio", "Y_I5_macro_trend"), n, neutral=0.35)

    valid = (
        np.isfinite(tide_align)
        & np.isfinite(triad_coh)
        & np.isfinite(box_chop)
        & np.isfinite(macro_ker)
        & np.isfinite(cliff_den)
        & np.isfinite(opp_wall)
        & np.isfinite(sub_vol_z)
        & np.isfinite(sub_vol_rat)
        & np.isfinite(leg_age)
        & np.isfinite(overext)
    )

    # Continuous deterministic logits per CONC-SCL-001 §5 (zero double-learning)
    # S1: With parent tide + non-box macro + high efficiency + low exhaustion
    raw_s1 = (
        1.40 * tide_align
        + 0.80 * triad_coh
        - 1.80 * (box_chop - 0.50)
        + 1.60 * (p_i5 - 0.35)
        - 1.40 * (p_i4 - 0.50)
        - 0.60 * cliff_den
    )
    # S2: High macro-parent box chop + low efficiency + low macro KER
    raw_s2 = (
        2.60 * (box_chop - 0.50)
        - 1.80 * (p_i5 - 0.35)
        - 1.40 * (macro_ker - 0.30)
    )
    # S3: High reversal/exhaustion hazard + extended/mature leg
    raw_s3 = (
        2.80 * (p_i4 - 0.50)
        + 0.70 * np.clip(overext - 0.50, -1.0, 2.5)
        + 0.60 * np.clip(leg_age - 0.70, -1.0, 2.0)
    )
    # S4: Sub-scale vol surge + cliff cluster + opposing walls + low boundary hold + high range vol
    raw_s4 = (
        0.75 * np.clip(sub_vol_z, -3.0, 3.0)
        + 0.90 * np.clip(sub_vol_rat, -2.0, 2.0)
        + 2.00 * (cliff_den - 0.25)
        + 1.60 * (opp_wall - 0.20)
        - 1.40 * (p_i3 - 0.50)
        + 0.50 * np.clip(p_i2 - float(i2_center), -2.0, 2.0)
    )
    # S5: Counter to parent tide under normal/non-turbulent conditions
    raw_s5 = (
        -1.80 * tide_align
        - 0.60 * triad_coh
        - 0.45 * np.maximum(0.0, sub_vol_z)
        - 0.80 * cliff_den
    )

    if calibrate_causal:
        min_cs = max(2, int(min_calib_samples))
        z1 = _expanding_causal_z(np.where(valid, raw_s1, np.nan), min_samples=min_cs, clip_abs=3.0)
        z2 = _expanding_causal_z(np.where(valid, raw_s2, np.nan), min_samples=min_cs, clip_abs=3.0)
        z3 = _expanding_causal_z(np.where(valid, raw_s3, np.nan), min_samples=min_cs, clip_abs=3.0)
        z4 = _expanding_causal_z(np.where(valid, raw_s4, np.nan), min_samples=min_cs, clip_abs=3.0)
        z5 = _expanding_causal_z(np.where(valid, raw_s5, np.nan), min_samples=min_cs, clip_abs=3.0)
        z_mat = np.column_stack([z1, z2, z3, z4, z5])
        valid_out = valid & np.all(np.isfinite(z_mat), axis=1)
        s1 = np.where(valid_out, _sigmoid(z1), np.nan)
        s2 = np.where(valid_out, _sigmoid(z2), np.nan)
        s3 = np.where(valid_out, _sigmoid(z3), np.nan)
        s4 = np.where(valid_out, _sigmoid(z4), np.nan)
        s5 = np.where(valid_out, _sigmoid(z5), np.nan)
        score_mat = np.column_stack([s1, s2, s3, s4, s5])
        dom_mat = z_mat
    else:
        valid_out = valid
        s1 = np.where(valid_out, _sigmoid(raw_s1), np.nan)
        s2 = np.where(valid_out, _sigmoid(raw_s2), np.nan)
        s3 = np.where(valid_out, _sigmoid(raw_s3), np.nan)
        s4 = np.where(valid_out, _sigmoid(raw_s4), np.nan)
        s5 = np.where(valid_out, _sigmoid(raw_s5), np.nan)
        score_mat = np.column_stack([s1, s2, s3, s4, s5])
        dom_mat = score_mat

    aff_sum = np.sum(np.where(valid_out[:, None], score_mat, 0.0), axis=1)
    state_probs = np.where(
        valid_out[:, None] & (aff_sum[:, None] > 1e-12),
        score_mat / np.maximum(aff_sum[:, None], 1e-12),
        np.nan,
    )
    dominant_state = np.where(valid_out, np.argmax(np.where(valid_out[:, None], dom_mat, -1e9), axis=1), -1)

    cost = max(float(friction_cost), 1e-12)
    friction_margin = np.where(np.isfinite(sig_arr), sig_arr / cost, np.nan)
    is_executable = np.where(np.isfinite(friction_margin), friction_margin >= float(min_friction_margin), False)

    return {
        "S1_Trend": s1,
        "S2_MacroBox": s2,
        "S3_Exhaust": s3,
        "S4_Turbulence": s4,
        "S5_CounterTide": s5,
        "state_probs": state_probs,
        "dominant_state": dominant_state,
        "friction_margin": friction_margin,
        "is_executable": is_executable,
    }


def compute_scale_ladder_pyramid(
    ladder_state: dict[str, Any],
    channel_arrays_by_k: Mapping[str, Mapping[int, np.ndarray]],
    focal_ks: tuple[int, ...] = EXTENDED_FOCAL_INDICES,
    kernel: tuple[float, float, float] = TRIAD_KERNEL,
) -> dict[str, dict[str, Any]]:
    """Apply NaN-tolerant recursive triad pyramid convolution over odd-length focal scales.

    For 9 focal scales, yields `L0[9]->L1[7]->L2[5]->L3[3]->L4[1]` along with
    `root`, `macro`, `meso`, `fast`, `continuum`, `shear`, and center Laplacian bands.
    """
    m = len(focal_ks)
    if m < 3 or m % 2 != 1:
        raise ValueError(f"focal_ks must have odd length >= 3 for single-node pyramid root; got {focal_ks}")

    out: dict[str, dict[str, Any]] = {}
    for ch_name, arr_by_k in channel_arrays_by_k.items():
        l0 = np.column_stack([np.asarray(arr_by_k[k], dtype=float) for k in focal_ks])
        layers = [l0]
        cur = l0
        while cur.shape[1] >= 3:
            cur = convolve_triad_layer(cur, kernel=kernel)
            layers.append(cur)

        root = layers[-1][:, 0].copy()
        if layers[-2].shape[1] == 3:
            fast = layers[-2][:, 0].copy()
            meso = layers[-2][:, 1].copy()
            macro = layers[-2][:, 2].copy()
        else:
            fast = root.copy()
            meso = root.copy()
            macro = root.copy()

        continuum = _safe_nanmean_cols(np.hstack(layers[1:]))
        shear = fast - macro
        ch_dict: dict[str, Any] = {
            "layers": layers,
            "root": root,
            "macro": macro,
            "meso": meso,
            "fast": fast,
            "continuum": continuum,
            "shear": shear,
        }
        for lvl in range(len(layers) - 1):
            c_hi = layers[lvl].shape[1] // 2
            c_lo = layers[lvl + 1].shape[1] // 2
            ch_dict[f"lap_{lvl}{lvl + 1}"] = layers[lvl][:, c_hi] - layers[lvl + 1][:, c_lo]
        out[ch_name] = ch_dict
    return out


def compute_causal_afs_price_divergence(
    lh: np.ndarray,
    ll: np.ndarray,
    lc: np.ndarray,
    afs: np.ndarray,
    afs_slope: np.ndarray,
    afs_curv: np.ndarray,
    pos_k: np.ndarray,
    slope_k: np.ndarray,
    curv_k: np.ndarray,
    sigma_k: np.ndarray,
    scale_k: int,
    zz_mult: float = 1.0,
    tol: float = 1e-12,
) -> dict[str, np.ndarray]:
    """Strictly causal, dual log-symmetric online Price-vs-AFS swing divergence detector.

    Tracks confirmed prior swing highs/lows and running current-leg highs/lows for both
    log-price and scale-covariant centered AFS (`[-0.5, +0.5]`).
    """
    lh_a = np.asarray(lh, dtype=float)
    ll_a = np.asarray(ll, dtype=float)
    lc_a = np.asarray(lc, dtype=float)
    afs_a = np.asarray(afs, dtype=float)
    afs_slp = np.asarray(afs_slope, dtype=float)
    afs_crv = np.asarray(afs_curv, dtype=float)
    pos_a = np.asarray(pos_k, dtype=float)
    slp_a = np.asarray(slope_k, dtype=float)
    crv_a = np.asarray(curv_k, dtype=float)
    sig_a = np.asarray(sigma_k, dtype=float)
    n = len(lc_a)
    inv_sk = 1.0 / float(max(int(scale_k), 1))

    swing_state = np.zeros(n, dtype=float)
    div_reg_rt = np.full(n, np.nan, dtype=float)
    div_reg_turn = np.full(n, np.nan, dtype=float)
    div_hidden = np.full(n, np.nan, dtype=float)
    afs_turn_sync = np.full(n, np.nan, dtype=float)
    afs_lead_norm = np.full(n, np.nan, dtype=float)
    slope_agree = np.full(n, np.nan, dtype=float)
    curv_agree = np.full(n, np.nan, dtype=float)
    is_new_ext = np.full(n, np.nan, dtype=float)
    is_afs_conf = np.full(n, np.nan, dtype=float)

    state = 0
    init_done = False
    anchor_hi_p = 0.0
    anchor_lo_p = 0.0
    anchor_hi_afs = 0.0
    anchor_lo_afs = 0.0
    anchor_hi_t = 0
    anchor_lo_t = 0
    anchor_hi_afs_t = 0
    anchor_lo_afs_t = 0

    cur_hi_p = 0.0
    cur_lo_p = 0.0
    cur_hi_afs = 0.0
    cur_lo_afs = 0.0
    cur_hi_t = 0
    cur_lo_t = 0
    cur_hi_afs_t = 0
    cur_lo_afs_t = 0

    prev_hi_p = np.nan
    prev_lo_p = np.nan
    prev_hi_afs = np.nan
    prev_lo_afs = np.nan

    for t in range(n):
        hi = float(lh_a[t])
        lo = float(ll_a[t])
        af = float(afs_a[t])
        sg = float(sig_a[t])
        if not (np.isfinite(hi) and np.isfinite(lo) and np.isfinite(af) and np.isfinite(sg) and sg > 1e-12):
            continue

        # Slope / curvature respiration agreement (strictly EVEN)
        sp = float(slp_a[t])
        sa = float(afs_slp[t])
        if np.isfinite(sp) and np.isfinite(sa):
            sgn_p = 1.0 if sp > tol else (-1.0 if sp < -tol else 0.0)
            sgn_a = 1.0 if sa > tol else (-1.0 if sa < -tol else 0.0)
            slope_agree[t] = sgn_p * sgn_a
        cp = float(crv_a[t])
        ca = float(afs_crv[t])
        if np.isfinite(cp) and np.isfinite(ca):
            sgn_cp = 1.0 if cp > tol else (-1.0 if cp < -tol else 0.0)
            sgn_ca = 1.0 if ca > tol else (-1.0 if ca < -tol else 0.0)
            curv_agree[t] = sgn_cp * sgn_ca

        pk = float(pos_a[t])
        if np.isfinite(pk) and np.isfinite(sa) and np.isfinite(ca):
            if pk < -tol and af < -tol and sa > tol and ca > tol:
                afs_turn_sync[t] = 1.0
            elif pk > tol and af > tol and sa < -tol and ca < -tol:
                afs_turn_sync[t] = -1.0
            else:
                afs_turn_sync[t] = 0.0

        delta = float(zz_mult) * sg
        if not init_done:
            init_done = True
            anchor_hi_p = hi
            anchor_lo_p = lo
            anchor_hi_afs = af
            anchor_lo_afs = af
            anchor_hi_t = t
            anchor_lo_t = t
            anchor_hi_afs_t = t
            anchor_lo_afs_t = t
            continue

        if state == 0:
            up_brk = (hi - anchor_lo_p) >= delta + tol
            dn_brk = (anchor_hi_p - lo) >= delta + tol
            if up_brk and not dn_brk:
                state = 1
                prev_lo_p = anchor_lo_p
                prev_lo_afs = anchor_lo_afs
                cur_hi_p = hi
                cur_hi_t = t
                cur_hi_afs = af
                cur_hi_afs_t = t
            elif dn_brk and not up_brk:
                state = -1
                prev_hi_p = anchor_hi_p
                prev_hi_afs = anchor_hi_afs
                cur_lo_p = lo
                cur_lo_t = t
                cur_lo_afs = af
                cur_lo_afs_t = t
            else:
                if hi > anchor_hi_p + tol:
                    anchor_hi_p = hi
                    anchor_hi_t = t
                if lo < anchor_lo_p - tol:
                    anchor_lo_p = lo
                    anchor_lo_t = t
                if af > anchor_hi_afs + tol:
                    anchor_hi_afs = af
                    anchor_hi_afs_t = t
                if af < anchor_lo_afs - tol:
                    anchor_lo_afs = af
                    anchor_lo_afs_t = t
                continue
        elif state == 1:
            if hi > cur_hi_p + tol:
                cur_hi_p = hi
                cur_hi_t = t
            if af > cur_hi_afs + tol:
                cur_hi_afs = af
                cur_hi_afs_t = t
            if (cur_hi_p - lo) >= delta + tol:
                prev_hi_p = cur_hi_p
                prev_hi_afs = cur_hi_afs
                state = -1
                cur_lo_p = lo
                cur_lo_t = t
                cur_lo_afs = af
                cur_lo_afs_t = t
        else:  # state == -1
            if lo < cur_lo_p - tol:
                cur_lo_p = lo
                cur_lo_t = t
            if af < cur_lo_afs - tol:
                cur_lo_afs = af
                cur_lo_afs_t = t
            if (hi - cur_lo_p) >= delta + tol:
                prev_lo_p = cur_lo_p
                prev_lo_afs = cur_lo_afs
                state = 1
                cur_hi_p = hi
                cur_hi_t = t
                cur_hi_afs = af
                cur_hi_afs_t = t

        swing_state[t] = float(state)
        reg_val = 0.0
        reg_turn_val = 0.0
        hid_val = 0.0
        new_ext_v = 0.0
        conf_ext_v = 0.0

        if state == 1:
            afs_lead_norm[t] = float(cur_hi_t - cur_hi_afs_t) * inv_sk
            if np.isfinite(prev_hi_p) and np.isfinite(prev_hi_afs):
                dp = (cur_hi_p - prev_hi_p) / sg
                if dp > tol:
                    new_ext_v = 1.0
                    da = prev_hi_afs - cur_hi_afs
                    if cur_hi_afs > prev_hi_afs + tol:
                        conf_ext_v = 1.0
                    elif da > tol:
                        reg_val = -float(np.clip(dp, 0.0, 3.0) * np.clip(da * 4.0, 0.0, 1.0))
                        if np.isfinite(sa) and sa < -tol:
                            reg_turn_val = reg_val
                elif dp < -tol and cur_hi_afs > prev_hi_afs + tol:
                    hid_val = -float(np.clip(-dp, 0.0, 3.0) * np.clip((cur_hi_afs - prev_hi_afs) * 4.0, 0.0, 1.0))
        else:  # state == -1
            afs_lead_norm[t] = float(cur_lo_t - cur_lo_afs_t) * inv_sk
            if np.isfinite(prev_lo_p) and np.isfinite(prev_lo_afs):
                dp = (prev_lo_p - cur_lo_p) / sg
                if dp > tol:
                    new_ext_v = 1.0
                    da = cur_lo_afs - prev_lo_afs
                    if cur_lo_afs < prev_lo_afs - tol:
                        conf_ext_v = 1.0
                    elif da > tol:
                        reg_val = float(np.clip(dp, 0.0, 3.0) * np.clip(da * 4.0, 0.0, 1.0))
                        if np.isfinite(sa) and sa > tol:
                            reg_turn_val = reg_val
                elif dp < -tol and cur_lo_afs < prev_lo_afs - tol:
                    hid_val = float(np.clip(-dp, 0.0, 3.0) * np.clip((prev_lo_afs - cur_lo_afs) * 4.0, 0.0, 1.0))

        div_reg_rt[t] = reg_val
        div_reg_turn[t] = reg_turn_val
        div_hidden[t] = hid_val
        is_new_ext[t] = new_ext_v
        is_afs_conf[t] = conf_ext_v

    return {
        "swing_state": swing_state,
        "div_reg_realtime_signed": div_reg_rt,
        "div_reg_turn_signed": div_reg_turn,
        "div_hidden_signed": div_hidden,
        "afs_turn_sync_signed": afs_turn_sync,
        "div_reg_intensity": np.abs(div_reg_rt),
        "div_reg_turn_intensity": np.abs(div_reg_turn),
        "div_hidden_intensity": np.abs(div_hidden),
        "afs_lead_bars_norm": afs_lead_norm,
        "price_afs_slope_agree": slope_agree,
        "price_afs_curv_agree": curv_agree,
        "is_new_price_ext": is_new_ext,
        "is_afs_confirm_ext": is_afs_conf,
    }


def compute_situation_pyramid(
    ladder_state: dict[str, Any],
    situation_by_k: Mapping[int, Mapping[str, np.ndarray]],
    focal_ks: tuple[int, ...] = EXTENDED_FOCAL_INDICES,
    kernel: tuple[float, float, float] = TRIAD_KERNEL,
) -> dict[str, Any]:
    """Apply recursive triad pyramid convolution directly over multi-scale 5-state situations.

    Given `situation_by_k[k]` outputs from `classify_scale_k_situation` across an odd-length
    tuple `focal_ks` (default 9 scales `k=2..10`), convolves each continuous state channel
    (`S1_Trend..S5_CounterTide`) into `L0..L_root` via `compute_scale_ladder_pyramid`, and
    computes strictly causal, strictly EVEN meta-situation diagnostics:
      - `dominant_fast`, `dominant_meso`, `dominant_macro`, `dominant_root` (`0..4`, or `-1`)
      - `cross_scale_coherence`: fraction of valid scales sharing `dominant_root` in `[0, 1]`
      - `cross_scale_entropy`: normalized Shannon entropy of scale `dominant_state` in `[0, 1]`
      - `shear_l2_norm`: `sqrt(sum_c (fast_c - macro_c)^2)`
      - `fast_macro_match`: `1.0` if `dominant_fast == dominant_macro` else `0.0` (`NaN` if invalid)
    """
    state_names = tuple(FIVE_STATE_NAMES)
    ch_map: dict[str, dict[int, np.ndarray]] = {
        sn: {k: np.asarray(situation_by_k[k][sn], dtype=float) for k in focal_ks}
        for sn in state_names
    }
    channels = compute_scale_ladder_pyramid(ladder_state, ch_map, focal_ks=focal_ks, kernel=kernel)
    n = int(ladder_state["n"])

    def _dom_from_layer(layer_key: str) -> np.ndarray:
        mat = np.column_stack([channels[sn][layer_key] for sn in state_names])
        ok = np.all(np.isfinite(mat), axis=1)
        return np.where(ok, np.argmax(np.where(ok[:, None], mat, -1e9), axis=1), -1).astype(int)

    dom_fast = _dom_from_layer("fast")
    dom_meso = _dom_from_layer("meso")
    dom_macro = _dom_from_layer("macro")
    dom_root = _dom_from_layer("root")

    dom_l0 = np.column_stack([np.asarray(situation_by_k[k]["dominant_state"], dtype=int) for k in focal_ks])
    valid_l0 = dom_l0 >= 0
    cnt_l0 = np.sum(valid_l0, axis=1)

    # Cross-scale coherence: fraction of valid focal scales matching dominant_root
    match_root = valid_l0 & (dom_l0 == dom_root[:, None]) & (dom_root[:, None] >= 0)
    coherence = np.where(
        (cnt_l0 > 0) & (dom_root >= 0),
        np.sum(match_root, axis=1) / np.maximum(cnt_l0, 1),
        np.nan,
    )

    # Normalized Shannon entropy over the 5 discrete dominant states across valid focal scales
    inv_log5 = 1.0 / float(np.log(float(len(state_names))))
    ent = np.zeros(n, dtype=float)
    denom_cnt = np.maximum(cnt_l0, 1).astype(float)
    for si in range(len(state_names)):
        p_i = np.sum(valid_l0 & (dom_l0 == si), axis=1).astype(float) / denom_cnt
        ent -= np.where(p_i > 0.0, p_i * np.log(np.maximum(p_i, 1e-16)), 0.0)
    entropy = np.where(cnt_l0 > 0, np.clip(ent * inv_log5, 0.0, 1.0), np.nan)

    # Total hierarchical shear magnitude across all 5 states
    shear_mat = np.column_stack([channels[sn]["shear"] for sn in state_names])
    ok_sh = np.all(np.isfinite(shear_mat), axis=1)
    shear_l2 = np.where(ok_sh, np.sqrt(np.sum(np.where(ok_sh[:, None], shear_mat * shear_mat, 0.0), axis=1)), np.nan)

    # Fast vs Macro agreement flag
    ok_fm = (dom_fast >= 0) & (dom_macro >= 0)
    fm_match = np.where(ok_fm, np.where(dom_fast == dom_macro, 1.0, 0.0), np.nan)

    return {
        "channels": channels,
        "focal_ks": tuple(int(k) for k in focal_ks),
        "dominant_fast": dom_fast,
        "dominant_meso": dom_meso,
        "dominant_macro": dom_macro,
        "dominant_root": dom_root,
        "cross_scale_coherence": coherence,
        "cross_scale_entropy": entropy,
        "shear_l2_norm": shear_l2,
        "fast_macro_match": fm_match,
    }


__all__ = [
    "DEFAULT_SCALE_LADDER",
    "DEFAULT_FOCAL_INDICES",
    "EXTENDED_CASCADE_LADDER",
    "EXTENDED_FOCAL_INDICES",
    "RELATIVE_OFFSETS",
    "FEATURE_FAMILIES",
    "TARGET_SPECIALIZED_FAMILIES",
    "TARGET_SPECS",
    "FIVE_STATE_NAMES",
    "FRICTION_MIN_MARGIN",
    "invert_ohlc_log_dual",
    "compute_scale_ladder_state",
    "build_scale_relative_stencil",
    "compute_scale_ladder_pyramid",
    "compute_situation_pyramid",
    "compute_causal_afs_price_divergence",
    "select_stencil_matrix",
    "compute_scale_covariant_zigzag",
    "build_scale_covariant_targets",
    "fit_even_ridge",
    "predict_even_ridge",
    "fit_odd_ridge",
    "predict_odd_ridge",
    "fit_even_logreg",
    "predict_even_logreg",
    "run_universal_cross_scale_audit",
    "classify_scale_k_situation",
]
