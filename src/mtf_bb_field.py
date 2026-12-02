"""Multi-timeframe Fibonacci Bollinger Band space-time field tensor library.

Provides strictly causal, timeframe-agnostic (`1D`, `4H`, `1H`, or arbitrary OHLC),
and exactly dual log-symmetric (`P_tilde = P0^2 / P`, swapping high <-> low) primitives
for multi-scale Bollinger Band geometry, causal squeeze percentile ranking, and
entry-only inverse-volatility sizing.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

DEFAULT_MTF_BB_SCALES: tuple[int, ...] = (5, 8, 13, 21, 34, 55, 89, 144)
DEFAULT_PYRAMID_SCALES: tuple[int, ...] = (3, 5, 8, 13, 21, 34, 55, 89, 144)
PYRAMID_CHANNELS: tuple[str, ...] = ("width_norm", "sq_pct", "exp_rate", "pos", "slope_mid", "curv_mid")
TRIAD_KERNEL: tuple[float, float, float] = (0.30, 0.40, 0.30)


def calc_log_atr(lh: np.ndarray, ll: np.ndarray, lc: np.ndarray, period: int = 20) -> np.ndarray:
    """Compute strictly causal simple moving ATR in log-price space."""
    n = len(lc)
    if n == 0:
        return np.array([], dtype=float)
    tr = np.empty(n, dtype=float)
    tr[0] = lh[0] - ll[0]
    if n > 1:
        pc = lc[:-1]
        tr[1:] = np.maximum(
            lh[1:] - ll[1:],
            np.maximum(np.abs(lh[1:] - pc), np.abs(ll[1:] - pc)),
        )
    return pd.Series(tr).rolling(period, min_periods=period).mean().to_numpy(dtype=float)


def rolling_causal_pct_rank(arr: np.ndarray, win: int) -> np.ndarray:
    """Compute strictly causal rolling percentile rank in `[0, 1]` over full `win` bars.

    Emits `NaN` until `win` consecutive finite points exist. Uses tiny-noise-immune
    mid-rank comparisons (`1e-12` tolerance) so even symmetry (`P -> P0^2 / P`) holds
    without boundary floating-point flips.
    """
    n = len(arr)
    out = np.full(n, np.nan, dtype=float)
    if win < 2 or n < win:
        return out
    denom = float(win - 1)
    for t in range(win - 1, n):
        window = arr[t - win + 1 : t + 1]
        if np.all(np.isfinite(window)):
            cur = window[-1]
            n_lt = float(np.sum(window[:-1] < cur - 1e-12))
            n_eq = float(np.sum(np.abs(window[:-1] - cur) <= 1e-12))
            out[t] = (n_lt + 0.5 * n_eq) / denom
    return out


def invert_ohlc_log_dual(df: pd.DataFrame, p0: float | None = None) -> pd.DataFrame:
    """Apply exact dual log inversion `P_tilde = P0^2 / P`, swapping `high` and `low`."""
    anchor = float(df["close"].iloc[0]) if p0 is None else float(p0)
    p0_sq = anchor * anchor
    out = pd.DataFrame(index=df.index)
    out["open"] = p0_sq / df["open"].to_numpy(dtype=float)
    out["high"] = p0_sq / df["low"].to_numpy(dtype=float)
    out["low"] = p0_sq / df["high"].to_numpy(dtype=float)
    out["close"] = p0_sq / df["close"].to_numpy(dtype=float)
    return out


def compute_entry_vol_weight(
    lc: np.ndarray,
    target_ann_vol: float = 0.45,
    lookback: int = 20,
    min_w: float = 0.35,
    max_w: float = 1.50,
    bars_per_year: float = 365.0,
) -> np.ndarray:
    """Compute causal inverse-volatility sizing weight in `[min_w, max_w]` in log space."""
    ann_vol = (
        pd.Series(lc).diff().rolling(lookback, min_periods=lookback).std() * np.sqrt(float(bars_per_year))
    ).to_numpy(dtype=float)
    return np.where(
        np.isfinite(ann_vol),
        np.clip(float(target_ann_vol) / np.maximum(ann_vol, 1e-6), float(min_w), float(max_w)),
        np.nan,
    )


def compute_mtf_bb_field_tensor(
    df: pd.DataFrame,
    scales: tuple[int, ...] = DEFAULT_MTF_BB_SCALES,
    atr_period: int = 20,
    band_sigma: float = 2.0,
) -> dict[str, Any]:
    """Compute strictly causal, log-symmetric multi-scale BB field & ribbon tensor.

    Works agnostically across any OHLC timeframe (`1D`, `4H`, `1H`, ...) and scale
    tuple. Uses two-pass centered residuals (`sliding_window_view`) for population
    standard deviation so `P -> P0^2 / P` dual inversion remains cancellation-free.
    """
    close = df["close"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)

    lc = np.log(close)
    lh = np.log(high)
    ll = np.log(low)
    atr = calc_log_atr(lh, ll, lc, atr_period)
    sigma = float(band_sigma)

    scales_dict: dict[int, dict[str, np.ndarray]] = {}
    for k in scales:
        d_k = max(1, int(round(k / 5.0)))
        win_sq = min(252, max(60, 4 * k))

        mid = np.full(len(lc), np.nan, dtype=float)
        raw_std = np.full(len(lc), np.nan, dtype=float)
        if len(lc) >= k:
            win_lc = np.lib.stride_tricks.sliding_window_view(lc, k)
            m_v = np.mean(win_lc, axis=1)
            s_v = np.sqrt(np.mean((win_lc - m_v[:, None]) ** 2, axis=1))
            mid[k - 1 :] = m_v
            raw_std[k - 1 :] = s_v
        std = np.where(np.isfinite(raw_std), np.maximum(raw_std, 1e-8), np.nan)

        up_log = mid + sigma * std
        lo_log = mid - sigma * std
        px_mid = np.exp(mid)
        px_up = np.exp(up_log)
        px_lo = np.exp(lo_log)

        width_raw = 2.0 * sigma * std
        width_norm = np.where(
            np.isfinite(width_raw) & np.isfinite(atr),
            width_raw / (np.sqrt(float(k)) * atr + 1e-8),
            np.nan,
        )

        sq_pct = rolling_causal_pct_rank(width_raw, win_sq)

        w_shift = pd.Series(width_raw).shift(d_k).to_numpy(dtype=float)
        exp_rate = np.where(
            np.isfinite(width_raw) & np.isfinite(w_shift),
            (width_raw - w_shift) / (w_shift + 1e-8),
            np.nan,
        )

        pos = np.where(
            np.isfinite(mid) & np.isfinite(std),
            (lc - mid) / (sigma * std + 1e-8),
            np.nan,
        )

        mid_s1 = pd.Series(mid).shift(d_k).to_numpy(dtype=float)
        mid_s2 = pd.Series(mid).shift(2 * d_k).to_numpy(dtype=float)
        up_s1 = pd.Series(up_log).shift(d_k).to_numpy(dtype=float)
        lo_s1 = pd.Series(lo_log).shift(d_k).to_numpy(dtype=float)

        denom_slope = float(d_k) * atr + 1e-8
        slope_mid = np.where(
            np.isfinite(mid) & np.isfinite(mid_s1) & np.isfinite(atr),
            (mid - mid_s1) / denom_slope,
            np.nan,
        )
        slope_up = np.where(
            np.isfinite(up_log) & np.isfinite(up_s1) & np.isfinite(atr),
            (up_log - up_s1) / denom_slope,
            np.nan,
        )
        slope_lo = np.where(
            np.isfinite(lo_log) & np.isfinite(lo_s1) & np.isfinite(atr),
            (lo_log - lo_s1) / denom_slope,
            np.nan,
        )
        curv_mid = np.where(
            np.isfinite(mid) & np.isfinite(mid_s1) & np.isfinite(mid_s2) & np.isfinite(atr),
            (mid - 2.0 * mid_s1 + mid_s2) / denom_slope,
            np.nan,
        )

        # +2=BullWalk, -2=BearWalk, +1=OpenExpand, -1=PinchSqueeze, 0=NeutralDrift
        valid_mode = np.isfinite(slope_up) & np.isfinite(slope_lo) & np.isfinite(pos)
        is_bull = valid_mode & (slope_up > 0.0) & (slope_lo > 0.0) & (pos > 0.5)
        is_bear = valid_mode & (slope_up < 0.0) & (slope_lo < 0.0) & (pos < -0.5)
        is_open = valid_mode & (~is_bull) & (~is_bear) & (slope_up > 0.0) & (slope_lo < 0.0)
        is_pinch = valid_mode & (~is_bull) & (~is_bear) & (~is_open) & (slope_up < 0.0) & (slope_lo > 0.0)
        mode = np.where(valid_mode, 0.0, np.nan)
        mode = np.where(is_pinch, -1.0, mode)
        mode = np.where(is_open, 1.0, mode)
        mode = np.where(is_bear, -2.0, mode)
        mode = np.where(is_bull, 2.0, mode)

        scales_dict[k] = {
            "d_k": np.array([d_k], dtype=int),
            "win_sq": np.array([win_sq], dtype=int),
            "mid_log": mid,
            "up_log": up_log,
            "lo_log": lo_log,
            "px_mid": px_mid,
            "px_up": px_up,
            "px_lo": px_lo,
            "width_raw": width_raw,
            "width_norm": width_norm,
            "sq_pct": sq_pct,
            "exp_rate": exp_rate,
            "pos": pos,
            "slope_mid": slope_mid,
            "slope_up": slope_up,
            "slope_lo": slope_lo,
            "curv_mid": curv_mid,
            "mode": mode,
        }

    return {
        "index": pd.DatetimeIndex(df.index),
        "close": close,
        "lc": lc,
        "atr20": atr,
        "scales": scales_dict,
    }


def _safe_nanmean_rows(mat: np.ndarray) -> np.ndarray:
    """Compute row-wise mean ignoring NaNs without RuntimeWarning on all-NaN rows."""
    fin = np.isfinite(mat)
    cnt = np.sum(fin, axis=1)
    s = np.sum(np.where(fin, mat, 0.0), axis=1)
    return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)


def convolve_triad_layer(
    layer_prev: np.ndarray,
    kernel: tuple[float, float, float] = TRIAD_KERNEL,
) -> np.ndarray:
    """Apply NaN-tolerant convex triad kernel across adjacent scale triplets."""
    n_t, m = layer_prev.shape
    if m < 3:
        raise ValueError(f"Need at least 3 scale columns to convolve, got {m}")
    w = np.asarray(kernel, dtype=float)
    if len(w) != 3 or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
        raise ValueError(f"Invalid convex 3-point triad kernel: {kernel}")

    out = np.full((n_t, m - 2), np.nan, dtype=float)
    for j in range(m - 2):
        tri = layer_prev[:, j : j + 3]
        fin = np.isfinite(tri)
        w_eff = np.where(fin, w[None, :], 0.0)
        w_sum = np.sum(w_eff, axis=1)
        num = np.sum(np.where(fin, tri, 0.0) * w_eff, axis=1)
        out[:, j] = np.where(w_sum > 0.0, num / np.maximum(w_sum, 1e-12), np.nan)
    return out


def compute_mtf_bb_pyramid(
    df: pd.DataFrame,
    scales: tuple[int, ...] = DEFAULT_PYRAMID_SCALES,
    atr_period: int = 20,
    band_sigma: float = 2.0,
    channels: tuple[str, ...] = PYRAMID_CHANNELS,
    kernel: tuple[float, float, float] = TRIAD_KERNEL,
) -> dict[str, Any]:
    """Compute strictly causal, log-symmetric recursive triad pyramid over MTF BB tensor.

    Accepts any OHLC timeframe (`1D`, `4H`, `1H`, ...) and any odd scale count `>= 3`
    so layers converge cleanly to a single Global Root node (`L_root` shape `(T, 1)`).
    """
    if len(scales) < 3 or len(scales) % 2 != 1:
        raise ValueError(
            f"Pyramid scales must have odd length >= 3 to converge to a single Root node; got {scales}"
        )

    base_tensor = compute_mtf_bb_field_tensor(
        df, scales=scales, atr_period=atr_period, band_sigma=band_sigma
    )
    base_scales = base_tensor["scales"]

    channels_out: dict[str, dict[str, Any]] = {}
    for ch in channels:
        l0 = np.column_stack([base_scales[k][ch] for k in scales])
        layers = [l0]
        cur = l0
        while cur.shape[1] >= 3:
            cur = convolve_triad_layer(cur, kernel=kernel)
            layers.append(cur)

        l_means = [_safe_nanmean_rows(ly) for ly in layers[:-1]] + [layers[-1][:, 0].copy()]
        cont_mat = np.hstack(layers[1:])
        continuum = _safe_nanmean_rows(cont_mat)
        root = layers[-1][:, 0].copy()
        fast = layers[1][:, 0].copy()
        mid_layer_idx = max(1, (len(layers) - 1) // 2)
        meso = layers[mid_layer_idx][:, layers[mid_layer_idx].shape[1] // 2].copy()
        macro = layers[1][:, -1].copy()
        shear = np.where(np.isfinite(fast) & np.isfinite(macro), fast - macro, np.nan)

        channels_out[ch] = {
            "layers": layers,
            "layer_means": l_means,
            "continuum": continuum,
            "root": root,
            "fast": fast,
            "meso": meso,
            "macro": macro,
            "shear": shear,
        }

    return {
        "index": base_tensor["index"],
        "close": base_tensor["close"],
        "lc": base_tensor["lc"],
        "atr20": base_tensor["atr20"],
        "scales": tuple(scales),
        "base_scales": base_scales,
        "channels": channels_out,
    }
