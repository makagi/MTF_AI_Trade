"""Independent First-Principles Pure-ZLEMA Support/Resistance & Handoff Field.

Built completely independently of SMA-based indicators (`scale_relative.py` /
`mtf_bb_field.py`), with zero SMA assumptions or heuristics transferred.

Design invariants:
  1. Strict causality (`0.0` max abs diff prior to any future shock).
  2. Exact log-dual symmetry (`D(lc) = 2 * lp0 - lc`, `D(lh) = 2 * lp0 - ll`,
     `D(ll) = 2 * lp0 - lh`):
       - All scale-volatility, S/R respect/health, and active-scale indices are
         strictly EVEN (`< 1e-10`, `0` index mismatches).
       - All signed distances, ZLEMA velocities, accelerations, self-overshoot
         flags, and S/R contact sides are strictly ODD (`< 1e-10`, exact flip).
  3. Scale-covariant log-geometric ladder (`ZLEMA_SR_LADDER`), no hardcoded
     timeframe dependencies.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.signal import lfilter

# 15-scale log-geometric (Fibonacci) ZLEMA ladder; focal indices k=2..12 (13h..1597h)
# always have k-2..k+2 available inside the ladder.
ZLEMA_SR_LADDER: tuple[int, ...] = (
    5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 2584, 4181
)
ZLEMA_FOCAL_KS: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)

TOUCH_SUBTYPES: tuple[str, ...] = ("CLEAN_TOUCH", "WICK_RECLAIM", "CLOSE_BREAK")
HANDOFF_ARCHETYPES: tuple[str, ...] = (
    "A_FAKEOUT_RECLAIM",
    "B1_HANDOFF_KP1_RESUME",
    "B2_HANDOFF_KP1_SANDWICH",
    "C_CASCADE_KP2_HOLD",
    "D_DEEP_BREAKDOWN",
)


def zlema_params(period: int) -> tuple[int, float, int]:
    """Return MQL5-aligned ZLEMA `(lag, alpha, warmup_end_idx)`."""
    p = int(period)
    if p < 1:
        raise ValueError(f"period must be >= 1, got {p}")
    lag = (p - 1) // 2
    alpha = 2.0 / (float(p) + 1.0)
    return lag, alpha, p + lag


def _causal_ewm(x: np.ndarray, alpha: float, warmup_end: int) -> np.ndarray:
    """Strictly causal, affine-equivariant EWM initialized at first finite value."""
    n = len(x)
    out = np.full(n, np.nan, dtype=float)
    fin = np.flatnonzero(np.isfinite(x))
    if len(fin) == 0:
        return out
    i0 = int(fin[0])
    seg = x[i0:].astype(float, copy=False)
    if np.all(np.isfinite(seg)):
        init_val = float(seg[0])
        y, _ = lfilter([alpha], [1.0, -(1.0 - alpha)], seg, zi=[init_val * (1.0 - alpha)])
        raw = np.full(n, np.nan, dtype=float)
        raw[i0:] = y
    else:
        raw = np.full(n, np.nan, dtype=float)
        prev = float(seg[0])
        cb = 1.0 - alpha
        for t in range(i0, n):
            xt = x[t]
            if np.isfinite(xt):
                prev = alpha * xt + cb * prev
                raw[t] = prev
    cut = max(i0, int(warmup_end))
    if cut < n:
        out[cut:] = raw[cut:]
    return out


def compute_zlema_log(
    lc: Sequence[float] | np.ndarray | pd.Series,
    period: int,
    enforce_full_warmup: bool = True,
) -> np.ndarray:
    """Compute strictly causal, exact log-dual-symmetric ZLEMA in log-price space.

    Formula:
        lag = (period - 1) // 2
        alpha = 2.0 / (period + 1.0)
        z_in[t] = 2.0 * lc[t] - lc[t - lag]
        Z[t] = alpha * z_in[t] + (1.0 - alpha) * Z[t - 1]

    Initialized from `lc[start - 1]` (not 0.0) so affine shift/reflection
    `D(lc) = 2 * lp0 - lc` maps `Z(D(lc)) == 2 * lp0 - Z(lc)` to machine precision.
    """
    x = np.asarray(lc, dtype=float)
    n = len(x)
    lag, alpha, warmup_end = zlema_params(period)
    out = np.full(n, np.nan, dtype=float)
    start = lag + 1
    if start >= n:
        return out

    while start < n and not (np.isfinite(x[start]) and np.isfinite(x[start - lag])):
        start += 1
    if start >= n:
        return out

    init_val = float(x[start - 1]) if np.isfinite(x[start - 1]) else float(x[start])
    z_in = 2.0 * x[start:] - x[start - lag : n - lag]
    raw = np.full(n, np.nan, dtype=float)
    if np.all(np.isfinite(z_in)):
        y, _ = lfilter([alpha], [1.0, -(1.0 - alpha)], z_in, zi=[init_val * (1.0 - alpha)])
        raw[start:] = y
    else:
        prev = init_val
        cb = 1.0 - alpha
        for idx, val in enumerate(z_in):
            t = start + idx
            if np.isfinite(val):
                prev = alpha * val + cb * prev
                raw[t] = prev

    cutoff = warmup_end if enforce_full_warmup else start
    if cutoff < n:
        out[cutoff:] = raw[cutoff:]
    return out


def _shift_causal(arr: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(arr, np.nan, dtype=float)
    if k <= 0:
        out[:] = arr
    elif k < len(arr):
        out[k:] = arr[:-k]
    return out


def compute_zlema_sr_ladder(
    df: pd.DataFrame,
    ladder: tuple[int, ...] = ZLEMA_SR_LADDER,
) -> dict[str, Any]:
    """Compute the independent Pure-ZLEMA multi-scale S/R field across `ladder`."""
    lc = np.log(df["close"].to_numpy(dtype=float))
    lh = np.log(df["high"].to_numpy(dtype=float))
    ll = np.log(df["low"].to_numpy(dtype=float))
    n = len(lc)

    tr_log = np.full(n, np.nan, dtype=float)
    if n > 1:
        pc = lc[:-1]
        tr_log[1:] = np.maximum(
            lh[1:] - ll[1:],
            np.maximum(np.abs(lh[1:] - pc), np.abs(ll[1:] - pc)),
        )
    elif n == 1:
        tr_log[0] = lh[0] - ll[0]

    z_by_s: dict[int, np.ndarray] = {}
    atr_by_s: dict[int, np.ndarray] = {}
    sig_by_s: dict[int, np.ndarray] = {}
    rms_by_s: dict[int, np.ndarray] = {}
    dk_by_s: dict[int, int] = {}

    for s in ladder:
        S = int(s)
        lag, alpha, warmup_end = zlema_params(S)
        d_k = max(1, int(round(S / 5.0)))
        dk_by_s[S] = d_k

        z_s = compute_zlema_log(lc, S, enforce_full_warmup=True)
        atr_s = _causal_ewm(tr_log, alpha=alpha, warmup_end=warmup_end)
        sig_s = np.where(np.isfinite(atr_s), np.sqrt(float(S)) * np.maximum(atr_s, 1e-8), np.nan)
        res_sq = np.where(np.isfinite(z_s), (lc - z_s) ** 2, np.nan)
        rms_sq = _causal_ewm(res_sq, alpha=alpha, warmup_end=warmup_end + S // 2)
        z_rms = np.where(np.isfinite(rms_sq), np.sqrt(np.maximum(rms_sq, 1e-16)), np.nan)

        z_by_s[S] = z_s
        atr_by_s[S] = atr_s
        sig_by_s[S] = sig_s
        rms_by_s[S] = z_rms

    scales_dict: dict[int, dict[str, Any]] = {}
    for idx, s in enumerate(ladder):
        S = int(s)
        d_k = dk_by_s[S]
        z_s = z_by_s[S]
        atr_s = atr_by_s[S]
        sig_s = sig_by_s[S]
        z_rms = rms_by_s[S]

        ok_sig = np.isfinite(sig_s) & (sig_s > 1e-8)
        sig_safe = np.where(ok_sig, sig_s, 1.0)
        dist = np.where(np.isfinite(z_s) & ok_sig, (lc - z_s) / sig_safe, np.nan)

        z_s1 = _shift_causal(z_s, d_k)
        denom_v = np.sqrt(float(d_k)) * np.maximum(np.where(np.isfinite(atr_s), atr_s, 1.0), 1e-8) + 1e-8
        vel = np.where(np.isfinite(z_s) & np.isfinite(z_s1) & np.isfinite(atr_s), (z_s - z_s1) / denom_v, np.nan)
        vel_s1 = _shift_causal(vel, d_k)
        acc = np.where(np.isfinite(vel) & np.isfinite(vel_s1), vel - vel_s1, np.nan)

        # Strictly ODD self-overshoot flag (+1: bullish overshoot / price < Z while Z rising & accel)
        ok_ov = np.isfinite(z_s) & np.isfinite(vel) & np.isfinite(acc)
        ov_bull = ok_ov & (lc - z_s < -1e-11) & (vel > 1e-11) & (acc > 1e-11)
        ov_bear = ok_ov & (lc - z_s > 1e-11) & (vel < -1e-11) & (acc < -1e-11)
        self_ov = np.where(ok_ov, np.where(ov_bull, 1.0, np.where(ov_bear, -1.0, 0.0)), np.nan)

        if idx + 1 < len(ladder):
            z_next = z_by_s[int(ladder[idx + 1])]
            gap_next = np.where(np.isfinite(z_s) & np.isfinite(z_next) & ok_sig, (z_s - z_next) / sig_safe, np.nan)
        else:
            gap_next = np.full(n, np.nan, dtype=float)

        if idx - 1 >= 0:
            z_prev = z_by_s[int(ladder[idx - 1])]
            gap_prev = np.where(np.isfinite(z_s) & np.isfinite(z_prev) & ok_sig, (z_prev - z_s) / sig_safe, np.nan)
        else:
            gap_prev = np.full(n, np.nan, dtype=float)

        scales_dict[S] = {
            "scale": S,
            "k_idx": idx,
            "d_k": d_k,
            "z": z_s,
            "atr_s": atr_s,
            "sigma": sig_s,
            "z_rms": z_rms,
            "dist": dist,
            "vel": vel,
            "acc": acc,
            "self_overshoot": self_ov,
            "gap_next": gap_next,
            "gap_prev": gap_prev,
        }

    return {
        "n": n,
        "ladder": tuple(int(s) for s in ladder),
        "lc": lc,
        "lh": lh,
        "ll": ll,
        "scales": scales_dict,
    }


def detect_zlema_sr_touches(
    df: pd.DataFrame,
    z_ladder: dict[str, Any],
    focal_ks: tuple[int, ...] = ZLEMA_FOCAL_KS,
    tol_mult: float = 0.08,
    barrier_mult: float = 0.50,
    cooldown_frac: float = 0.25,
) -> dict[int, list[dict[str, Any]]]:
    """Detect strictly causal, exact dual-symmetric Price <-> Z_k S/R contact events."""
    lc = z_ladder["lc"]
    lh = z_ladder["lh"]
    ll = z_ladder["ll"]
    n = int(z_ladder["n"])
    ladder = z_ladder["ladder"]
    eps = 1e-11

    out: dict[int, list[dict[str, Any]]] = {}
    for k in focal_ks:
        S_k = int(ladder[k])
        sd = z_ladder["scales"][S_k]
        z_arr = sd["z"]
        sig_arr = sd["sigma"]
        vel_arr = sd["vel"]
        acc_arr = sd["acc"]
        ov_arr = sd["self_overshoot"]
        gn_arr = sd["gap_next"]
        cd_k = max(2, int(round(cooldown_frac * float(S_k))))

        events: list[dict[str, Any]] = []
        last_touch_t = -10**9
        same_side_count = 0
        last_side = 0

        for t in range(1, n):
            zt = z_arr[t]
            zt_prev = z_arr[t - 1]
            sig = sig_arr[t]
            if not (np.isfinite(zt) and np.isfinite(zt_prev) and np.isfinite(sig) and sig > 1e-8):
                continue

            # Reset fatigue count when price closes cleanly on the opposite side
            prev_diff = lc[t - 1] - zt_prev
            if prev_diff > eps:
                side = 1  # approaching from above -> Support test
                touched = (ll[t] <= zt + tol_mult * sig)
            elif prev_diff < -eps:
                side = -1  # approaching from below -> Resistance test
                touched = (lh[t] >= zt - tol_mult * sig)
            else:
                continue

            if last_side != 0 and side != last_side:
                same_side_count = 0

            if not touched or (t - last_touch_t) < cd_k:
                continue

            last_touch_t = t
            if side == last_side:
                same_side_count += 1
            else:
                same_side_count = 1
                last_side = side

            # Strictly causal touch subtype at bar close t
            c_diff = float(side) * (lc[t] - zt)
            w_diff = (ll[t] - zt) if side == 1 else (zt - lh[t])
            if c_diff <= 0.0:
                subtype = "CLOSE_BREAK"
            elif w_diff < -eps:
                subtype = "WICK_RECLAIM"
            else:
                subtype = "CLEAN_TOUCH"

            # Symmetric barrier outcome anchored at Z_k[t] over [t+1 .. t+S_k]
            bar = barrier_mult * sig
            h_end = min(n - 1, t + S_k)
            outcome: int | None = None
            confirm_idx = h_end
            mfe = 0.0
            mae = 0.0
            brk_bar = -1

            if t + 1 <= h_end:
                if side == 1:
                    fav_arr = (lh[t + 1 : h_end + 1] - zt) / sig
                    adv_arr = (zt - ll[t + 1 : h_end + 1]) / sig
                else:
                    fav_arr = (zt - ll[t + 1 : h_end + 1]) / sig
                    adv_arr = (lh[t + 1 : h_end + 1] - zt) / sig
                mfe = float(max(0.0, np.max(fav_arr)))
                mae = float(max(0.0, np.max(adv_arr)))

                for off in range(len(fav_arr)):
                    hf = bool(fav_arr[off] >= barrier_mult)
                    ha = bool(adv_arr[off] >= barrier_mult)
                    if hf and ha:
                        outcome = None
                        confirm_idx = t + 1 + off
                        break
                    if hf:
                        outcome = 1
                        confirm_idx = t + 1 + off
                        break
                    if ha:
                        outcome = 0
                        confirm_idx = t + 1 + off
                        brk_bar = confirm_idx
                        break

            # If Z_k broke, test polarity flip (Support -> Resistance or vice versa) within 2*S_k
            polarity_flip_hold: int | None = None
            if outcome == 0 and brk_bar > 0 and brk_bar + 2 < n:
                opp_side = -side
                p_end = min(n - 1, brk_bar + 2 * S_k)
                retest_t = -1
                for u in range(brk_bar + 1, p_end):
                    zu = z_arr[u]
                    su = sig_arr[u]
                    if not (np.isfinite(zu) and np.isfinite(su) and su > 1e-8):
                        continue
                    # Price must be on the new (opposite) side before retesting Z_k
                    if opp_side == 1:
                        if lc[u - 1] > z_arr[u - 1] + eps and ll[u] <= zu + tol_mult * su:
                            retest_t = u
                            break
                    else:
                        if lc[u - 1] < z_arr[u - 1] - eps and lh[u] >= zu - tol_mult * su:
                            retest_t = u
                            break
                if retest_t > 0:
                    zr = z_arr[retest_t]
                    sr = sig_arr[retest_t]
                    r_end = min(n - 1, retest_t + S_k)
                    for u in range(retest_t + 1, r_end + 1):
                        if opp_side == 1:
                            hf2 = (lh[u] - zr) / sr >= barrier_mult
                            ha2 = (zr - ll[u]) / sr >= barrier_mult
                        else:
                            hf2 = (zr - ll[u]) / sr >= barrier_mult
                            ha2 = (lh[u] - zr) / sr >= barrier_mult
                        if hf2 and ha2:
                            polarity_flip_hold = None
                            break
                        if hf2:
                            polarity_flip_hold = 1
                            break
                        if ha2:
                            polarity_flip_hold = 0
                            break

            v_al = float(side * vel_arr[t]) if np.isfinite(vel_arr[t]) else float("nan")
            a_al = float(side * acc_arr[t]) if np.isfinite(acc_arr[t]) else float("nan")
            o_al = float(side * ov_arr[t]) if np.isfinite(ov_arr[t]) else float("nan")
            g_al = float(side * gn_arr[t]) if np.isfinite(gn_arr[t]) else float("nan")

            events.append({
                "t": int(t),
                "k": int(k),
                "scale_k": S_k,
                "side": int(side),
                "subtype": subtype,
                "touch_num": int(same_side_count),
                "vel_aligned": v_al,
                "acc_aligned": a_al,
                "self_overshoot_aligned": o_al,
                "gap_next_aligned": g_al,
                "outcome_hold": outcome,
                "confirm_idx": int(confirm_idx),
                "mfe_sr": mfe,
                "mae_sr": mae,
                "polarity_flip_hold": polarity_flip_hold,
            })

        out[int(k)] = events
    return out


def compute_causal_active_sr_scale(
    df: pd.DataFrame,
    z_ladder: dict[str, Any],
    touches_by_k: Mapping[int, list[dict[str, Any]]],
    focal_ks: tuple[int, ...] = ZLEMA_FOCAL_KS,
) -> dict[str, Any]:
    """Compute strictly causal, strictly EVEN online S/R respect memory & active scale `k*(t)`."""
    n = int(z_ladder["n"])
    lc = z_ladder["lc"]
    ladder = z_ladder["ladder"]
    ks = tuple(int(k) for k in focal_ks)
    nk = len(ks)
    eps = 1e-11

    respect_ema = np.full((n, nk), np.nan, dtype=float)
    sr_health = np.full((n, nk), np.nan, dtype=float)
    recent_cnt = np.zeros((n, nk), dtype=float)
    nearest_defended_k = np.full(n, -1, dtype=int)

    for ki, k in enumerate(ks):
        S_k = int(ladder[k])
        sd = z_ladder["scales"][S_k]
        z_arr = sd["z"]
        dist_arr = sd["dist"]
        vel_arr = sd["vel"]
        gn_arr = sd["gap_next"]

        # Schedule confirmed touch outcomes strictly at `confirm_idx` (zero lookahead!)
        conf_events: dict[int, list[int]] = {}
        for ev in touches_by_k[k]:
            if ev["outcome_hold"] is not None:
                cidx = int(ev["confirm_idx"])
                if 0 <= cidx < n:
                    conf_events.setdefault(cidx, []).append(int(ev["outcome_hold"]))

        # Exponential decay with scale-covariant half-life = 3 * S_k
        decay = float(np.exp(-np.log(2.0) / max(3.0 * float(S_k), 12.0)))
        # Prior weight 1.0 at neutral 0.50 respect
        w_sum = 0.0
        h_sum = 0.0
        for t in range(n):
            w_sum *= decay
            h_sum *= decay
            if t in conf_events:
                for out_val in conf_events[t]:
                    w_sum += 1.0
                    h_sum += float(out_val)
            if np.isfinite(z_arr[t]) and np.isfinite(dist_arr[t]) and np.isfinite(vel_arr[t]):
                r_emp = (h_sum + 1.0) / (w_sum + 2.0)
                respect_ema[t, ki] = r_emp
                recent_cnt[t, ki] = w_sum

                diff_t = lc[t] - z_arr[t]
                side_t = 1.0 if diff_t > eps else (-1.0 if diff_t < -eps else 0.0)
                vel_al = side_t * float(vel_arr[t])
                slope_score = 0.5 * (1.0 + float(np.tanh(vel_al / 0.25)))  # in [0, 1], strictly EVEN
                prox_score = float(np.exp(-0.75 * abs(float(dist_arr[t]))))  # in (0, 1], strictly EVEN
                gn_t = gn_arr[t]
                sep_score = float(np.tanh(abs(float(gn_t)) / 0.30)) if np.isfinite(gn_t) else 0.5
                # Multiplicative + additive strictly EVEN S/R health score
                sr_health[t, ki] = r_emp * (0.45 + 0.55 * slope_score) * (0.35 + 0.65 * prox_score) * (0.60 + 0.40 * sep_score)

    # Active k*: scale with highest causal sr_health at bar t
    active_k_causal = np.full(n, -1, dtype=int)
    for t in range(n):
        row = sr_health[t]
        fin = np.isfinite(row)
        if np.any(fin):
            best_i = int(np.argmax(np.where(fin, row, -1e9)))
            active_k_causal[t] = ks[best_i]

        # Nearest defended k: smallest k where Z_k is sloping WITH price's side & within 1.5*sigma_k
        for ki, k in enumerate(ks):
            S_k = int(ladder[k])
            sd = z_ladder["scales"][S_k]
            zt = sd["z"][t]
            vt = sd["vel"][t]
            dt = sd["dist"][t]
            if np.isfinite(zt) and np.isfinite(vt) and np.isfinite(dt):
                diff_t = lc[t] - zt
                side_t = 1.0 if diff_t > eps else (-1.0 if diff_t < -eps else 0.0)
                if side_t != 0.0 and (side_t * vt > 0.0) and abs(dt) <= 1.5:
                    nearest_defended_k[t] = k
                    break

    return {
        "focal_ks": ks,
        "respect_ema": respect_ema,
        "sr_health": sr_health,
        "recent_cnt": recent_cnt,
        "active_k_causal": active_k_causal,
        "nearest_defended_k": nearest_defended_k,
    }


def analyze_zlema_handoffs(
    df: pd.DataFrame,
    z_ladder: dict[str, Any],
    focal_ks: tuple[int, ...] = ZLEMA_FOCAL_KS,
    brk_atr_mult: float = 0.35,
    tol_mult: float = 0.08,
    barrier_mult: float = 0.50,
) -> dict[int, list[dict[str, Any]]]:
    """Track exact post-break handoff dynamics from failed `Z_k` to `Z_{k+1}` / `Z_{k+2}`."""
    lc = z_ladder["lc"]
    lh = z_ladder["lh"]
    ll = z_ladder["ll"]
    n = int(z_ladder["n"])
    ladder = z_ladder["ladder"]
    eps = 1e-11

    out: dict[int, list[dict[str, Any]]] = {}
    for k in focal_ks:
        if k + 2 >= len(ladder):
            out[int(k)] = []
            continue
        S_k = int(ladder[k])
        S_kp1 = int(ladder[k + 1])
        S_kp2 = int(ladder[k + 2])

        sd0 = z_ladder["scales"][S_k]
        sd1 = z_ladder["scales"][S_kp1]
        sd2 = z_ladder["scales"][S_kp2]

        z0, atr0, sig0, vel0 = sd0["z"], sd0["atr_s"], sd0["sigma"], sd0["vel"]
        z1, sig1, vel1 = sd1["z"], sd1["sigma"], sd1["vel"]
        z2, sig2 = sd2["z"], sd2["sigma"]
        cd_k = max(3, int(round(0.50 * float(S_k))))

        # Track causal parent Z_{k+1} touch count prior to t_brk (strictly causal)
        parent_touch_count = 0
        last_p_touch = -10**9
        cd_p = max(2, int(round(0.25 * float(S_kp1))))

        events: list[dict[str, Any]] = []
        last_brk = -10**9

        for t in range(1, n):
            # Maintain causal parent Z_{k+1} touch counter
            if np.isfinite(z1[t]) and np.isfinite(z1[t - 1]) and np.isfinite(sig1[t]) and sig1[t] > 1e-8:
                pd_prev = lc[t - 1] - z1[t - 1]
                p_touched = (
                    (pd_prev > eps and ll[t] <= z1[t] + tol_mult * sig1[t])
                    or (pd_prev < -eps and lh[t] >= z1[t] - tol_mult * sig1[t])
                )
                if p_touched and (t - last_p_touch) >= cd_p:
                    parent_touch_count += 1
                    last_p_touch = t

            if not (
                np.isfinite(z0[t]) and np.isfinite(z0[t - 1])
                and np.isfinite(z1[t]) and np.isfinite(z2[t])
                and np.isfinite(atr0[t]) and np.isfinite(sig0[t]) and np.isfinite(sig1[t])
                and atr0[t] > 1e-8 and sig0[t] > 1e-8 and sig1[t] > 1e-8
            ):
                continue

            if (t - last_brk) < cd_k:
                continue

            # Must have been on defended side d at t-1, and broke cleanly across Z_k at t
            prev_diff = lc[t - 1] - z0[t - 1]
            if prev_diff > eps:
                d = 1
            elif prev_diff < -eps:
                d = -1
            else:
                continue

            brk_pen = -float(d) * (lc[t] - z0[t]) / atr0[t]
            if brk_pen < brk_atr_mult:
                continue

            # Require Z_{k+1} to lie ahead on the defended side (gap > 0)
            gap_k_kp1 = float(d) * (z0[t] - z1[t]) / sig0[t]
            if gap_k_kp1 <= 1e-6:
                continue

            last_brk = t
            parent_vel_al = float(d * vel1[t]) if np.isfinite(vel1[t]) else float("nan")
            self_vel_al = float(d * vel0[t]) if np.isfinite(vel0[t]) else float("nan")
            p_touches_snap = int(parent_touch_count)

            # Follow post-break path up to 2 * S_{k+1} bars
            h_end = min(n - 1, t + 2 * S_kp1)
            archetype = "E_UNRESOLVED"
            tau_kp1: int | None = None
            confirm_idx = h_end

            # Phase 1: Does price reclaim Z_k first (exact symmetric mirror of break) OR reach Z_{k+1} first?
            u_kp1 = -1
            z0_brk = z0[t]
            reclaim_thr = brk_atr_mult * atr0[t]
            for u in range(t + 1, h_end + 1):
                if not (np.isfinite(z0[u]) and np.isfinite(z1[u]) and np.isfinite(sig1[u])):
                    continue
                reclaimed = float(d) * (lc[u] - z0[u]) >= reclaim_thr
                reached_kp1 = (
                    (ll[u] <= z1[u] + tol_mult * sig1[u]) if d == 1 else (lh[u] >= z1[u] - tol_mult * sig1[u])
                )
                if reached_kp1 and not reclaimed:
                    u_kp1 = u
                    tau_kp1 = u - t
                    break
                if reclaimed and not reached_kp1:
                    archetype = "A_FAKEOUT_RECLAIM"
                    confirm_idx = u
                    break
                if reached_kp1 and reclaimed:
                    u_kp1 = u
                    tau_kp1 = u - t
                    break

            # Phase 2: Price reached Z_{k+1} at u_kp1 -> test Z_{k+1} Hold vs Break
            if u_kp1 > 0 and u_kp1 < h_end:
                z1_ref = z1[u_kp1]
                s1_ref = sig1[u_kp1]
                kp1_outcome: int | None = None
                u_kp1_res = -1
                for u in range(u_kp1 + 1, h_end + 1):
                    if d == 1:
                        hf1 = (lh[u] - z1_ref) / s1_ref >= barrier_mult
                        ha1 = (z1_ref - ll[u]) / s1_ref >= barrier_mult
                    else:
                        hf1 = (z1_ref - ll[u]) / s1_ref >= barrier_mult
                        ha1 = (lh[u] - z1_ref) / s1_ref >= barrier_mult
                    if hf1 and ha1:
                        kp1_outcome = None
                        confirm_idx = u
                        break
                    if hf1:
                        kp1_outcome = 1
                        u_kp1_res = u
                        break
                    if ha1:
                        kp1_outcome = 0
                        u_kp1_res = u
                        break

                if kp1_outcome == 1:
                    # Z_{k+1} caught & held! Does price recover the broken Z_k[t_brk] level or stay capped below it?
                    resumed = False
                    res_end = min(h_end, u_kp1_res + S_kp1)
                    u_resume = res_end
                    for u in range(u_kp1 + 1, res_end + 1):
                        if float(d) * (lc[u] - z0_brk) > eps:
                            resumed = True
                            u_resume = u
                            break
                    archetype = "B1_HANDOFF_KP1_RESUME" if resumed else "B2_HANDOFF_KP1_SANDWICH"
                    confirm_idx = max(u_kp1_res, u_resume) if resumed else max(u_kp1_res, res_end)
                elif kp1_outcome == 0:
                    # Z_{k+1} ALSO broke! Does Z_{k+2} catch & hold?
                    u_kp2 = -1
                    for u in range(u_kp1_res, h_end + 1):
                        if not (np.isfinite(z2[u]) and np.isfinite(sig2[u]) and sig2[u] > 1e-8):
                            continue
                        hit2 = (ll[u] <= z2[u] + tol_mult * sig2[u]) if d == 1 else (lh[u] >= z2[u] - tol_mult * sig2[u])
                        if hit2:
                            u_kp2 = u
                            break
                    kp2_held = False
                    if u_kp2 > 0 and u_kp2 < h_end:
                        z2_ref = z2[u_kp2]
                        s2_ref = sig2[u_kp2]
                        for u in range(u_kp2 + 1, h_end + 1):
                            if d == 1:
                                hf2 = (lh[u] - z2_ref) / s2_ref >= barrier_mult
                                ha2 = (z2_ref - ll[u]) / s2_ref >= barrier_mult
                            else:
                                hf2 = (z2_ref - ll[u]) / s2_ref >= barrier_mult
                                ha2 = (lh[u] - z2_ref) / s2_ref >= barrier_mult
                            if hf2 and ha2:
                                confirm_idx = u
                                break
                            if hf2:
                                kp2_held = True
                                confirm_idx = u
                                break
                            if ha2:
                                confirm_idx = u
                                break
                    archetype = "C_CASCADE_KP2_HOLD" if kp2_held else "D_DEEP_BREAKDOWN"

            events.append({
                "t_brk": int(t),
                "k": int(k),
                "scale_k": S_k,
                "scale_kp1": S_kp1,
                "side": int(d),
                "archetype": archetype,
                "tau_kp1": tau_kp1,
                "tau_kp1_norm": None if tau_kp1 is None else float(tau_kp1) / float(S_k),
                "u_kp1": None if u_kp1 < 0 else int(u_kp1),
                "confirm_idx": int(confirm_idx),
                "parent_vel_aligned": parent_vel_al,
                "self_vel_aligned": self_vel_al,
                "gap_k_kp1": float(gap_k_kp1),
                "break_impulse": float(brk_pen),
                "parent_touches_prior": p_touches_snap,
            })

        out[int(k)] = events
    return out


__all__ = [
    "ZLEMA_SR_LADDER",
    "ZLEMA_FOCAL_KS",
    "TOUCH_SUBTYPES",
    "HANDOFF_ARCHETYPES",
    "zlema_params",
    "compute_zlema_log",
    "compute_zlema_sr_ladder",
    "detect_zlema_sr_touches",
    "compute_causal_active_sr_scale",
    "analyze_zlema_handoffs",
]
