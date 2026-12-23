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
# Extended 18-scale log-geometric ZLEMA ladder up to 17711 bars (supports 1m/1h/4h/1d ultra-macro).
ZLEMA_ULTRA_LADDER: tuple[int, ...] = (
    5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 2584, 4181, 6765, 10946, 17711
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
PAIR_STATES: tuple[str, ...] = (
    "PARALLEL_TREND",          # 0: Same-direction slopes, steady inter-line gap
    "DIVERGING_TREND",         # 1: Same-direction slopes, widening gap (acceleration)
    "CONVERGING_PULLBACK",     # 2: Same-direction slopes, narrowing gap (pullback/decel)
    "COUNTER_CROSS_APPROACH",  # 3: Opposite slopes, narrowing gap approaching cross
    "COUNTER_DIVERGING",       # 4: Opposite slopes, widening gap after cross
    "OSCILLATING_CHOP",        # 5: Repeated crosses or flat/tangled vibration
)
PRICE_POSITIONS: tuple[str, ...] = (
    "OUTSIDE_WITH",     # 0: Price beyond Z_k on the pair stack side
    "INSIDE_CORRIDOR",  # 1: Price strictly between Z_k and Z_{k+1}
    "OUTSIDE_BROKEN",   # 2: Price beyond Z_{k+1} against the pair stack
)
ZLEMA_KERNEL_U_GRID: tuple[float, ...] = (0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)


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


def compute_zlema_pair_geometry(
    ladder_state: Mapping[str, Any],
    k_idx: int,
    *,
    v_flat: float = 0.12,
    dgap_thr: float = 0.035,
) -> dict[str, np.ndarray]:
    """Compute strictly causal, exact log-dual-symmetric (Z_k, Z_{k+1}) pair kinematics.

    Parity invariants under `D(lc) = 2 * lp0 - lc`:
      - Strictly ODD: `gap_signed`, `order_sign`
      - Strictly EVEN: `abs_gap`, `d_abs_gap`, `cross_cnt`, `vel_flip_cnt`,
        `state_id` (`0..5` matching `PAIR_STATES`, `-1` invalid),
        `price_pos_id` (`0..2` matching `PRICE_POSITIONS`, `-1` invalid)
    """
    ladder = tuple(int(s) for s in ladder_state["ladder"])
    k = int(k_idx)
    if k < 0 or k + 1 >= len(ladder):
        raise ValueError(f"k_idx={k} out of range for ladder length {len(ladder)}")

    lc = np.asarray(ladder_state["lc"], dtype=float)
    sd0 = ladder_state["scales"][ladder[k]]
    sd1 = ladder_state["scales"][ladder[k + 1]]

    n = len(lc)
    S_k = int(sd0["scale"])
    d_k = int(sd0["d_k"])
    z0, sig0, v0 = sd0["z"], sd0["sigma"], sd0["vel"]
    z1, v1 = sd1["z"], sd1["vel"]
    eps = 1e-11

    ok = (
        np.isfinite(z0)
        & np.isfinite(z1)
        & np.isfinite(sig0)
        & (sig0 > 1e-8)
        & np.isfinite(v0)
        & np.isfinite(v1)
    )
    sig_safe = np.where(ok, sig0, 1.0)

    gap_signed = np.where(ok, (z0 - z1) / sig_safe, np.nan)
    abs_gap = np.abs(gap_signed)
    abs_gap_prev = _shift_causal(abs_gap, d_k)
    d_abs_gap = np.where(ok & np.isfinite(abs_gap_prev), abs_gap - abs_gap_prev, np.nan)

    order_sign = np.where(
        ok,
        np.where(gap_signed > eps, 1, np.where(gap_signed < -eps, -1, 0)),
        0,
    ).astype(np.int8)

    os_prev = np.zeros(n, dtype=np.int8)
    if n > 1:
        os_prev[1:] = order_sign[:-1]
    crossed = ((order_sign.astype(np.int16) * os_prev.astype(np.int16)) < 0).astype(float)
    win_cross = max(4, S_k // 2)
    cross_cnt = pd.Series(crossed).rolling(win_cross, min_periods=1).sum().to_numpy(dtype=float)

    v0_prev = _shift_causal(v0, 1)
    vflip = np.where(
        np.isfinite(v0) & np.isfinite(v0_prev),
        np.where(v0 * v0_prev < -1e-24, 1.0, 0.0),
        0.0,
    )
    vel_flip_cnt = pd.Series(vflip).rolling(S_k, min_periods=1).sum().to_numpy(dtype=float)

    state_id = np.full(n, -1, dtype=np.int8)
    valid_st = ok & np.isfinite(d_abs_gap)

    same_dir = valid_st & (v0 * v1 > 1e-24)
    opp_dir = valid_st & (v0 * v1 <= 1e-24)
    both_flat = valid_st & (np.abs(v0) < v_flat) & (np.abs(v1) < v_flat)
    is_osc = valid_st & ((cross_cnt >= 2.0) | (both_flat & (abs_gap < 0.08)) | (order_sign == 0))

    state_id[is_osc] = 5
    rem = valid_st & (~is_osc)

    rem_same = rem & same_dir
    state_id[rem_same & (d_abs_gap > dgap_thr)] = 1
    state_id[rem_same & (d_abs_gap < -dgap_thr)] = 2
    state_id[rem_same & (np.abs(d_abs_gap) <= dgap_thr)] = 0

    rem_opp = rem & opp_dir
    state_id[rem_opp & (d_abs_gap <= 0.0)] = 3
    state_id[rem_opp & (d_abs_gap > 0.0)] = 4

    price_pos_id = np.full(n, -1, dtype=np.int8)
    ok_pos = ok & (order_sign != 0)
    d_lc_z0 = order_sign.astype(float) * (lc - z0)
    d_lc_z1 = order_sign.astype(float) * (lc - z1)
    price_pos_id[ok_pos & (d_lc_z0 >= 0.0)] = 0
    price_pos_id[ok_pos & (d_lc_z0 < 0.0) & (d_lc_z1 >= 0.0)] = 1
    price_pos_id[ok_pos & (d_lc_z1 < 0.0)] = 2

    return {
        "gap_signed": gap_signed,
        "abs_gap": abs_gap,
        "d_abs_gap": d_abs_gap,
        "order_sign": order_sign,
        "cross_cnt": cross_cnt,
        "vel_flip_cnt": vel_flip_cnt,
        "state_id": state_id,
        "price_pos_id": price_pos_id,
    }


def compute_zlema_pair_ladder(
    ladder_state: Mapping[str, Any],
    pair_ks: Sequence[int] | None = None,
    *,
    v_flat: float = 0.12,
    dgap_thr: float = 0.035,
) -> dict[int, dict[str, np.ndarray]]:
    """Compute `(Z_k, Z_{k+1})` pair geometry across all requested scale indices."""
    n_scales = len(ladder_state["ladder"])
    ks = tuple(range(0, n_scales - 1)) if pair_ks is None else tuple(int(k) for k in pair_ks)
    return {
        k: compute_zlema_pair_geometry(ladder_state, k, v_flat=v_flat, dgap_thr=dgap_thr)
        for k in ks
    }


def compute_zlema_cascade_state(
    pair_ladder: Mapping[int, Mapping[str, np.ndarray]],
    k_idx: int,
) -> dict[str, np.ndarray]:
    """Compute strictly causal, strictly EVEN coupled cascade state for `P_k <-> P_{k+1}` (and `P_{k+2}`).

    Returns:
      - `co_aligned`: `+1` (same order_sign), `-1` (opposite order_sign), `0` (invalid)
      - `coupled_id`: `state_k * 6 + state_{k+1}` in `0..35` (`-1` if invalid)
      - `upward_breakdown_level`: `0` (low: co-aligned PAR/DIV), `1` (mild: co CONV/OSC),
        `2` (elevated: co CTR_X/CTR_DIV or counter PAR/DIV/OSC),
        `3` (severe: counter CONV/CTR_X/CTR_DIV), `-1` (invalid)
      - `upward_ignition_flag`: `1` when child `DIVERGING_TREND` co-aligned while parent stalled (`CONV/CTR_X/OSC`)
      - `cascade_collapse_trap`: `1` on high-collapse / snapback coupled cells
        (`CTR_X x CONV` or `CTR_DIV x {CTR_X, CTR_DIV}` or `OSC x CTR_DIV`)
      - `two_hop_breakdown_front`: when `k+2` exists, tracks wave progression into grandparent (`0..3`, `-1` N/A)
    """
    k = int(k_idx)
    if k not in pair_ladder or (k + 1) not in pair_ladder:
        raise ValueError(f"Both k={k} and k+1={k + 1} must exist in pair_ladder")

    pk = pair_ladder[k]
    pp = pair_ladder[k + 1]
    sk = np.asarray(pk["state_id"], dtype=np.int8)
    sp = np.asarray(pp["state_id"], dtype=np.int8)
    ok_sign = np.asarray(pk["order_sign"], dtype=np.int8)
    op_sign = np.asarray(pp["order_sign"], dtype=np.int8)
    n = len(sk)

    valid = (sk >= 0) & (sp >= 0)
    prod = ok_sign.astype(np.int16) * op_sign.astype(np.int16)
    co_aligned = np.where(valid, np.where(prod > 0, 1, np.where(prod < 0, -1, 0)), 0).astype(np.int8)

    coupled_id = np.where(valid, sk.astype(np.int16) * 6 + sp.astype(np.int16), -1).astype(np.int8)

    up_brk = np.full(n, -1, dtype=np.int8)
    co_pos = valid & (co_aligned == 1)
    co_neg = valid & (co_aligned == -1)
    up_brk[co_pos & np.isin(sk, [0, 1])] = 0
    up_brk[co_pos & np.isin(sk, [2, 5])] = 1
    up_brk[co_pos & np.isin(sk, [3, 4])] = 2
    up_brk[co_neg & np.isin(sk, [0, 1, 5])] = 2
    up_brk[co_neg & np.isin(sk, [2, 3, 4])] = 3
    up_brk[valid & (co_aligned == 0)] = 1

    up_ign = (valid & (sk == 1) & (co_aligned == 1) & np.isin(sp, [2, 3, 5])).astype(np.int8)

    trap = (
        valid
        & (
            ((sk == 3) & (sp == 2))
            | ((sk == 4) & np.isin(sp, [3, 4]))
            | ((sk == 5) & (sp == 4))
            | ((sk == 3) & (sp == 3))
        )
    ).astype(np.int8)

    two_hop = np.full(n, -1, dtype=np.int8)
    if (k + 2) in pair_ladder:
        sg = np.asarray(pair_ladder[k + 2]["state_id"], dtype=np.int8)
        v3 = valid & (sg >= 0)
        two_hop[v3 & np.isin(sk, [0, 1]) & np.isin(sp, [0, 1])] = 0
        two_hop[v3 & np.isin(sk, [3, 4]) & np.isin(sp, [0, 1])] = 1
        two_hop[v3 & np.isin(sk, [2, 3, 4]) & (sp == 2)] = 2
        two_hop[v3 & np.isin(sk, [3, 4]) & np.isin(sp, [3, 4])] = 3

    return {
        "co_aligned": co_aligned,
        "coupled_id": coupled_id,
        "upward_breakdown_level": up_brk,
        "upward_ignition_flag": up_ign,
        "cascade_collapse_trap": trap,
        "two_hop_breakdown_front": two_hop,
    }


def compute_conditional_transfer_entropy(
    src: np.ndarray,
    cur: np.ndarray,
    nxt: np.ndarray,
    *,
    n_states: int = 6,
    min_samples: int = 100,
) -> float:
    """Exact empirical conditional mutual information `I(src; nxt | cur)` in bits."""
    s_arr = np.asarray(src)
    c_arr = np.asarray(cur)
    y_arr = np.asarray(nxt)
    m = (s_arr >= 0) & (c_arr >= 0) & (y_arr >= 0) & (s_arr < n_states) & (c_arr < n_states) & (y_arr < n_states)
    n_ok = int(np.sum(m))
    if n_ok < int(min_samples):
        return float("nan")
    s = s_arr[m].astype(np.int64)
    c = c_arr[m].astype(np.int64)
    y = y_arr[m].astype(np.int64)
    idx_csy = (c * n_states + s) * n_states + y
    cnt_csy = np.bincount(idx_csy, minlength=n_states**3).reshape(n_states, n_states, n_states).astype(float)
    cnt_cs = cnt_csy.sum(axis=2, keepdims=True)
    cnt_cy = cnt_csy.sum(axis=1, keepdims=True)
    cnt_c = cnt_csy.sum(axis=(1, 2), keepdims=True)

    p_csy = cnt_csy / float(n_ok)
    mask = cnt_csy > 0.0
    num = cnt_csy[mask] * np.broadcast_to(cnt_c, cnt_csy.shape)[mask]
    den = np.broadcast_to(cnt_cs, cnt_csy.shape)[mask] * np.broadcast_to(cnt_cy, cnt_csy.shape)[mask]
    return float(np.sum(p_csy[mask] * np.log2(np.maximum(num / np.maximum(den, 1e-18), 1e-18))))


def compute_zlema_projected_reach_field(
    ladder_state: Mapping[str, Any],
    k_idx: int,
    *,
    horizon_bars: int | None = None,
    wall_min_offset: int = 2,
    wall_max_offset: int = 5,
    max_runway_sigma: float = 3.0,
) -> dict[str, np.ndarray]:
    """Compute strictly causal, exact log-dual-symmetric ZLEMA projected rail & wall reach field.

    Captures two physical determinants of how far price can travel over scale `k`:
      1. Kinematic projection of `Z_k` (`proj_linear_delta`, `proj_curv_delta`, `proj_rail_gap`)
         in `sigma_k` units over `h = horizon_bars` (defaults to `S_k`).
      2. Ahead higher-scale ZLEMA obstacles (`m in [k + wall_min_offset .. k + wall_max_offset]`):
         - `runway_any_long` / `runway_any_short`: distance to nearest higher ZLEMA ahead
         - `runway_opp_long` / `runway_opp_short`: distance to nearest OPPOSING-slope higher ZLEMA ahead
         - `ix_room_long` / `ix_room_short`: remaining room to dynamic kinematic intersection ceiling `(tau*, P*)`

    Dual-symmetry invariants under `D(lc) = 2 * lp0 - lc`:
      - Strictly ODD: `proj_linear_delta`, `proj_curv_delta`, `proj_rail_gap`, `wall_cap_asymmetry`
      - Exact mirror pairs (`long(D) == short(orig)`): `runway_any_*`, `runway_opp_*`, `ix_room_*`, `is_open_sky_*`
      - Strictly EVEN: `min_opp_wall_dist`
    """
    ladder = tuple(int(s) for s in ladder_state["ladder"])
    k = int(k_idx)
    if k < 0 or k >= len(ladder):
        raise ValueError(f"k_idx={k} out of range for ladder length {len(ladder)}")

    lc = np.asarray(ladder_state["lc"], dtype=float)
    n = len(lc)
    sd = ladder_state["scales"][ladder[k]]
    S_k = int(sd["scale"])
    d_k = int(sd["d_k"])
    h = float(S_k if horizon_bars is None else int(horizon_bars))
    z_k = sd["z"]
    sig_k = sd["sigma"]
    eps = 1e-11
    cap = float(max_runway_sigma)

    ok_k = np.isfinite(z_k) & np.isfinite(sig_k) & (sig_k > 1e-8)
    sig_safe = np.where(ok_k, sig_k, 1.0)

    # Raw per-bar log-slope g_k and per-bar acceleration a_k (strictly ODD)
    z_prev = _shift_causal(z_k, d_k)
    g_k = np.where(ok_k & np.isfinite(z_prev), (z_k - z_prev) / float(d_k), np.nan)
    g_prev = _shift_causal(g_k, d_k)
    a_k = np.where(np.isfinite(g_k) & np.isfinite(g_prev), (g_k - g_prev) / float(d_k), np.nan)

    proj_linear_delta = np.where(np.isfinite(g_k), (g_k * h) / sig_safe, np.nan)
    proj_curv_delta = np.where(
        np.isfinite(g_k) & np.isfinite(a_k),
        (g_k * h + 0.25 * a_k * h * h) / sig_safe,
        proj_linear_delta,
    )
    proj_rail_gap = np.where(np.isfinite(g_k), (z_k + g_k * h - lc) / sig_safe, np.nan)

    # Higher-scale ZLEMA obstacles (strictly scale-relative offsets k+wall_min_offset .. k+wall_max_offset)
    runway_any_long = np.where(ok_k, cap, np.nan)
    runway_any_short = np.where(ok_k, cap, np.nan)
    runway_opp_long = np.where(ok_k, cap, np.nan)
    runway_opp_short = np.where(ok_k, cap, np.nan)
    ix_room_long = np.where(ok_k, cap, np.nan)
    ix_room_short = np.where(ok_k, cap, np.nan)

    # Reference positive speed toward wall (symmetric for long/short)
    v_ref_base = 0.50 * sig_safe / max(h, 1.0)
    v_push_long = np.where(np.isfinite(g_k), np.maximum(g_k, v_ref_base), v_ref_base)
    v_push_short = np.where(np.isfinite(g_k), np.maximum(-g_k, v_ref_base), v_ref_base)

    m_lo = k + int(wall_min_offset)
    m_hi = min(len(ladder) - 1, k + int(wall_max_offset))
    for m in range(m_lo, m_hi + 1):
        sd_m = ladder_state["scales"][ladder[m]]
        z_m = sd_m["z"]
        d_m = int(sd_m["d_k"])
        z_m_prev = _shift_causal(z_m, d_m)
        g_m = np.where(np.isfinite(z_m) & np.isfinite(z_m_prev), (z_m - z_m_prev) / float(d_m), np.nan)

        ok_m = ok_k & np.isfinite(z_m)
        dist_up = np.where(ok_m, (z_m - lc) / sig_safe, np.nan)
        dist_dn = np.where(ok_m, (lc - z_m) / sig_safe, np.nan)

        # Any ahead higher ZLEMA
        up_m = ok_m & (z_m - lc > eps)
        dn_m = ok_m & (lc - z_m > eps)
        runway_any_long = np.where(up_m, np.minimum(runway_any_long, np.minimum(cap, dist_up)), runway_any_long)
        runway_any_short = np.where(dn_m, np.minimum(runway_any_short, np.minimum(cap, dist_dn)), runway_any_short)

        # Opposing-slope ahead higher ZLEMA & kinematic future intersection ceiling
        ok_gm = ok_m & np.isfinite(g_m)
        opp_up = ok_gm & (z_m - lc > eps) & (g_m < -eps)
        opp_dn = ok_gm & (lc - z_m > eps) & (g_m > eps)
        runway_opp_long = np.where(opp_up, np.minimum(runway_opp_long, np.minimum(cap, dist_up)), runway_opp_long)
        runway_opp_short = np.where(opp_dn, np.minimum(runway_opp_short, np.minimum(cap, dist_dn)), runway_opp_short)

        # Dynamic intersection room: tau* = (z_m - lc) / (v_push - g_m), room = (v_push * tau*) / sigma_k
        denom_up = np.maximum(v_push_long - g_m, 1e-12)
        room_up = np.where(opp_up, (v_push_long * (z_m - lc) / denom_up) / sig_safe, cap)
        ix_room_long = np.where(opp_up, np.minimum(ix_room_long, np.minimum(cap, room_up)), ix_room_long)

        denom_dn = np.maximum(v_push_short + g_m, 1e-12)
        room_dn = np.where(opp_dn, (v_push_short * (lc - z_m) / denom_dn) / sig_safe, cap)
        ix_room_short = np.where(opp_dn, np.minimum(ix_room_short, np.minimum(cap, room_dn)), ix_room_short)

    wall_cap_asymmetry = np.where(ok_k, runway_opp_long - runway_opp_short, np.nan)
    min_opp_wall_dist = np.where(ok_k, np.minimum(runway_opp_long, runway_opp_short), np.nan)
    is_open_sky_long = np.where(ok_k, (runway_opp_long >= 1.5).astype(np.int8), -1).astype(np.int8)
    is_open_sky_short = np.where(ok_k, (runway_opp_short >= 1.5).astype(np.int8), -1).astype(np.int8)

    return {
        "proj_linear_delta": proj_linear_delta,
        "proj_curv_delta": proj_curv_delta,
        "proj_rail_gap": proj_rail_gap,
        "runway_any_long": runway_any_long,
        "runway_any_short": runway_any_short,
        "runway_opp_long": runway_opp_long,
        "runway_opp_short": runway_opp_short,
        "ix_room_long": ix_room_long,
        "ix_room_short": ix_room_short,
        "wall_cap_asymmetry": wall_cap_asymmetry,
        "min_opp_wall_dist": min_opp_wall_dist,
        "is_open_sky_long": is_open_sky_long,
        "is_open_sky_short": is_open_sky_short,
    }


def _zero_intercept_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Closed-form zero-intercept Ridge on strictly ODD features/targets (exact log-dual invariance)."""
    p = X.shape[1]
    a_mat = X.T @ X + float(alpha) * np.eye(p, dtype=float)
    b_vec = X.T @ y
    return np.linalg.solve(a_mat, b_vec)


def fit_zlema_2branch_kernels_causal(
    ladder_state: Mapping[str, Any],
    pair_ladder: Mapping[int, Mapping[str, np.ndarray]],
    solve_ks: Sequence[int],
    train_end_idx: int,
    *,
    horizon_max: int = 144,
    ridge_alpha: float = 40.0,
    u_grid: Sequence[float] = ZLEMA_KERNEL_U_GRID,
) -> dict[str, Any]:
    """Causally calibrate universal 6-state 2-branch (`hold` vs `trans`) dimensionless ZLEMA kernels.

    Strictly uses only bars with `t + tau <= train_end_idx` (zero future leakage).
    Fits zero-intercept Ridge on strictly ODD primitives `[d0_n, v0_n, g0_n, d_ch_n]` so
    calibrated coefficients are strictly invariant under log-dual reflection (`< 1e-12`).
    """
    ladder = tuple(int(s) for s in ladder_state["ladder"])
    ks = tuple(int(k) for k in solve_ks)
    if len(ks) < 2:
        raise ValueError("solve_ks must contain at least 2 adjacent scales")
    pair_ks_use = ks[:-1]
    n_tot = len(ladder_state["lc"])
    cut = min(int(train_end_idx), n_tot - 1)
    H = int(horizon_max)
    u_tuple = tuple(float(u) for u in u_grid)

    # Precompute strictly ODD primitives per pair scale
    prim: dict[int, dict[str, Any]] = {}
    for k in pair_ks_use:
        if k - 1 < 0 or k + 1 >= len(ladder):
            raise ValueError(f"k={k} requires k-1 and k+1 in ladder")
        S_k, S_p1, S_m1 = ladder[k], ladder[k + 1], ladder[k - 1]
        sd = ladder_state["scales"][S_k]
        d_k = int(sd["d_k"])
        zk = sd["z"]
        zp = ladder_state["scales"][S_p1]["z"]
        zm = ladder_state["scales"][S_m1]["z"]
        sig = sd["sigma"]
        sig_s = np.where(np.isfinite(sig) & (sig > 1e-8), sig, np.nan)

        delta = zk - zp
        d_prev = _shift_causal(delta, d_k)
        ddelta = (delta - d_prev) / float(d_k)
        zk_prev = _shift_causal(zk, d_k)
        gk = (zk - zk_prev) / float(d_k)

        st_k = np.asarray(pair_ladder[k]["state_id"], dtype=np.int8)
        st_nxt = np.full(n_tot, -1, dtype=np.int8)
        if d_k < n_tot:
            st_nxt[:-d_k] = st_k[d_k:]
        y_tr = np.full(n_tot, np.nan, dtype=float)
        m01 = np.isin(st_k, [0, 1]) & (st_nxt >= 0)
        m235 = np.isin(st_k, [2, 3, 5]) & (st_nxt >= 0)
        m4 = (st_k == 4) & (st_nxt >= 0)
        y_tr[m01] = np.isin(st_nxt[m01], [2, 3, 4, 5]).astype(float)
        y_tr[m235] = np.isin(st_nxt[m235], [0, 1]).astype(float)
        y_tr[m4] = np.isin(st_nxt[m4], [0, 1]).astype(float)

        prim[k] = {
            "S_k": S_k, "d_k": d_k, "zk": zk, "zp": zp, "sig": sig_s,
            "d0_n": delta / sig_s,
            "v0_n": (ddelta * float(S_k)) / sig_s,
            "g0_n": (gk * float(S_k)) / sig_s,
            "d_ch_n": (zm - zk) / sig_s,
            "st": st_k, "y_tr": y_tr,
        }

    state_kernels: dict[int, dict[str, dict[float, list[float]]]] = {
        st: {"hold": {}, "trans": {}, "all": {}} for st in range(6)
    }
    own_kernels: dict[int, dict[str, dict[float, list[float]]]] = {
        st: {"hold": {}, "trans": {}, "all": {}} for st in range(6)
    }

    for u in u_tuple:
        if u == 0.0:
            for st in range(6):
                for br in ("hold", "trans", "all"):
                    state_kernels[st][br][0.0] = [1.0, 0.0, 0.0, 0.0]
                    own_kernels[st][br][0.0] = [0.0, 0.0, 0.0, 0.0]
            continue

        buf_d: dict[tuple[int, str], tuple[list[list[float]], list[float]]] = {
            (st, br): ([], []) for st in range(6) for br in ("hold", "trans", "all")
        }
        buf_o: dict[tuple[int, str], tuple[list[list[float]], list[float]]] = {
            (st, br): ([], []) for st in range(6) for br in ("hold", "trans", "all")
        }

        for k in pair_ks_use:
            pr = prim[k]
            S_k, d_k = pr["S_k"], pr["d_k"]
            tau = max(1, int(round(u * float(S_k))))
            if tau > H:
                continue
            # Strictly causal: both t + tau <= cut AND t + d_k <= cut (for y_tr label!)
            max_t = cut - max(tau, d_k)
            if max_t <= 10:
                continue
            ts_u = np.arange(0, max_t + 1, max(2, d_k))
            d0, v0, g0, dc = pr["d0_n"][ts_u], pr["v0_n"][ts_u], pr["g0_n"][ts_u], pr["d_ch_n"][ts_u]
            sig = pr["sig"][ts_u]
            y_del = (pr["zk"][ts_u + tau] - pr["zp"][ts_u + tau]) / sig
            y_own = (pr["zk"][ts_u + tau] - pr["zk"][ts_u]) / sig
            st_u, ytr_u = pr["st"][ts_u], pr["y_tr"][ts_u]
            ok = (
                np.isfinite(d0) & np.isfinite(v0) & np.isfinite(g0) & np.isfinite(dc)
                & np.isfinite(y_del) & np.isfinite(y_own) & (st_u >= 0) & np.isfinite(ytr_u)
            )
            for ii in np.flatnonzero(ok):
                st_i = int(st_u[ii])
                feat = [float(d0[ii]), float(v0[ii]), float(g0[ii]), float(dc[ii])]
                yd, yo = float(y_del[ii]), float(y_own[ii])
                br = "trans" if ytr_u[ii] > 0.5 else "hold"
                buf_d[(st_i, "all")][0].append(feat); buf_d[(st_i, "all")][1].append(yd)
                buf_d[(st_i, br)][0].append(feat); buf_d[(st_i, br)][1].append(yd)
                buf_o[(st_i, "all")][0].append(feat); buf_o[(st_i, "all")][1].append(yo)
                buf_o[(st_i, br)][0].append(feat); buf_o[(st_i, br)][1].append(yo)

        for st in range(6):
            for buf_cur, kmap_cur, fb in (
                (buf_d, state_kernels, [float(np.exp(-0.8 * u)), 0.0, 0.0, 0.0]),
                (buf_o, own_kernels, [0.0, 0.0, 0.0, 0.0]),
            ):
                Xa = np.asarray(buf_cur[(st, "all")][0], dtype=float)
                ya = np.asarray(buf_cur[(st, "all")][1], dtype=float)
                ca = [float(x) for x in _zero_intercept_ridge(Xa, ya, ridge_alpha)] if len(ya) >= 25 else fb
                kmap_cur[st]["all"][u] = ca
                for br in ("hold", "trans"):
                    Xb = np.asarray(buf_cur[(st, br)][0], dtype=float)
                    yb = np.asarray(buf_cur[(st, br)][1], dtype=float)
                    kmap_cur[st][br][u] = (
                        [float(x) for x in _zero_intercept_ridge(Xb, yb, ridge_alpha)]
                        if len(yb) >= 35 else ca
                    )

    # Top boundary macro inertial calibration (strictly <= cut)
    k_top = ks[-1]
    S_top = ladder[k_top]
    sd_top = ladder_state["scales"][S_top]
    d_top = int(sd_top["d_k"])
    z_top, sig_top = sd_top["z"], sd_top["sigma"]
    sig_top_s = np.where(np.isfinite(sig_top) & (sig_top > 1e-8), sig_top, np.nan)
    g_top_n = ((z_top - _shift_causal(z_top, d_top)) / float(d_top)) * float(S_top) / sig_top_s

    raw_top_taus = (0, 6, 12, 24, 48, 72, 108, 144)
    top_grid_taus = [t_g for t_g in raw_top_taus if t_g <= H]
    if top_grid_taus[-1] != H:
        top_grid_taus.append(H)
    top_coefs = [0.0]
    for tau in top_grid_taus[1:]:
        max_t = cut - tau
        if max_t <= 10:
            top_coefs.append(0.0)
            continue
        ts_t = np.arange(0, max_t + 1, max(4, min(12, d_top)))
        gt = g_top_n[ts_t]
        yt = (z_top[ts_t + tau] - z_top[ts_t]) / sig_top_s[ts_t]
        ok = np.isfinite(gt) & np.isfinite(yt)
        if int(np.sum(ok)) >= 30:
            c_t = float(_zero_intercept_ridge(gt[ok, None], yt[ok], ridge_alpha)[0])
        else:
            c_t = 0.0
        top_coefs.append(c_t)

    return {
        "u_grid": list(u_tuple),
        "solve_ks": list(ks),
        "state_kernels": state_kernels,
        "own_kernels": own_kernels,
        "top_grid_taus": top_grid_taus,
        "top_coefs": top_coefs,
        "train_end_idx": cut,
    }


def _interp_kernel_4f(
    u_grid: Sequence[float],
    km: Mapping[float, Sequence[float]],
    d0_n: float,
    v0_n: float,
    g0_n: float,
    d_ch_n: float,
    S_k: int,
    sig_k: float,
    H: int,
    val_at_0: float,
) -> np.ndarray:
    u_pts = np.asarray(u_grid, dtype=float)
    y_pts = np.empty(len(u_pts), dtype=float)
    for i, u in enumerate(u_grid):
        c0, c1, c2, c3 = km[float(u)]
        y_pts[i] = c0 * d0_n + c1 * v0_n + c2 * g0_n + c3 * d_ch_n
    taus = np.arange(0, H + 1, dtype=float)
    u_q = np.minimum(taus / float(S_k), float(u_pts[-1]))
    out = np.interp(u_q, u_pts, y_pts) * sig_k
    out[0] = val_at_0
    return out


def solve_zlema_2branch_tridiagonal(
    ladder_state: Mapping[str, Any],
    pair_ladder: Mapping[int, Mapping[str, np.ndarray]],
    solve_ks: Sequence[int],
    t_idx: int,
    kernels: Mapping[str, Any],
    *,
    p_trans_by_k: Mapping[int, float] | None = None,
    horizon_max: int = 144,
    n_iters: int = 5,
    relax_lambda: float = 0.60,
) -> dict[str, Any]:
    """Tridiagonal self-consistent Gauss-Seidel solver for 2-branch (`hold` vs `trans`) ZLEMA trajectories.

    At every scale `k`, solves the strictly diagonally dominant coupled fixed-point system:
        Z_k^(m+1) = w_own * Z_{k,own} + w_bu * ZLEMA_bu[Z_{k-1}^(m+1)] + w_td * (Z_{k+1}^(m) + Delta_k)

    Also extracts dynamic moving-wall diagnostics (all strictly causal & strictly EVEN):
      - `bimodal_spread`: `|Z_hold - Z_trans| / sigma_k` (`[n_k, H+1]`)
      - `dyn_wall_cross_tau`: earliest future bar `tau >= 1` where moving `Z_exp[j]` crosses `Z_exp[j+1]` (`-1` if none)
      - `dyn_turn_tau`: future bar `tau` of max favorable excursion along `order_sign_k`
      - `dyn_reach_exp`: predicted max excursion in `sigma_k` units along `order_sign_k`
      - `dyn_parent_room`: minimum future clearance `(order_sign_k * (Z_exp[j] - Z_exp[j+1])) / sigma_k`
    """
    ladder = tuple(int(s) for s in ladder_state["ladder"])
    ks = tuple(int(k) for k in solve_ks)
    n_k = len(ks)
    H = int(horizon_max)
    taus = np.arange(0, H + 1, dtype=float)
    t = int(t_idx)
    u_grid = kernels["u_grid"]
    sk_cal = kernels["state_kernels"]
    ok_cal = kernels["own_kernels"]

    S_arr = [ladder[k] for k in ks]
    d_arr = [int(ladder_state["scales"][S]["d_k"]) for S in S_arr]
    z0 = np.array([float(ladder_state["scales"][S]["z"][t]) for S in S_arr], dtype=float)
    sig0 = np.array([float(ladder_state["scales"][S]["sigma"][t]) for S in S_arr], dtype=float)
    g0 = np.array(
        [(float(ladder_state["scales"][S]["z"][t]) - float(ladder_state["scales"][S]["z"][t - d])) / float(d)
         for S, d in zip(S_arr, d_arr)],
        dtype=float,
    )

    Z_lin = np.vstack([z0[j] + g0[j] * taus for j in range(n_k)])
    g_top_n = (g0[-1] * float(S_arr[-1])) / max(sig0[-1], 1e-8)
    c_top = np.interp(taus, kernels["top_grid_taus"], kernels["top_coefs"])
    Z_top_anchor = z0[-1] + c_top * g_top_n * sig0[-1]
    Z_top_anchor[0] = z0[-1]

    st_arr = np.zeros(n_k - 1, dtype=np.int8)
    os_arr = np.zeros(n_k - 1, dtype=np.int8)
    p_arr = np.full(n_k - 1, 0.5, dtype=float)
    D_hold = np.zeros((n_k - 1, H + 1), dtype=float)
    D_trans = np.zeros((n_k - 1, H + 1), dtype=float)
    D_exp = np.zeros((n_k - 1, H + 1), dtype=float)
    O_hold = np.zeros((n_k, H + 1), dtype=float)
    O_trans = np.zeros((n_k, H + 1), dtype=float)
    O_exp = np.zeros((n_k, H + 1), dtype=float)
    O_hold[-1, :] = Z_top_anchor
    O_trans[-1, :] = Z_top_anchor
    O_exp[-1, :] = Z_top_anchor

    for j in range(n_k - 1):
        k = ks[j]
        S_k, S_p1, d_k = S_arr[j], S_arr[j + 1], d_arr[j]
        zk = ladder_state["scales"][S_k]["z"]
        zp = ladder_state["scales"][S_p1]["z"]
        zm = ladder_state["scales"][ladder[k - 1]]["z"]
        d0 = float(zk[t] - zp[t])
        v0 = (d0 - float(zk[t - d_k] - zp[t - d_k])) / float(d_k)
        s_k = max(sig0[j], 1e-8)
        d0_n = d0 / s_k
        v0_n = (v0 * float(S_k)) / s_k
        g0_n = (g0[j] * float(S_k)) / s_k
        d_ch_n = float(zm[t] - zk[t]) / s_k

        st = int(pair_ladder[k]["state_id"][t])
        st_use = st if 0 <= st < 6 else 5
        st_arr[j] = st
        os_arr[j] = int(pair_ladder[k]["order_sign"][t])
        pt = 0.5 if (p_trans_by_k is None or k not in p_trans_by_k) else float(np.clip(p_trans_by_k[k], 0.0, 1.0))
        p_arr[j] = pt

        D_hold[j, :] = _interp_kernel_4f(u_grid, sk_cal[st_use]["hold"], d0_n, v0_n, g0_n, d_ch_n, S_k, s_k, H, d0)
        D_trans[j, :] = _interp_kernel_4f(u_grid, sk_cal[st_use]["trans"], d0_n, v0_n, g0_n, d_ch_n, S_k, s_k, H, d0)
        D_exp[j, :] = (1.0 - pt) * D_hold[j, :] + pt * D_trans[j, :]

        O_hold[j, :] = z0[j] + _interp_kernel_4f(u_grid, ok_cal[st_use]["hold"], d0_n, v0_n, g0_n, d_ch_n, S_k, s_k, H, 0.0)
        O_trans[j, :] = z0[j] + _interp_kernel_4f(u_grid, ok_cal[st_use]["trans"], d0_n, v0_n, g0_n, d_ch_n, S_k, s_k, H, 0.0)
        O_exp[j, :] = (1.0 - pt) * O_hold[j, :] + pt * O_trans[j, :]

    hist_lags, alphas, z_tails = [], [], []
    for j in range(n_k - 1):
        lag_k, _, _ = zlema_params(S_arr[j])
        lag_p, alp_p, _ = zlema_params(S_arr[j + 1])
        lr = max(1, lag_p - lag_k)
        hist_lags.append(lr)
        alphas.append(alp_p)
        z_tails.append(ladder_state["scales"][S_arr[j]]["z"][t - lr : t + 1].astype(float))

    def _run_tridiag(Own_mat: np.ndarray, Delta_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Z_c = Own_mat.copy()
        Z_m1 = Z_c.copy()
        for _ in range(int(n_iters)):
            Z_prev = Z_c.copy()
            Z_new = Z_c.copy()
            Z_bu = np.zeros((n_k, H + 1), dtype=float)
            for j in range(0, n_k - 1):
                lr = hist_lags[j]
                alp = alphas[j]
                om = 1.0 - alp
                z_ext = np.concatenate([z_tails[j][:-1], Z_new[j, :]])
                idx_n = np.arange(lr + 1, lr + H + 1)
                z_in = 2.0 * z_ext[idx_n] - z_ext[idx_n - lr]
                z_pf = np.empty(H + 1, dtype=float)
                z_pf[0] = z0[j + 1]
                pv = z0[j + 1]
                for ti in range(H):
                    pv = alp * z_in[ti] + om * pv
                    z_pf[ti + 1] = pv
                Z_bu[j + 1, :] = z_pf
                if j + 1 < n_k - 1:
                    Z_new[j + 1, :] = 0.45 * Own_mat[j + 1, :] + 0.35 * z_pf + 0.20 * (Z_new[j + 2, :] + Delta_mat[j + 1, :])
                else:
                    Z_new[j + 1, :] = 0.65 * Own_mat[j + 1, :] + 0.35 * z_pf
            for j in range(n_k - 2, -1, -1):
                z_td_j = Z_new[j + 1, :] + Delta_mat[j, :]
                if j > 0:
                    Z_new[j, :] = 0.45 * Own_mat[j, :] + 0.35 * Z_bu[j, :] + 0.20 * z_td_j
                else:
                    Z_new[j, :] = 0.72 * Own_mat[j, :] + 0.28 * z_td_j
            Z_c = (1.0 - float(relax_lambda)) * Z_prev + float(relax_lambda) * Z_new
            Z_c[:, 0] = z0
        return Z_c, Z_m1

    Z_hold, _ = _run_tridiag(O_hold, D_hold)
    Z_trans, _ = _run_tridiag(O_trans, D_trans)
    Z_exp, Z_exp_m1 = _run_tridiag(O_exp, D_exp)

    bimodal_spread = np.abs(Z_hold - Z_trans) / np.maximum(sig0[:, None], 1e-8)

    # Plan 3: Dynamic moving-wall crossing, turning-point & predicted excursion (all strictly EVEN!)
    dyn_cross_tau = np.full(n_k - 1, -1, dtype=np.int32)
    dyn_turn_tau = np.zeros(n_k - 1, dtype=np.int32)
    dyn_reach_exp = np.zeros(n_k - 1, dtype=float)
    dyn_parent_room = np.zeros(n_k - 1, dtype=float)
    eps = 1e-11
    for j in range(n_k - 1):
        os_j = int(os_arr[j])
        s_k = max(sig0[j], 1e-8)
        if os_j == 0:
            continue
        gap_f = float(os_j) * (Z_exp[j, 1:] - Z_exp[j + 1, 1:]) / s_k
        crs = np.flatnonzero(gap_f <= -eps)
        if len(crs) > 0:
            dyn_cross_tau[j] = int(crs[0]) + 1
        dyn_parent_room[j] = float(np.min(gap_f))

        exc_f = float(os_j) * (Z_exp[j, :] - z0[j]) / s_k
        bi = int(np.argmax(exc_f))
        dyn_turn_tau[j] = bi
        dyn_reach_exp[j] = float(exc_f[bi])

    return {
        "ks": ks,
        "scales": S_arr,
        "states": st_arr,
        "order_signs": os_arr,
        "p_trans": p_arr,
        "Z_lin": Z_lin,
        "Z_exp_m1": Z_exp_m1,
        "Z_hold": Z_hold,
        "Z_trans": Z_trans,
        "Z_exp": Z_exp,
        "bimodal_spread": bimodal_spread,
        "dyn_wall_cross_tau": dyn_cross_tau,
        "dyn_turn_tau": dyn_turn_tau,
        "dyn_reach_exp": dyn_reach_exp,
        "dyn_parent_room": dyn_parent_room,
    }


def compute_rw_price_filter_zlema(
    lc: Sequence[float] | np.ndarray,
    z_arr: Sequence[float] | np.ndarray,
    t_idx: int,
    period: int,
    horizon_max: int,
) -> np.ndarray:
    """Exact conditional expectation `E[Z_k(t + tau) | F_t]` under a zero-drift log-price martingale.

    Feeds `P(t + 1 .. t + horizon_max) == P(t)` through the exact ZLEMA recurrence while using
    real historical prices `lc[t + tau - lag]` for `tau <= lag`. Captures 100% of deterministic
    IIR + lag-echo filter inertia with zero future information (`0.0` causality, exact log-dual
    reflection `D(Z^{RW-Price}) = 2 * lp0 - Z^{RW-Price}`).
    """
    lc_arr = np.asarray(lc, dtype=float)
    z_vec = np.asarray(z_arr, dtype=float)
    t = int(t_idx)
    H = int(horizon_max)
    lag, alpha, _ = zlema_params(period)
    om = 1.0 - alpha
    p_now = float(lc_arr[t])
    out = np.empty(H + 1, dtype=float)
    z_cur = float(z_vec[t])
    out[0] = z_cur
    for tau in range(1, H + 1):
        idx_lag = t + tau - lag
        p_lag = float(lc_arr[idx_lag]) if idx_lag <= t else p_now
        z_cur = alpha * (2.0 * p_now - p_lag) + om * z_cur
        out[tau] = z_cur
    return out


def zlema_innovation_response(dp_path: Sequence[float] | np.ndarray, period: int) -> np.ndarray:
    """Exact linear ZLEMA operator response `L_k[dp]` to future price innovation `dp[1..H]` (`dp[<=0]=0`).

    Satisfies exact decomposition to machine precision (`< 1e-13`):
        `Z_k(P + dp) == compute_rw_price_filter_zlema(P) + zlema_innovation_response(dp)`
    """
    dp = np.asarray(dp_path, dtype=float)
    H = len(dp) - 1
    lag, alpha, _ = zlema_params(period)
    om = 1.0 - alpha
    out = np.zeros(H + 1, dtype=float)
    z_cur = 0.0
    for tau in range(1, H + 1):
        p_now = float(dp[tau])
        p_lag = float(dp[tau - lag]) if tau > lag else 0.0
        z_cur = alpha * (2.0 * p_now - p_lag) + om * z_cur
        out[tau] = z_cur
    return out


def compute_rw_price_deterministic_ladder(
    ladder_state: Mapping[str, Any],
    pair_ladder: Mapping[int, Mapping[str, np.ndarray]],
    solve_ks: Sequence[int],
    t_idx: int,
    *,
    horizon_max: int = 144,
    room_horizon_frac: float = 0.5,
) -> dict[str, Any]:
    """Compute exact zero-skill `RW_Price_Filter` ladder & deterministic parent-wall clearance.

    Returns:
      - `Z_rwp`: `[len(solve_ks), horizon_max + 1]` exact martingale-filtered ZLEMA trajectories
      - `rw_parent_room`: strictly EVEN minimum clearance `order_sign_k * (Z_rwp[j] - Z_rwp[j+1]) / sigma_k`
        over `tau = 1..min(horizon_max, round(room_horizon_frac * S_k))`
      - `rw_wall_cross_tau`: strictly EVEN earliest bar `tau >= 1` where `Z_rwp[j]` crosses `Z_rwp[j+1]` (`-1` if none)
    """
    ladder = tuple(int(s) for s in ladder_state["ladder"])
    ks = tuple(int(k) for k in solve_ks)
    lc = np.asarray(ladder_state["lc"], dtype=float)
    t = int(t_idx)
    H = int(horizon_max)
    n_k = len(ks)
    S_arr = [ladder[k] for k in ks]

    Z_rwp = np.vstack([
        compute_rw_price_filter_zlema(lc, ladder_state["scales"][S]["z"], t, S, H)
        for S in S_arr
    ])

    rw_parent_room = np.zeros(n_k - 1, dtype=float)
    rw_wall_cross_tau = np.full(n_k - 1, -1, dtype=np.int32)
    eps = 1e-11
    for j in range(n_k - 1):
        k = ks[j]
        S_k = S_arr[j]
        os_j = int(pair_ladder[k]["order_sign"][t])
        sig_k = float(ladder_state["scales"][S_k]["sigma"][t])
        if os_j == 0 or not (np.isfinite(sig_k) and sig_k > 1e-8):
            rw_parent_room[j] = float("nan")
            continue
        h_r = min(H, max(4, int(round(float(room_horizon_frac) * float(S_k)))))
        gap_f = float(os_j) * (Z_rwp[j, 1 : h_r + 1] - Z_rwp[j + 1, 1 : h_r + 1]) / sig_k
        rw_parent_room[j] = float(np.min(gap_f))
        crs = np.flatnonzero(gap_f <= -eps)
        if len(crs) > 0:
            rw_wall_cross_tau[j] = int(crs[0]) + 1

    return {
        "ks": ks,
        "scales": S_arr,
        "Z_rwp": Z_rwp,
        "rw_parent_room": rw_parent_room,
        "rw_wall_cross_tau": rw_wall_cross_tau,
    }


def reconcile_zlema_mint_latent_price(
    ladder_state: Mapping[str, Any],
    solve_ks: Sequence[int],
    t_idx: int,
    base_innov_by_k_h: Mapping[tuple[int, int], float],
    precision_by_k_h: Mapping[tuple[int, int], float] | None = None,
    *,
    horizon_max: int = 144,
    ridge_lambda: float = 15.0,
) -> dict[str, Any]:
    """Precision-weighted MinT reconciliation onto a common latent future price path.

    Projects multi-scale normalized innovation forecasts `base_innov_by_k_h[(k, h)]` (in `sigma_k`
    units relative to `RW_Price_Filter`) onto a smooth 3-mode latent future log-price basis
    `Delta_P(tau) = sum_r c_r * phi_r(tau)` and reconstructs ALL scales simultaneously via exact
    ZLEMA operators:
        `Z_reconciled[j, tau] = Z_rwp[j, tau] + L_{S_j}[Delta_P](tau)`

    Guarantees:
      - Exact cross-scale algebraic filter consistency (`< 1e-13` violation across all scales)
      - Strict causality (`0.0`) and exact log-dual reflection (`< 1e-12`) when inputs are ODD.
    """
    ladder = tuple(int(s) for s in ladder_state["ladder"])
    ks = tuple(int(k) for k in solve_ks)
    lc = np.asarray(ladder_state["lc"], dtype=float)
    t = int(t_idx)
    H = int(horizon_max)
    taus = np.arange(0, H + 1, dtype=float)

    phi = np.vstack([
        1.0 - np.exp(-taus / 12.0),
        1.0 - np.exp(-taus / 48.0),
        taus / max(float(H), 1.0),
    ])  # [3, H+1]
    R = phi.shape[0]
    psi_by_k = {
        k: np.vstack([zlema_innovation_response(phi[r], ladder[k]) for r in range(R)])
        for k in ks
    }

    A_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    w_rows: list[float] = []
    for (k, h), y_hat in base_innov_by_k_h.items():
        if k not in psi_by_k or h < 1 or h > H or not np.isfinite(y_hat):
            continue
        sig_k = float(ladder_state["scales"][ladder[k]]["sigma"][t])
        if not (np.isfinite(sig_k) and sig_k > 1e-8):
            continue
        w_kh = 1.0 if (precision_by_k_h is None or (k, h) not in precision_by_k_h) else float(precision_by_k_h[(k, h)])
        A_rows.append(psi_by_k[k][:, int(h)] / sig_k)
        y_rows.append(float(y_hat))
        w_rows.append(max(w_kh, 1e-6))

    if len(A_rows) >= R:
        A = np.asarray(A_rows, dtype=float)
        yv = np.asarray(y_rows, dtype=float)
        wv = np.asarray(w_rows, dtype=float)
        AW = A * wv[:, None]
        c_star = np.linalg.solve(AW.T @ A + float(ridge_lambda) * np.eye(R, dtype=float), AW.T @ yv)
    else:
        c_star = np.zeros(R, dtype=float)

    dp_path = c_star @ phi
    Z_rwp = np.vstack([
        compute_rw_price_filter_zlema(lc, ladder_state["scales"][ladder[k]]["z"], t, ladder[k], H)
        for k in ks
    ])
    Z_innov = np.vstack([c_star @ psi_by_k[k] for k in ks])
    Z_reconciled = Z_rwp + Z_innov

    return {
        "ks": ks,
        "latent_price_coefs": c_star,
        "latent_dp_path": dp_path,
        "Z_rwp": Z_rwp,
        "Z_innov": Z_innov,
        "Z_reconciled": Z_reconciled,
    }


__all__ = [
    "ZLEMA_SR_LADDER",
    "ZLEMA_ULTRA_LADDER",
    "ZLEMA_FOCAL_KS",
    "TOUCH_SUBTYPES",
    "HANDOFF_ARCHETYPES",
    "PAIR_STATES",
    "PRICE_POSITIONS",
    "ZLEMA_KERNEL_U_GRID",
    "zlema_params",
    "compute_zlema_log",
    "compute_zlema_sr_ladder",
    "detect_zlema_sr_touches",
    "compute_causal_active_sr_scale",
    "analyze_zlema_handoffs",
    "compute_zlema_pair_geometry",
    "compute_zlema_pair_ladder",
    "compute_zlema_cascade_state",
    "compute_conditional_transfer_entropy",
    "compute_zlema_projected_reach_field",
    "fit_zlema_2branch_kernels_causal",
    "solve_zlema_2branch_tridiagonal",
    "compute_rw_price_filter_zlema",
    "zlema_innovation_response",
    "compute_rw_price_deterministic_ladder",
    "reconcile_zlema_mint_latent_price",
]
