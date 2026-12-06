"""Self-contained CS-07 (#184) post-squeeze floor-tap & ultra-long SMA drop-out cliff primitives."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.mtf_bb_field import calc_log_atr, compute_mtf_bb_field_tensor

ULTRA_WINDOWS: tuple[int, ...] = (144, 233, 377, 610, 987)


def compute_ultralong_dropout_cliff(
    log_close: np.ndarray,
    atr20: np.ndarray,
    windows: tuple[int, ...] = ULTRA_WINDOWS,
) -> dict[int, dict[str, np.ndarray]]:
    """Compute strictly causal, exact dual-odd SMA drop-out cliff arrays across ultra-long windows.

    Under dual log-inversion ``P -> p0^2 / P``, every signed drop-out cliff and margin
    ratio flips sign exactly (`odd`), using `sub_w < w_n` so ``t - w_n + sub_w < t``.
    """
    lc = np.asarray(log_close, dtype=float)
    atr = np.asarray(atr20, dtype=float)
    n = lc.shape[0]
    out: dict[int, dict[str, Any]] = {}
    s_lc = pd.Series(lc)

    for w_n in windows:
        sub_w = max(w_n // 12, 12)
        if sub_w >= w_n:
            raise ValueError(f"sub_w={sub_w} must be strictly less than window={w_n}")
        scale = np.sqrt(float(sub_w)) * np.maximum(atr, 1e-8)

        post_cliff = np.full(n, np.nan, dtype=float)
        pre_cliff = np.full(n, np.nan, dtype=float)
        do_margin = np.full(n, np.nan, dtype=float)
        gap_past_atr = np.full(n, np.nan, dtype=float)
        gap_after_atr = np.full(n, np.nan, dtype=float)

        roll_mean_w = s_lc.rolling(sub_w, min_periods=sub_w).mean().to_numpy(dtype=float)

        for t in range(w_n + sub_w, n):
            if not np.isfinite(atr[t]):
                continue
            sc = float(scale[t])
            post_cliff[t] = (lc[t - w_n - sub_w] - lc[t - w_n]) / sc
            pre_cliff[t] = (lc[t - w_n] - lc[t - w_n + sub_w]) / sc
            do_margin[t] = (lc[t] - roll_mean_w[t - w_n + sub_w]) / sc
            gap_past_atr[t] = (lc[t] - lc[t - w_n - sub_w]) / sc
            gap_after_atr[t] = (lc[t] - lc[t - w_n + sub_w]) / sc

        out[w_n] = {
            "sub_w": sub_w,
            "post_cliff": post_cliff,
            "pre_cliff": pre_cliff,
            "do_margin": do_margin,
            "gap_past_atr": gap_past_atr,
            "gap_after_atr": gap_after_atr,
        }
    return out


def detect_squeeze_wave2_floor_taps(
    df_1h: pd.DataFrame,
    cooldown_h: int = 48,
    min_start_bar: int = 300,
) -> list[dict[str, Any]]:
    """Detect strictly causal, exact dual-symmetric S0->S1->S2->S3 episodes on 1H OHLC."""
    lh = np.log(df_1h["high"].to_numpy(dtype=float))
    ll = np.log(df_1h["low"].to_numpy(dtype=float))
    lc = np.log(df_1h["close"].to_numpy(dtype=float))
    n = len(lc)

    atr = calc_log_atr(lh, ll, lc, period=20)
    ten = compute_mtf_bb_field_tensor(df_1h, scales=(8, 13, 21, 34, 55, 89))

    mu8 = ten["scales"][8]["mid_log"]
    mu13 = ten["scales"][13]["mid_log"]
    sd13 = ten["scales"][13]["width_raw"] / 4.0
    mu21 = ten["scales"][21]["mid_log"]
    sd21 = ten["scales"][21]["width_raw"] / 4.0
    bb_pos13 = ten["scales"][13]["pos"]
    exp13 = ten["scales"][13]["exp_rate"]

    sq_mid = np.mean(
        np.column_stack([ten["scales"][34]["sq_pct"], ten["scales"][55]["sq_pct"], ten["scales"][89]["sq_pct"]]),
        axis=1,
    )
    sq_valid = np.isfinite(sq_mid)
    sq_md = pd.Series(np.where(sq_valid & (sq_mid < 0.35), 1.0, 0.0))
    sq_sust = (sq_md.rolling(12, min_periods=12).sum().to_numpy(dtype=float) >= 4.0) & (sq_mid < 0.30)
    sq_recent = pd.Series(sq_sust.astype(float)).rolling(24, min_periods=1).max().to_numpy(dtype=float) > 0.5

    episodes: list[dict[str, Any]] = []
    start_bar = max(min_start_bar, 25)
    for d_val in (1, -1):
        last_s1_t = -999
        last_s2_u = -999
        for t in range(start_bar, n - 4):
            if not sq_recent[t] or t - last_s1_t < 24:
                continue
            if not (np.isfinite(bb_pos13[t]) and np.isfinite(exp13[t]) and np.isfinite(atr[t]) and atr[t] > 1e-8):
                continue
            mom6 = float(d_val) * float(lc[t] - lc[t - 6]) / (np.sqrt(6.0) * float(atr[t]))
            if float(d_val) * float(bb_pos13[t]) < 1.0 - 1e-12 or float(exp13[t]) <= 1e-12 or mom6 < 0.75 - 1e-12:
                continue

            last_s1_t = t
            l_sq_floor = float(np.min(ll[t - 24 : t + 1]) if d_val == 1 else np.max(lh[t - 24 : t + 1]))
            u_end = min(t + 72, n - 1)
            s1_peak = float(np.max(lh[t : t + 4]) if d_val == 1 else np.min(ll[t : t + 4]))
            u_tap = -1
            for u in range(t + 4, u_end + 1):
                if not (np.isfinite(mu21[u]) and np.isfinite(sd21[u]) and np.isfinite(mu13[u]) and np.isfinite(sd13[u])):
                    continue
                if d_val == 1:
                    hit_bb = (ll[u] <= mu21[u] - 1.8 * sd21[u] + 1e-12) or (ll[u] <= mu13[u] - 2.0 * sd13[u] + 1e-12)
                    is_pb = lc[u] < s1_peak - 1e-12
                    s1_peak = max(s1_peak, float(lh[u]))
                else:
                    hit_bb = (lh[u] >= mu21[u] + 1.8 * sd21[u] - 1e-12) or (lh[u] >= mu13[u] + 2.0 * sd13[u] - 1e-12)
                    is_pb = lc[u] > s1_peak + 1e-12
                    s1_peak = min(s1_peak, float(ll[u]))
                if hit_bb and is_pb:
                    u_tap = u
                    break

            if u_tap < 0 or (u_tap - last_s2_u < cooldown_h):
                continue
            last_s2_u = u_tap

            v_reig = -1
            for v in range(u_tap + 1, min(u_tap + 25, n)):
                if float(d_val) * float(lc[v] - lc[v - 1]) > 1e-12 and float(d_val) * float(lc[v] - mu8[v]) > 1e-12:
                    v_reig = v
                    break

            above_floor_atr = float(d_val) * float(lc[u_tap] - l_sq_floor) / max(float(atr[u_tap]), 1e-8)
            episodes.append({
                "dir": d_val,
                "t_s1": t,
                "u_tap": u_tap,
                "v_reig": v_reig,
                "above_sq_floor_atr": above_floor_atr,
            })

    episodes.sort(key=lambda r: (r["u_tap"], r["dir"]))
    return episodes


def verify_archived_metrics(metrics_path: Path | None = None) -> dict[str, Any]:
    """Load CS-07 metrics.json and assert Holdout seal + hard invariants."""
    path = metrics_path or Path(__file__).with_name("metrics.json")
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["issue"] == 184
    assert data["experiment_id"] == "CS-07"
    assert data["holdout_sealed_after"] == "2026-04-01"

    inv = data["invariants"]
    assert inv["s1_mirror_mismatch"] == 0
    assert inv["s2_mirror_mismatch"] == 0
    assert inv["factor_dual_sym_max_err"] < 1e-10
    assert inv["causality_shock_max_diff"] == 0.0

    return {
        "status": "OK",
        "issue": data["issue"],
        "holdout_sealed_after": data["holdout_sealed_after"],
        "invariants": inv,
    }


if __name__ == "__main__":
    print(json.dumps(verify_archived_metrics(), indent=2))
