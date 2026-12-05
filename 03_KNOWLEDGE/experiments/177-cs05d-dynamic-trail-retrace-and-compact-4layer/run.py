"""Self-contained CS-05D (#177) dynamic trail-retrace & compact 4-layer primitives."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize


def simulate_trail_retrace_1m(
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    lo_1m: np.ndarray,
    l_rev: float,
    atr_4h: float,
    d_val: int,
    delta_conf: float,
    d_trail: float,
    i0: int,
    i_brk_lim: int,
    max_ret_bars: int,
) -> dict[str, Any]:
    """Strictly causal 1M confirm-break + dynamic trailing retrace simulation.

    Parameters
    ----------
    lh_1m, ll_1m, lo_1m : np.ndarray
        Log high, low, open arrays on 1M tape.
    l_rev : float
        Log reversal candidate level from completed 4H bar.
    atr_4h : float
        Log ATR on 4H bar.
    d_val : int
        Direction (+1 bullish break above L_rev, -1 bearish break below L_rev).
    delta_conf : float
        Confirmation penetration distance in 4H ATR units.
    d_trail : float
        Dynamic trail pullback width from extreme in 4H ATR units.
    i0, i_brk_lim : int
        Inclusive start and exclusive end 1M indices for confirmation scan.
    max_ret_bars : int
        Maximum 1M bars after confirmation to wait for retrace touch.
    """
    n1 = len(lh_1m)
    if d_val not in (1, -1):
        raise ValueError("d_val must be +1 or -1")
    if i0 < 0 or i_brk_lim <= i0 or i0 >= n1:
        return {"broken": False, "filled": False}

    i_end_scan = min(i_brk_lim, n1)
    if d_val == 1:
        brk_lvl = l_rev + delta_conf * atr_4h
        hit_b = lh_1m[i0:i_end_scan] >= (brk_lvl - 1e-12)
    else:
        brk_lvl = l_rev - delta_conf * atr_4h
        hit_b = ll_1m[i0:i_end_scan] <= (brk_lvl + 1e-12)

    if not np.any(hit_b):
        return {"broken": False, "filled": False}

    j_brk = i0 + int(np.argmax(hit_b))
    px_imm = float(max(lo_1m[j_brk], brk_lvl) if d_val == 1 else min(lo_1m[j_brk], brk_lvl))

    u_start = j_brk + 1
    u_lim = min(u_start + max_ret_bars, n1)
    if u_lim <= u_start:
        return {
            "broken": True,
            "j_brk": j_brk,
            "px_imm": px_imm,
            "filled": False,
            "unpinned": False,
        }

    if d_val == 1:
        c_ext = np.maximum.accumulate(lh_1m[j_brk : u_lim - 1])
        l_ents = np.maximum(l_rev, c_ext - d_trail * atr_4h)
        touches = ll_1m[u_start:u_lim] <= (l_ents + 1e-12)
    else:
        c_ext = np.minimum.accumulate(ll_1m[j_brk : u_lim - 1])
        l_ents = np.minimum(l_rev, c_ext + d_trail * atr_4h)
        touches = lh_1m[u_start:u_lim] >= (l_ents - 1e-12)

    if not np.any(touches):
        return {
            "broken": True,
            "j_brk": j_brk,
            "px_imm": px_imm,
            "filled": False,
            "unpinned": False,
        }

    off = int(np.argmax(touches))
    u_fill = u_start + off
    l_touch = float(l_ents[off])
    px_fill = float(min(lo_1m[u_fill], l_touch) if d_val == 1 else max(lo_1m[u_fill], l_touch))
    unpinned = bool(float(d_val) * (l_touch - l_rev) > 1e-6 * atr_4h)
    entry_improv = float((px_imm - px_fill) * float(d_val) / max(atr_4h, 1e-8))
    trail_lift = float(float(d_val) * (l_touch - l_rev) / max(atr_4h, 1e-8))

    return {
        "broken": True,
        "j_brk": j_brk,
        "px_imm": px_imm,
        "filled": True,
        "u_fill": u_fill,
        "l_touch": l_touch,
        "px_fill": px_fill,
        "unpinned": unpinned,
        "entry_improv": entry_improv,
        "trail_lift_atr": trail_lift,
    }


def build_compact_4layer_matrix(
    x_m1: np.ndarray,
    x_h4: np.ndarray,
    h1_vol_z: np.ndarray,
    h1_blend_dir: np.ndarray | None = None,
) -> np.ndarray:
    """Assemble 19f (+h1_vol_z) or 20f (+h1_vol_z + h1_blend55_dir) compact 4-layer matrix."""
    vz_col = np.asarray(h1_vol_z, dtype=float).reshape(-1, 1)
    cols = [np.asarray(x_m1, dtype=float), np.asarray(x_h4, dtype=float), vz_col]
    if h1_blend_dir is not None:
        cols.append(np.asarray(h1_blend_dir, dtype=float).reshape(-1, 1))
    return np.hstack(cols)


def fit_predict_logreg_even_with_w(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    l2: float = 15.0,
    max_iter: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """L2-regularized logistic regression on standardized features."""
    x_tr_a = np.asarray(x_tr, dtype=float)
    y_tr_a = np.asarray(y_tr, dtype=float)
    x_te_a = np.asarray(x_te, dtype=float)

    mu = np.mean(x_tr_a, axis=0)
    sd = np.where(np.std(x_tr_a, axis=0) > 1e-12, np.std(x_tr_a, axis=0), 1.0)
    x_tr_s = (x_tr_a - mu) / sd
    x_te_s = (x_te_a - mu) / sd
    p = x_tr_s.shape[1]

    def _loss_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:-1]
        b = theta[-1]
        logits = np.clip(x_tr_s @ w + b, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        nll = -np.mean(y_tr_a * np.log(probs + 1e-15) + (1.0 - y_tr_a) * np.log(1.0 - probs + 1e-15))
        loss = float(nll + 0.5 * (l2 / len(y_tr_a)) * np.dot(w, w))
        diff = (probs - y_tr_a) / len(y_tr_a)
        grad_w = x_tr_s.T @ diff + (l2 / len(y_tr_a)) * w
        grad_b = float(np.sum(diff))
        return loss, np.concatenate([grad_w, [grad_b]])

    res = minimize(
        _loss_grad,
        np.zeros(p + 1, dtype=float),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iter},
    )
    w_opt = res.x[:-1]
    b_opt = float(res.x[-1])
    te_logits = np.clip(x_te_s @ w_opt + b_opt, -30.0, 30.0)
    te_probs = 1.0 / (1.0 + np.exp(-te_logits))
    return te_probs, w_opt


def verify_archived_metrics(metrics_path: Path | None = None) -> dict[str, Any]:
    """Load CS-05D metrics.json and assert Holdout seal + hard invariants."""
    path = metrics_path or Path(__file__).with_name("metrics.json")
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["issue"] == 177
    assert data["experiment_id"] == "CS-05D"
    assert data["holdout_sealed_after"] == "2026-04-01"

    inv = data["invariants"]
    assert inv["part1_grid_event_mismatch"] == 0
    assert inv["part2_19f_event_mismatch"] == 0
    assert inv["part1_grid_fill_sym_max_err"] < 1e-10
    assert inv["part2_19f_prob_sym_max_err"] < 1e-10
    assert inv["causality_shock_max_diff"] == 0.0

    return {
        "status": "OK",
        "issue": data["issue"],
        "holdout_sealed_after": data["holdout_sealed_after"],
        "invariants": inv,
    }


if __name__ == "__main__":
    print(json.dumps(verify_archived_metrics(), indent=2))
