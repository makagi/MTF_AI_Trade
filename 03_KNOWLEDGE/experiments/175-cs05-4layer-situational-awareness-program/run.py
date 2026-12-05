"""Self-contained CS-05 (#175) 4-Layer Situational Awareness primitives and metrics verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def build_har_rv_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly causal, log-dual-even HAR-RV features from OHLC data.

    Under log-dual price inversion ``P -> p0^2 / P``, log-returns negate while
    squared log-returns, log high-low ranges, and true ranges remain strictly even.
    """
    log_o = np.log(df["open"].to_numpy(dtype=float))
    log_h = np.log(df["high"].to_numpy(dtype=float))
    log_l = np.log(df["low"].to_numpy(dtype=float))
    log_c = np.log(df["close"].to_numpy(dtype=float))

    prev_c = np.concatenate([[np.nan], log_c[:-1]])
    ret_1 = pd.Series(log_c - prev_c, index=df.index)
    sq_ret = ret_1 * ret_1

    hl_span = pd.Series(log_h - log_l, index=df.index)
    tr_log = pd.Series(
        np.maximum(log_h - log_l, np.maximum(np.abs(log_h - prev_c), np.abs(log_l - prev_c))),
        index=df.index,
    )

    rv_1 = np.sqrt(sq_ret)
    rv_5 = np.sqrt(sq_ret.rolling(5, min_periods=5).mean())
    rv_21 = np.sqrt(sq_ret.rolling(21, min_periods=21).mean())
    parkinson_5 = np.sqrt((hl_span * hl_span / (4.0 * np.log(2.0))).rolling(5, min_periods=5).mean())
    atr_log_14 = tr_log.rolling(14, min_periods=14).mean()

    return pd.DataFrame(
        {
            "rv_1": rv_1,
            "rv_5": rv_5,
            "rv_21": rv_21,
            "parkinson_5": parkinson_5,
            "atr_log_14": atr_log_14,
        },
        index=df.index,
    )


def compute_dropout_level(log_close: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute causal SMA dropout level L_dropout[t] and signed odd distance d_dropout[t].

    For bar index ``t >= window - 1``, the element dropping out of an ``N=window`` SMA
    on the next bar transition is ``log_close[t - window + 1]``. Both arrays remain
    strictly causal and ``d_dropout`` flips sign exactly under log-dual inversion.
    """
    if window < 2:
        raise ValueError("window must be >= 2")
    lc = np.asarray(log_close, dtype=float)
    n = lc.shape[0]
    l_drop = np.full(n, np.nan, dtype=float)
    d_drop = np.full(n, np.nan, dtype=float)
    if n >= window:
        l_drop[window - 1 :] = lc[: n - window + 1]
        d_drop[window - 1 :] = lc[window - 1 :] - l_drop[window - 1 :]
    return l_drop, d_drop


def fit_predict_even_ridge(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    lam: float = 10.0,
) -> np.ndarray:
    """Standardized Ridge regression with intercept for rotation/even features."""
    x_tr_a = np.asarray(x_tr, dtype=float)
    y_tr_a = np.asarray(y_tr, dtype=float)
    x_te_a = np.asarray(x_te, dtype=float)

    mu_x = np.mean(x_tr_a, axis=0)
    sd_x = np.where(np.std(x_tr_a, axis=0) > 1e-12, np.std(x_tr_a, axis=0), 1.0)
    mu_y = float(np.mean(y_tr_a))

    x_tr_s = (x_tr_a - mu_x) / sd_x
    x_te_s = (x_te_a - mu_x) / sd_x
    yc = y_tr_a - mu_y

    p = x_tr_s.shape[1]
    gram = x_tr_s.T @ x_tr_s + lam * np.eye(p)
    w = np.linalg.solve(gram, x_tr_s.T @ yc)
    return mu_y + x_te_s @ w


def fit_predict_odd_ridge(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    lam: float = 10.0,
) -> np.ndarray:
    """Zero-intercept RMS-scaled Ridge regression preserving exact odd log-dual symmetry."""
    x_tr_a = np.asarray(x_tr, dtype=float)
    y_tr_a = np.asarray(y_tr, dtype=float)
    x_te_a = np.asarray(x_te, dtype=float)

    rms = np.sqrt(np.mean(x_tr_a * x_tr_a, axis=0))
    rms = np.where(rms > 1e-12, rms, 1.0)
    x_tr_s = x_tr_a / rms
    x_te_s = x_te_a / rms

    p = x_tr_s.shape[1]
    gram = x_tr_s.T @ x_tr_s + lam * np.eye(p)
    w = np.linalg.solve(gram, x_tr_s.T @ y_tr_a)
    return x_te_s @ w


def fit_predict_vol_inter_odd_ridge(
    x_odd_tr: np.ndarray,
    vol_z_tr: np.ndarray,
    y_tr: np.ndarray,
    x_odd_te: np.ndarray,
    vol_z_te: np.ndarray,
    lam: float = 10.0,
) -> np.ndarray:
    """Odd-symmetric Ridge with even volatility interaction [X_odd, X_odd * vol_z]."""
    x_tr_a = np.asarray(x_odd_tr, dtype=float)
    vz_tr_a = np.asarray(vol_z_tr, dtype=float).reshape(-1, 1)
    x_te_a = np.asarray(x_odd_te, dtype=float)
    vz_te_a = np.asarray(vol_z_te, dtype=float).reshape(-1, 1)

    x_tr_aug = np.hstack([x_tr_a, x_tr_a * vz_tr_a])
    x_te_aug = np.hstack([x_te_a, x_te_a * vz_te_a])
    return fit_predict_odd_ridge(x_tr_aug, y_tr, x_te_aug, lam=lam)


def fit_predict_logreg_even_with_w(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    l2: float = 10.0,
    max_iter: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """L2-regularized logistic regression on standardized even/context features."""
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
    """Load CS-05 consolidated metrics.json and assert seal + hard invariants."""
    path = metrics_path or Path(__file__).with_name("metrics.json")
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["issue"] == 175
    assert data["experiment_id"] == "CS-05"
    assert data["holdout_sealed_after"] == "2026-04-01"

    inv = data["invariants"]
    assert inv["cs05c_oos_causality_max_diff"] == 0.0
    assert inv["cs05t_causality_shock_max_diff"] == 0.0
    assert inv["cs05e_causality_shock_max_diff"] == 0.0
    assert inv["cs05c_m1_event_mirror_mismatch"] == 0
    assert inv["cs05e_m1_4layer_event_mismatch"] == 0
    assert inv["cs05c_part1_dual_sym_max_err"] < 1e-11
    assert inv["cs05c_m1_fill_mfe_sym_max_err"] < 1e-11
    assert inv["cs05c_m1_micro_prob_sym_max_err"] < 1e-11
    assert inv["cs05e_volinter_1h_sym_max_err"] < 1e-11
    assert inv["cs05e_volinter_4h_sym_max_err"] < 1e-11
    assert inv["cs05e_h1_ctx_sym_max_err"] < 1e-11
    assert inv["cs05e_unified_4layer_prob_sym_max_err"] < 1e-11

    return {
        "status": "OK",
        "issue": data["issue"],
        "holdout_sealed_after": data["holdout_sealed_after"],
        "invariants": inv,
    }


if __name__ == "__main__":
    summary = verify_archived_metrics()
    print(json.dumps(summary, indent=2))
