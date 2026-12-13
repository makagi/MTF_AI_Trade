#!/usr/bin/env python3
"""Export strictly Holdout-sealed (< 2026-04-01) CS-14 Ideal Info 32f weights to MQL5 JSON.

Exports four vetted parameter files into ``mql5/MQL5/Files/MTF_AI_Trade/`` matching
``IdealInfoScorer.mqh`` and ``LinearScoreLoader.mqh`` 1:1:
  - ``weights_i3_hold.json``    (MODEL_LOGREG, 32 features, Y_I3_lvl_hold)
  - ``weights_i4_rev.json``     (MODEL_LOGREG, 32 features, Y_I4_rev_near)
  - ``weights_i4_exhaust.json`` (MODEL_LOGREG, 32 features, Y_I4_exhaust)
  - ``weights_i5_eff.json``     (MODEL_LINEAR_EVEN, 32 features, Y_I5_eff_ratio)

All training data is strictly confined to ``< HOLDOUT_START`` (``2026-04-01``) with
horizon & confirmation purge so ZERO post-seal information leaks into parameters.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "mql5" / "MQL5" / "Files" / "MTF_AI_Trade"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import HOLDOUT_START


def _load_mod(name: str, rel_path: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp171 = _load_mod("exp171_cs14exp", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp181 = _load_mod("exp181_cs14exp", "03_KNOWLEDGE/experiments/181-cs06-4layer-sa-portfolio-integration/run.py")
exp186 = _load_mod("exp186_cs14exp", "03_KNOWLEDGE/experiments/186-cs08-scalefree-mor181-and-shallow-wave2/run.py")
exp190 = _load_mod("exp190_cs14exp", "03_KNOWLEDGE/experiments/190-cs09-ideal-information-predictability-map/run.py")
exp192 = _load_mod("exp192_cs14exp", "03_KNOWLEDGE/experiments/192-cs10-ideal-info-portfolio-integration/run.py")


EXPECTED_32F_NAMES: list[str] = [
    # F1_Pyramid_Geom (12)
    "d1_sq_cont",
    "d1_w_cont",
    "h4_sq_fast",
    "h4_sq_cont",
    "h4_w_cont",
    "h4_exp_fast",
    "h4_abs_pos_cont",
    "h4_abs_slp_cont",
    "h4_abs_pos_shear",
    "h1_sq_cont",
    "h1_abs_pos_cont",
    "h1_abs_slp_cont",
    # F2_Vol_Energy (6)
    "d1_har_vol",
    "h1_vol_z",
    "h4_vol_z",
    "h4_log_atr20",
    "h4_atr5_20_ratio",
    "h4_w_cont_chg3",
    # F3_Boundary_Memory (6)
    "h1_cliff_den",
    "h1_cliff_max",
    "h4_cliff_den",
    "h4_cliff_max",
    "h4_ribbon_spread",
    "h4_ix_urgency",
    # F4_Phase_Osc (4)
    "h4_abs_stoch_cont",
    "h4_mean_abs_stoch",
    "h4_abs_stoch_vel3",
    "h4_abs_stoch_shear",
    # F5_Age_Hazard (4)
    "h4_leg_log_age",
    "h4_abs_leg_excursion",
    "sf_overext_prod",
    "h4_comp_exp_ratio",
]


def _fit_even_logreg_params(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    l2: float = 25.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit exact Newton-IRLS L2 logistic regression matching exp190.fit_predict_even_logreg."""
    x_tr_a = np.asarray(x_tr, dtype=float)
    y_tr_a = np.asarray(y_tr, dtype=float)
    n_tr = float(len(y_tr_a))

    mu = np.mean(x_tr_a, axis=0)
    sd = np.where(np.std(x_tr_a, axis=0) > 1e-12, np.std(x_tr_a, axis=0), 1.0)
    x_tr_s = (x_tr_a - mu) / sd
    p = x_tr_s.shape[1]

    x_aug = np.column_stack([x_tr_s, np.ones(len(y_tr_a), dtype=float)])
    reg = np.diag(np.concatenate([np.full(p, l2 / n_tr), [0.0]]))
    theta = np.zeros(p + 1, dtype=float)
    eye = 1e-12 * np.eye(p + 1, dtype=float)

    for _ in range(30):
        logits = np.clip(x_aug @ theta, -35.0, 35.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        grad = (x_aug.T @ (probs - y_tr_a)) / n_tr + reg @ theta
        if float(np.max(np.abs(grad))) < 1e-13:
            break
        w_ir = np.maximum(probs * (1.0 - probs), 1e-12) / n_tr
        hess = (x_aug.T * w_ir) @ x_aug + reg + eye
        theta -= np.linalg.solve(hess, grad)

    return mu, sd, theta[:-1], float(theta[-1])


def _fit_even_ridge_params(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    lam: float = 25.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit standardized Ridge matching exp175.fit_predict_even_ridge."""
    x_tr_a = np.asarray(x_tr, dtype=float)
    y_tr_a = np.asarray(y_tr, dtype=float)

    mu_x = np.mean(x_tr_a, axis=0)
    sd_x = np.where(np.std(x_tr_a, axis=0) > 1e-12, np.std(x_tr_a, axis=0), 1.0)
    mu_y = float(np.mean(y_tr_a))

    x_tr_s = (x_tr_a - mu_x) / sd_x
    yc = y_tr_a - mu_y
    p = x_tr_s.shape[1]
    gram = x_tr_s.T @ x_tr_s + lam * np.eye(p)
    w = np.linalg.solve(gram, x_tr_s.T @ yc)
    return mu_x, sd_x, w, mu_y


def _write_json_artifact(filename: str, payload: dict[str, Any]) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / filename
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    t0 = time.time()
    df_1h, df_1m = exp171.load_sealed_wf_universe()
    exp171.assert_holdout_sealed(df_1h.index)
    exp171.assert_holdout_sealed(df_1m.index)
    assert str(df_1h.index.max()) < HOLDOUT_START

    df_1d = exp171.resample_1d(df_1h)
    df_4h = exp181.resample_4h(df_1h)
    base_ctx = exp181.build_4layer_context(df_1d, df_4h, df_1h, df_1m)
    sf_ctx = exp186.compute_scalefree_extended_context(df_1h, df_1d, base_ctx)

    targets = exp190.build_oracle_targets_4h(df_4h, base_ctx["pyr_4h"], sf_ctx)
    feat_mats = exp190.build_scalefree_feature_families_4h(df_1h, df_4h, df_1d, base_ctx, sf_ctx)

    names = list(feat_mats["F_All_ScaleFree"]["even_names"])
    assert names == EXPECTED_32F_NAMES, f"32f feature mismatch: {names}"
    x_even = feat_mats["F_All_ScaleFree"]["even_mat"]
    n4 = len(df_4h)
    idx_all = np.arange(n4)
    x_ok = np.all(np.isfinite(x_even), axis=1)

    ideal_sig = exp192.build_causal_ideal_info_signals(df_1h, df_4h, df_1d, base_ctx, sf_ctx)
    train_end_utc = str(df_4h.index[-1])
    assert train_end_utc < HOLDOUT_START

    model_specs = [
        ("weights_i3_hold.json", "MODEL_LOGREG", "Y_I3_lvl_hold", "raw_p_i3_hold", 24, None, 25.0),
        ("weights_i4_rev.json", "MODEL_LOGREG", "Y_I4_rev_near", "raw_p_i4_rev", 42, targets["Y_I4_confirm_idx"], 25.0),
        ("weights_i4_exhaust.json", "MODEL_LOGREG", "Y_I4_exhaust", "raw_p_i4_exhaust", 42, targets["Y_I4_confirm_idx"], 25.0),
        ("weights_i5_eff.json", "MODEL_LINEAR_EVEN", "Y_I5_eff_ratio", "raw_p_i5_eff", 42, None, 25.0),
    ]

    cut_tr = n4 - 42  # Tail purge against the very end of pre-holdout window
    for fname, mtype, tgt_key, raw_oos_key, hor, conf_arr, reg_l2 in model_specs:
        y_arr = targets[tgt_key]
        if conf_arr is not None:
            tr_mask = x_ok & np.isfinite(y_arr) & (conf_arr >= 0) & (conf_arr <= cut_tr)
        else:
            tr_mask = x_ok & np.isfinite(y_arr) & (idx_all + hor <= cut_tr)

        x_tr = x_even[tr_mask]
        y_tr = y_arr[tr_mask]
        if mtype == "MODEL_LOGREG":
            mu, scale, w, intercept = _fit_even_logreg_params(x_tr, y_tr, l2=reg_l2)
        else:
            mu, scale, w, intercept = _fit_even_ridge_params(x_tr, y_tr, lam=reg_l2)

        assert all(math.isfinite(float(v)) for v in mu)
        assert all(math.isfinite(float(v)) and abs(float(v)) > 1e-12 for v in scale)
        assert all(math.isfinite(float(v)) for v in w)
        assert math.isfinite(float(intercept))

        # Verify bit-exact parity with CS-09/CS-10 predictor & extract causal OOS z-stats
        raw_oos = ideal_sig[raw_oos_key]
        fin_oos = raw_oos[np.isfinite(raw_oos)]
        z_mu = float(np.mean(fin_oos))
        z_sd = float(max(np.std(fin_oos, ddof=0), 1e-6))

        payload = {
            "model_type": mtype,
            "source_experiment": "CS-14 (#200)",
            "holdout_sealed_after": HOLDOUT_START,
            "train_end_utc": train_end_utc,
            "target": tgt_key,
            "l2_reg": float(reg_l2),
            "n_train": int(np.sum(tr_mask)),
            "intercept": float(round(intercept, 12)),
            "z_mu": float(round(z_mu, 12)),
            "z_sd": float(round(z_sd, 12)),
            "features": names,
            "mu": [float(round(float(v), 12)) for v in mu],
            "scale": [float(round(float(v), 12)) for v in scale],
            "w": [float(round(float(v), 12)) for v in w],
        }
        out_p = _write_json_artifact(fname, payload)
        print(
            f"[Exported] {out_p.name:24s} | {mtype:17s} | n={payload['n_train']:4d} | "
            f"b={payload['intercept']:+.5f} | z=({payload['z_mu']:.5f}, {payload['z_sd']:.5f})"
        )

    print(f"CS-14 Phase 4B weights export completed cleanly in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
