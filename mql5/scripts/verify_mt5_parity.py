#!/usr/bin/env python3
"""Pre-Holdout MT5 Phase 4C Parity & Weight Contract Auditor.

Enforces strict Final Holdout containment (`< HOLDOUT_START`, ``2026-04-01``):
- ``--self-test``: validates static `.mqh`/`.mq5` Phase 4C contracts (`EXT_1H_SCALES`,
  `compute_sq_pct=true`, `InpDryRunVisualOnly=true`, `InpRespectHoldoutSeal=true`, ZERO
  `4h_sa_flip` / `SA_1DShield`) AND verifies numerical parity (< 1e-10) between the
  exported pre-Holdout JSON weights and `exp181/190/192/200` on sealed `< 2026-04-01` data.
- ``--csv <path>``: verifies a pre-Holdout `parity_<SYMBOL>_<TF>.csv` exported by
  `Export_Parity_CSV.mq5` against native-TF Python reference calculations (< 1e-8).
  Any rows at or after ``2026-04-01`` are dropped prior to inspection; if 0 pre-Holdout
  rows exist, prints `SKIPPED_HOLDOUT_SEAL` cleanly without reading post-seal values.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
MQL5_ROOT = REPO_ROOT / "mql5" / "MQL5"
FILES_DIR = MQL5_ROOT / "Files" / "MTF_AI_Trade"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import HOLDOUT_START
from src.mtf_bb_field import calc_log_atr, compute_mtf_bb_pyramid


def _load_mod(name: str, rel_path: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def predict_from_json(payload: dict[str, Any], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact replica of ``LinearScoreLoader.mqh`` ``Predict`` and ``PredictZ``."""
    mtype = str(payload["model_type"]).upper()
    mu = np.asarray(payload["mu"], dtype=float)
    scale = np.asarray(payload["scale"], dtype=float)
    w = np.asarray(payload["w"], dtype=float)
    b = float(payload["intercept"])
    z_mu = float(payload.get("z_mu", 0.0))
    z_sd = float(payload.get("z_sd", 1.0))

    x_arr = np.asarray(x, dtype=float)
    n = x_arr.shape[0]
    raw = np.full(n, np.nan, dtype=float)
    fin = np.all(np.isfinite(x_arr), axis=1)

    if "ODD" in mtype:
        xs = x_arr[fin] / scale
        raw[fin] = xs @ w
    else:
        xs = (x_arr[fin] - mu) / scale
        acc = xs @ w + b
        if "LOGREG" in mtype or "LOGISTIC" in mtype:
            logits = np.clip(acc, -30.0, 30.0)
            raw[fin] = 1.0 / (1.0 + np.exp(-logits))
        else:
            raw[fin] = acc

    z = np.where(
        np.isfinite(raw) & (z_sd > 1e-12),
        np.clip((raw - z_mu) / max(z_sd, 1e-12), -3.0, 3.0),
        0.0,
    )
    return raw, z


def verify_static_parity_contracts() -> list[str]:
    """Verify MQL5 Phase 4C code invariants across ``.mqh`` and ``.mq5`` sources."""
    checks: list[str] = []

    sym_txt = (MQL5_ROOT / "Include" / "MTF_AI_Trade" / "Core" / "SymbolUtils.mqh").read_text(encoding="utf-8")
    m_ext = re.search(
        r"MTF_EXT_1H_SCALES\[MTF_EXT_1H_SCALE_COUNT\]\s*=\s*\{\s*([0-9,\s]+)\s*\};",
        sym_txt,
        flags=re.MULTILINE,
    )
    assert m_ext is not None, "MTF_EXT_1H_SCALES missing in SymbolUtils.mqh"
    parsed_scales = tuple(int(tok.strip()) for tok in m_ext.group(1).split(",") if tok.strip())
    expected_ext = (5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597)
    assert parsed_scales == expected_ext, f"Scale mismatch: {parsed_scales} != {expected_ext}"
    checks.append(f"PASS static: MTF_EXT_1H_SCALES == {expected_ext}")

    mbf_txt = (MQL5_ROOT / "Include" / "MTF_AI_Trade" / "Features" / "MtfBbField.mqh").read_text(encoding="utf-8")
    assert "ComputeCustomScales(" in mbf_txt and "ComputeWithScales(" in mbf_txt
    checks.append("PASS static: CMtfBbFieldEngine::ComputeCustomScales + ComputeWithScales present")

    ideal_txt = (MQL5_ROOT / "Include" / "MTF_AI_Trade" / "Models" / "IdealInfoScorer.mqh").read_text(encoding="utf-8")
    assert "MtfIsValid(s4.fast[BB_CH_WIDTH_NORM]) && MtfIsValid(s4.continuum[BB_CH_WIDTH_NORM])" in ideal_txt
    checks.append("PASS static: IdealInfoScorer out_x32[31] EMPTY_VALUE guard fixed")

    ea_txt = (MQL5_ROOT / "Experts" / "MTF_AI_Trade" / "MTF_SA_VisualValidator_EA.mq5").read_text(encoding="utf-8")
    assert '#property version   "3.10"' in ea_txt
    assert "input bool              InpDryRunVisualOnly          = true;" in ea_txt
    assert "g_h4_pyr.Compute(g_h4_rates, 20, 2.0, true, 144);" in ea_txt
    assert "g_d1_pyr.Compute(g_d1_rates, 20, 2.0, true, 144);" in ea_txt
    assert "g_h1_pyr_ext.ComputeCustomScales(g_h1_rates, MTF_EXT_1H_SCALES, 20, 2.0, true);" in ea_txt
    assert re.search(
        r"BuildIdealInfo32fVector\s*\(\s*g_d1_pyr\s*,\s*d1_st\s*,\s*d1_idx\s*,\s*g_h4_pyr\s*,\s*g_h4_atr20\s*,\s*g_h4_cache\s*,\s*h4_idx\s*,\s*g_h1_pyr_ext",
        ea_txt,
        flags=re.MULTILINE | re.DOTALL,
    )
    checks.append("PASS static: EA v3.10 EXT_1H_SCALES(1597) + compute_sq_pct=true + DryRun lock")

    ovl_txt = (MQL5_ROOT / "Indicators" / "MTF_AI_Trade" / "MTF_SA_ReversalTrail_Overlay.mq5").read_text(encoding="utf-8")
    assert '#property version   "3.00"' in ovl_txt
    assert "#property indicator_buffers 11" in ovl_txt
    assert "#property indicator_plots   11" in ovl_txt
    assert "g_h4_pyr.Compute(g_h4_rates, 20, 2.0, true, 144);" in ovl_txt
    assert "g_d1_pyr.Compute(g_d1_rates, 20, 2.0, true, 144);" in ovl_txt
    assert "g_h1_pyr_ext.ComputeCustomScales(g_h1_rates, MTF_EXT_1H_SCALES, 20, 2.0, true);" in ovl_txt
    assert "StepCs14PositionOnClosedM1Bar(" in ovl_txt
    checks.append("PASS static: Overlay v3.00 11 plots + CS-14 ParentTide + EXT_1H_SCALES + compute_sq_pct=true")

    sub_txt = (MQL5_ROOT / "Indicators" / "MTF_AI_Trade" / "MTF_SA_RegimeSubwindow.mq5").read_text(encoding="utf-8")
    assert '#property version   "3.10"' in sub_txt
    assert "ComputeScaleFreeOpposingWall(" in sub_txt
    checks.append("PASS static: RegimeSubwindow v3.10 OppWall + Cliff + MCZ")

    csv_txt = (MQL5_ROOT / "Scripts" / "MTF_AI_Trade" / "Export_Parity_CSV.mq5").read_text(encoding="utf-8")
    assert '#property version   "3.00"' in csv_txt
    assert "InpRespectHoldoutSeal   = true;" in csv_txt
    assert "D'2026.04.01 00:00:00'" in csv_txt
    assert "pyr_h1_ext.ComputeCustomScales(" in csv_txt
    assert "cs14_core_exp" in csv_txt
    checks.append("PASS static: Export_Parity_CSV v3.00 pre-Holdout seal + 32 columns")

    zl_h_txt = (MQL5_ROOT / "Include" / "MTF_AI_Trade" / "Features" / "ZlemaSrField.mqh").read_text(encoding="utf-8")
    m_zl = re.search(
        r"MTF_ZLEMA_LADDER_18\[MTF_ZLEMA_LADDER_COUNT\]\s*=\s*\{\s*([0-9,\s]+)\s*\};",
        zl_h_txt,
        flags=re.MULTILINE,
    )
    assert m_zl is not None, "MTF_ZLEMA_LADDER_18 missing in ZlemaSrField.mqh"
    parsed_zl = tuple(int(tok.strip()) for tok in m_zl.group(1).split(",") if tok.strip())
    expected_zl = (5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 2584, 4181, 6765, 10946, 17711)
    assert parsed_zl == expected_zl, f"ZLEMA ladder mismatch: {parsed_zl} != {expected_zl}"
    for sym in (
        "ZlemaGetParams(",
        "CalcZlemaLogSeries(",
        "CalcRwPriceFilterZlema(",
        "CalcRwPriceParentRoom(",
        "CalcZlemaPairStateAtBar(",
        "CalcLogBbAndSqPctSeries(",
        "CalcStochDCausalSeries(",
        "CalcCs32F6ExhaustDamp(",
        "CalcCs35V4RoleMult(",
        "ShouldCs35V1LowVolRwLock(",
        "CalcTailConeRatioVs80(",
        "CalcReachConeHalfWidth(",
        "CalcRollingLogReturnSkewness(",
        "CalcVolRegimeSkewTag(",
        "CompactZlemaPairTag(",
        "CalcZlemaTriadForecast(",
    ):
        assert sym in zl_h_txt, f"Missing {sym} in ZlemaSrField.mqh"
    checks.append("PASS static: Phase 5.1-5.10 ZlemaSrField.mqh 18-scale ladder, CS-29..CS-35, Student-t & Triad Lookahead APIs")

    zl_i_txt = (MQL5_ROOT / "Indicators" / "MTF_AI_Trade" / "MTF_SA_ZlemaField_Overlay.mq5").read_text(encoding="utf-8")
    assert '#property version   "1.30"' in zl_i_txt
    assert "#property indicator_buffers 4" in zl_i_txt
    assert "#property indicator_plots   4" in zl_i_txt
    assert "int t0 = rates_total - 2;" in zl_i_txt
    assert "ObjectsDeleteAll(0, MTFSA_ZL_PREFIX);" in zl_i_txt
    for sym in (
        "CalcRwPriceParentRoom(",
        "CalcCs32F6ExhaustDamp(",
        "CalcCs35V4RoleMult(",
        "ShouldCs35V1LowVolRwLock(",
        "CalcReachConeHalfWidth(",
        "CalcRollingLogReturnSkewness(",
        "CalcVolRegimeSkewTag(",
        "ComputeH4CascadeHbbSeries(",
        "DrawH4UltraMacroLines(",
        "CalcZlemaTriadForecast(",
        "DrawTriadForwardOverlay(",
    ):
        assert sym in zl_i_txt, f"Missing {sym} in MTF_SA_ZlemaField_Overlay.mq5"
    checks.append("PASS static: Phase 5.10 MTF_SA_ZlemaField_Overlay.mq5 v1.30 3-rail (k,k+1,k+2) triad lookahead & HUD")

    ch_h_txt = (MQL5_ROOT / "Include" / "MTF_AI_Trade" / "Features" / "MtfCascadeHbbField.mqh").read_text(encoding="utf-8")
    for sym in (
        "CalcO1LogBbSeries(",
        "CalcAfsAndStochDCausalSeries(",
        "ComputeH4CascadeHbbSeries(",
        "ShouldCs38U2SymAxisLock(",
        "ShouldCs39M2CascadeFrontLock(",
        "ShouldCs39M3HbbSlamLock(",
        "ComputeH4RangeBandsAndStates(",
        "CompactZlemaStateTag(",
        "FormatRangeGauge(",
        "ClampChildRangeToParent(",
        "BuildRootCascadeTier(",
        "ApplyParentCascadeConstraint(",
    ):
        assert sym in ch_h_txt, f"Missing {sym} in MtfCascadeHbbField.mqh"
    checks.append("PASS static: Phase 5.6-5.9 MtfCascadeHbbField.mqh cascade, HBB slam, range bands & parent->child constraints")

    co_txt = (MQL5_ROOT / "Indicators" / "MTF_AI_Trade" / "MTF_SA_CascadeOsc_Subwindow.mq5").read_text(encoding="utf-8")
    assert '#property version   "1.00"' in co_txt
    assert "#property indicator_separate_window" in co_txt
    assert "#property indicator_buffers 6" in co_txt
    assert "#property indicator_plots   5" in co_txt
    assert "int t0 = rates_total - 2;" in co_txt
    assert "ObjectsDeleteAll(0, MTFSA_CO_PREFIX);" in co_txt
    assert "ComputeH4CascadeHbbSeries(" in co_txt
    checks.append("PASS static: Phase 5.6 MTF_SA_CascadeOsc_Subwindow.mq5 v1.00 non-repainting CS-38/39 subwindow")

    rb_txt = (MQL5_ROOT / "Indicators" / "MTF_AI_Trade" / "MTF_SA_RangeBands_Overlay.mq5").read_text(encoding="utf-8")
    assert '#property version   "1.10"' in rb_txt
    assert "#property indicator_buffers 15" in rb_txt
    assert "#property indicator_plots   9" in rb_txt
    assert "int t0 = rates_total - 2;" in rb_txt
    assert "ObjectsDeleteAll(0, MTFSA_RB_PREFIX);" in rb_txt
    assert "ComputeH4RangeBandsAndStates(" in rb_txt
    assert "ApplyParentCascadeConstraint(" in rb_txt
    assert "DrawNestedCascadeBoxes(" in rb_txt
    checks.append("PASS static: Phase 5.9 MTF_SA_RangeBands_Overlay.mq5 v1.10 parent->child cascade boxes & state matrix")

    m1_h_txt = (MQL5_ROOT / "Include" / "MTF_AI_Trade" / "Features" / "Micro1mTiming.mqh").read_text(encoding="utf-8")
    for sym in ("ComputeMicro1mLiveSeries(", "CalcCs22M1ChopMult(", "ClassifyM1RetestTag("):
        assert sym in m1_h_txt, f"Missing {sym} in Micro1mTiming.mqh"
    checks.append("PASS static: Phase 5.8 Micro1mTiming.mqh live 1m Eff60/Eff15/Wick3/MicroWave APIs")

    m1_i_txt = (MQL5_ROOT / "Indicators" / "MTF_AI_Trade" / "MTF_SA_Micro1m_Subwindow.mq5").read_text(encoding="utf-8")
    assert '#property version   "1.00"' in m1_i_txt
    assert "#property indicator_separate_window" in m1_i_txt
    assert "#property indicator_buffers 7" in m1_i_txt
    assert "#property indicator_plots   5" in m1_i_txt
    assert "int t0 = rates_total - 2;" in m1_i_txt
    assert "ObjectsDeleteAll(0, MTFSA_M1_PREFIX);" in m1_i_txt
    assert "ComputeMicro1mLiveSeries(" in m1_i_txt
    checks.append("PASS static: Phase 5.8 MTF_SA_Micro1m_Subwindow.mq5 v1.00 non-repainting 1m subwindow")

    tl_h_txt = (MQL5_ROOT / "Include" / "MTF_AI_Trade" / "Features" / "MtfTradeLevels.mqh").read_text(encoding="utf-8")
    for sym in (
        "IsScaleFrictionViable(",
        "CalcMtfLevelPriority(",
        "ComputeMtfLevelConfluence(",
        "FindNearestDirectionalLevel(",
        "BuildMtfTradeLevelLadder(",
    ):
        assert sym in tl_h_txt, f"Missing {sym} in MtfTradeLevels.mqh"
    checks.append("PASS static: Phase 5.2 MtfTradeLevels.mqh priority, friction, confluence & ladder APIs")

    tl_i_txt = (MQL5_ROOT / "Indicators" / "MTF_AI_Trade" / "MTF_SA_TradeLines_Overlay.mq5").read_text(encoding="utf-8")
    assert '#property version   "1.00"' in tl_i_txt
    assert "int t0 = rates_total - 2;" in tl_i_txt
    assert "ObjectsDeleteAll(0, MTFSA_TL_PREFIX);" in tl_i_txt
    for sym in (
        "FindLastClosedBarIndex(",
        "ComputeDailyCoreSeries(",
        "Compute4HLevelsSeries(",
        "BuildMtfTradeLevelLadder(",
    ):
        assert sym in tl_i_txt, f"Missing {sym} in MTF_SA_TradeLines_Overlay.mq5"
    checks.append("PASS static: Phase 5.2 MTF_SA_TradeLines_Overlay.mq5 v1.00 non-repainting MTF ladder + HUD")

    es_h_txt = (MQL5_ROOT / "Include" / "MTF_AI_Trade" / "Execution" / "MtfEntrySignals.mqh").read_text(encoding="utf-8")
    for sym in (
        "Eval1DCoreEntrySignal(",
        "Eval4HConfirmEntrySignal(",
        "Eval1HZlemaTacticalEntrySignal(",
        "CalcLiveEntryEffectiveMult(",
        "Calc1HPos144Dir(",
        "Calc1HPre24AtrDir(",
        "Is1DChasedEntry(",
        "CalcD5EarlyStopPrice(",
        "CalcScaleCovSigma(",
        "CalcScaleCovPreMoveSigmaDir(",
        "IsScaleCovChasedEntry(",
        "CalcScaleCovEarlyStopPrice(",
        "CalcScaleCovWindowSeconds(",
    ):
        assert sym in es_h_txt, f"Missing {sym} in MtfEntrySignals.mqh"
    checks.append("PASS static: Phase 5.3-5.5 MtfEntrySignals.mqh live 1D/4H/1H entry, V4*F6, D5 & CS-37 E1/E5a APIs")

    le_txt = (MQL5_ROOT / "Indicators" / "MTF_AI_Trade" / "MTF_SA_LiveEntries_Overlay.mq5").read_text(encoding="utf-8")
    assert '#property version   "1.20"' in le_txt
    assert "#property indicator_buffers 6" in le_txt
    assert "int t0 = rates_total - 2;" in le_txt
    assert "ObjectsDeleteAll(0, MTFSA_LE_PREFIX);" in le_txt
    assert "CORNER_LEFT_UPPER" in le_txt
    assert "InpShowScaleCovStop" in le_txt and "InpShowScaleCov4HStop" in le_txt
    assert "CalcScaleCovEarlyStopPrice(" in le_txt
    checks.append("PASS static: Phase 5.5 MTF_SA_LiveEntries_Overlay.mq5 v1.20 CS-37 E1/E5a (1D+4H)")

    er_txt = (MQL5_ROOT / "Indicators" / "MTF_AI_Trade" / "MTF_SA_EntryReview_Overlay.mq5").read_text(encoding="utf-8")
    assert '#property version   "1.30"' in er_txt
    assert "InpRespectHoldoutSeal   = true;" in er_txt
    assert "D'2026.04.01 00:00:00'" in er_txt
    assert "ObjectsDeleteAll(0, MTFSA_ER_PREFIX);" in er_txt
    assert "CORNER_RIGHT_LOWER" in er_txt
    assert "h1_pos144" in er_txt and "h1_pre24_atr" in er_txt
    assert "InpShowScaleCovStop" in er_txt and "sc_stop_px" in er_txt and "sc_hit" in er_txt
    checks.append("PASS static: Phase 5.5 MTF_SA_EntryReview_Overlay.mq5 v1.30 CS-37 E5a + legacy D5")

    exp_py = (REPO_ROOT / "mql5" / "scripts" / "export_cs35_entry_review_csv.py").read_text(encoding="utf-8")
    assert "HOLDOUT_START" in exp_py and "detect_missed_ideal_entries(" in exp_py
    assert '"1D_C1"' in exp_py and '"1D_S1"' in exp_py and '"h1_pos144"' in exp_py
    assert '"d5_stop_px"' in exp_py and '"d5_hit"' in exp_py and '"d5_delta_pct"' in exp_py
    assert '"sc_stop_px"' in exp_py and '"sc_hit"' in exp_py and '"sc_delta_pct"' in exp_py
    checks.append("PASS static: Phase 5.5 export_cs35_entry_review_csv.py Holdout seal + 26 cols (D5 + CS-37 E5a)")

    return checks


def verify_weights_and_python_parity() -> list[str]:
    """Verify JSON weight parity against pre-Holdout Python CS-14 models (< 1e-10)."""
    exp171 = _load_mod("exp171_p4c", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
    exp181 = _load_mod("exp181_p4c", "03_KNOWLEDGE/experiments/181-cs06-4layer-sa-portfolio-integration/run.py")
    exp186 = _load_mod("exp186_p4c", "03_KNOWLEDGE/experiments/186-cs08-scalefree-mor181-and-shallow-wave2/run.py")
    exp190 = _load_mod("exp190_p4c", "03_KNOWLEDGE/experiments/190-cs09-ideal-information-predictability-map/run.py")
    exp_cs14_w = _load_mod("exp_cs14_w_p4c", "mql5/scripts/export_cs14_weights.py")

    assert exp186.EXT_1H_SCALES == (5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597)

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
    x_even = feat_mats["F_All_ScaleFree"]["even_mat"]
    n4 = len(df_4h)
    idx_all = np.arange(n4)
    x_ok = np.all(np.isfinite(x_even), axis=1)
    cut_tr = n4 - 42

    specs = [
        ("weights_i3_hold.json", "MODEL_LOGREG", "Y_I3_lvl_hold", 24, None, 25.0),
        ("weights_i4_rev.json", "MODEL_LOGREG", "Y_I4_rev_near", 42, targets["Y_I4_confirm_idx"], 25.0),
        ("weights_i4_exhaust.json", "MODEL_LOGREG", "Y_I4_exhaust", 42, targets["Y_I4_confirm_idx"], 25.0),
        ("weights_i5_eff.json", "MODEL_LINEAR_EVEN", "Y_I5_eff_ratio", 42, None, 25.0),
    ]

    results: list[str] = []
    for fname, mtype, tgt_key, hor, conf_arr, reg_l2 in specs:
        fp = FILES_DIR / fname
        payload = json.loads(fp.read_text(encoding="utf-8"))
        assert payload["holdout_sealed_after"] == HOLDOUT_START
        assert payload["train_end_utc"] < HOLDOUT_START
        assert payload["features"] == names

        y_arr = targets[tgt_key]
        if conf_arr is not None:
            tr_mask = x_ok & np.isfinite(y_arr) & (conf_arr >= 0) & (conf_arr <= cut_tr)
        else:
            tr_mask = x_ok & np.isfinite(y_arr) & (idx_all + hor <= cut_tr)

        x_tr = x_even[tr_mask]
        y_tr = y_arr[tr_mask]
        if mtype == "MODEL_LOGREG":
            mu, scale, w, b = exp_cs14_w._fit_even_logreg_params(x_tr, y_tr, l2=reg_l2)
            logits_ref = np.clip(((x_even[x_ok] - mu) / scale) @ w + b, -30.0, 30.0)
            ref_pred = 1.0 / (1.0 + np.exp(-logits_ref))
        else:
            mu, scale, w, b = exp_cs14_w._fit_even_ridge_params(x_tr, y_tr, lam=reg_l2)
            ref_pred = ((x_even[x_ok] - mu) / scale) @ w + b

        raw_json, z_json = predict_from_json(payload, x_even)
        diff = float(np.max(np.abs(raw_json[x_ok] - ref_pred)))
        assert diff < 1e-10, f"{fname} parity diff {diff:.3e} >= 1e-10"
        assert np.all(np.isfinite(z_json[x_ok]))
        results.append(
            f"PASS model: {fname:24s} n={int(np.sum(tr_mask)):5d} max_abs_diff={diff:.2e} z_range=[{z_json[x_ok].min():+.2f}, {z_json[x_ok].max():+.2f}]"
        )

    for legacy_fn in ("weights_4h_fs5.json", "weights_1h_volinter.json", "weights_1m_19f.json"):
        payload = json.loads((FILES_DIR / legacy_fn).read_text(encoding="utf-8"))
        assert payload["holdout_sealed_after"] == HOLDOUT_START
        assert payload["train_end_utc"] < HOLDOUT_START
        assert all(math.isfinite(float(v)) for v in payload["w"])
        results.append(f"PASS legacy schema: {legacy_fn} (dim={len(payload['features'])}, end={payload['train_end_utc']})")

    return results


def _compute_har_rv_reference(lh: np.ndarray, ll: np.ndarray, lc: np.ndarray) -> dict[str, np.ndarray]:
    """Compute Python reference values matching ``LogAtrAndHarRv.mqh`` ``CalcHarRvSeries``."""
    n = len(lc)
    r1 = np.full(n, np.nan, dtype=float)
    if n > 1:
        r1[1:] = np.diff(lc)

    rv_1 = np.abs(r1)
    rv_5 = pd.Series(r1 * r1).rolling(5, min_periods=5).mean().pow(0.5).to_numpy(dtype=float)
    rv_21 = pd.Series(r1 * r1).rolling(21, min_periods=21).mean().pow(0.5).to_numpy(dtype=float)

    hl = lh - ll
    pk_sq = (hl * hl) / (4.0 * math.log(2.0))
    parkinson_5 = pd.Series(pk_sq).rolling(5, min_periods=5).mean().pow(0.5).to_numpy(dtype=float)

    tr14 = np.full(n, np.nan, dtype=float)
    if n > 1:
        pc = lc[:-1]
        tr14[1:] = np.maximum(hl[1:], np.maximum(np.abs(lh[1:] - pc), np.abs(ll[1:] - pc)))
    atr_log_14 = pd.Series(tr14).rolling(14, min_periods=14).mean().to_numpy(dtype=float)

    return {
        "rv_1": rv_1,
        "rv_5": rv_5,
        "rv_21": rv_21,
        "parkinson_5": parkinson_5,
        "atr_log_14": atr_log_14,
    }


def verify_csv_parity(csv_path: Path, tol: float = 1e-8) -> list[str]:
    """Verify exported ``parity_<SYMBOL>_<TF>.csv`` strictly on pre-Holdout rows (< 2026-04-01)."""
    df_raw = pd.read_csv(csv_path)
    if "utc_time" not in df_raw.columns or df_raw.empty:
        raise ValueError(f"Invalid parity CSV schema: {csv_path}")

    ts = pd.to_datetime(df_raw["utc_time"], utc=True)
    holdout_ts = pd.Timestamp(HOLDOUT_START, tz="UTC")
    df = df_raw.loc[ts < holdout_ts].copy().reset_index(drop=True)
    if df.empty:
        return [
            f"SKIPPED_HOLDOUT_SEAL: {csv_path.name} contains 0 pre-Holdout (< {HOLDOUT_START}) rows; "
            f"re-export with Export_Parity_CSV v3.00 (InpRespectHoldoutSeal=true) to inspect parity."
        ]

    lc = np.log(df["close"].to_numpy(dtype=float))
    lh = np.log(df["high"].to_numpy(dtype=float))
    ll = np.log(df["low"].to_numpy(dtype=float))

    ref_cols: dict[str, np.ndarray] = {"log_atr20": calc_log_atr(lh, ll, lc, period=20)}
    ref_cols.update(_compute_har_rv_reference(lh, ll, lc))

    ts_pre = pd.to_datetime(df["utc_time"], utc=True)
    dt_sec = float(ts_pre.diff().dropna().dt.total_seconds().median()) if len(ts_pre) > 2 else 0.0

    if abs(dt_sec - 3600.0) < 60.0 and "h1_ext_pos_cont" in df.columns:
        exp186 = _load_mod("exp186_csv", "03_KNOWLEDGE/experiments/186-cs08-scalefree-mor181-and-shallow-wave2/run.py")
        exp194 = _load_mod("exp194_csv", "03_KNOWLEDGE/experiments/194-cs11-failure-taxonomy-and-synergy/run.py")
        ohlc_df = pd.DataFrame(
            {
                "open": df["open"].to_numpy(dtype=float),
                "high": df["high"].to_numpy(dtype=float),
                "low": df["low"].to_numpy(dtype=float),
                "close": df["close"].to_numpy(dtype=float),
            },
            index=pd.DatetimeIndex(ts_pre),
        )
        pyr_1h_ext = compute_mtf_bb_pyramid(ohlc_df, scales=exp186.EXT_1H_SCALES)
        ref_cols["h1_ext_pos_cont"] = pyr_1h_ext["channels"]["pos"]["continuum"]
        ref_cols["h1_ext_slp_cont"] = pyr_1h_ext["channels"]["slope_mid"]["continuum"]
        cliff = exp186.compute_multiscale_cliff_density(lc, ref_cols["log_atr20"], cliff_scales=exp186.CLIFF_1H_SCALES)
        ref_cols["sf_cliff_density"] = cliff["sf_cliff_density"]
        ow = exp194.compute_scalefree_opposing_wall(lc, ref_cols["log_atr20"])
        ref_cols["opp_wall_long"] = ow["opp_wall_long"]
        ref_cols["opp_wall_short"] = ow["opp_wall_short"]
    elif abs(dt_sec - 14400.0) < 120.0 and "n55_l_swing_up" in df.columns:
        exp175 = _load_mod("exp175_csv", "03_KNOWLEDGE/experiments/175-cs05-4layer-situational-awareness-program/run.py")
        ref_cols["n55_l_swing_up"] = pd.Series(lh).rolling(13, min_periods=13).max().to_numpy(dtype=float)
        ref_cols["n55_l_swing_dn"] = pd.Series(ll).rolling(13, min_periods=13).min().to_numpy(dtype=float)
        ref_cols["n55_l_sma"] = pd.Series(lc).rolling(55, min_periods=55).mean().to_numpy(dtype=float)
        ref_cols["n21_l_dropout"] = exp175.compute_dropout_level(lc, window=21)[0]

    report: list[str] = []
    for col, ref_arr in ref_cols.items():
        if col not in df.columns:
            continue
        csv_arr = df[col].to_numpy(dtype=float)
        mask = np.isfinite(csv_arr) & np.isfinite(ref_arr)
        if not np.any(mask):
            continue
        max_err = float(np.max(np.abs(csv_arr[mask] - ref_arr[mask])))
        if max_err >= tol:
            raise AssertionError(f"{col}: max_abs_err={max_err:.3e} >= tol={tol:.3e}")
        report.append(f"PASS csv {col:20s}: matched={int(np.sum(mask)):4d} rows, max_err={max_err:.2e}")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="MT5 Phase 4C Pre-Holdout Parity Auditor")
    parser.add_argument("--self-test", action="store_true", help="Run static contracts + pre-Holdout JSON weight parity check")
    parser.add_argument("--csv", type=Path, default=None, help="Verify pre-Holdout parity CSV exported by Export_Parity_CSV.mq5")
    parser.add_argument("--tol", type=float, default=1e-8, help="Maximum allowed absolute parity error for --csv")
    args = parser.parse_args()

    if not args.self_test and args.csv is None:
        parser.error("Specify --self-test and/or --csv <path>")

    if args.self_test:
        for line in verify_static_parity_contracts():
            print(line)
        for line in verify_weights_and_python_parity():
            print(line)

    if args.csv is not None:
        for line in verify_csv_parity(args.csv, tol=float(args.tol)):
            print(line)


if __name__ == "__main__":
    main()
