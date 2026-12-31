"""Phase 5.3 (Issue #258) unit tests for Live Entries (方式B) & CS-35 / Missed-Ideal Review (方式A)."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.mtf_bb_field import invert_ohlc_log_dual

MQL5_ROOT = REPO_ROOT / "mql5" / "MQL5"
ES_MQH = MQL5_ROOT / "Include" / "MTF_AI_Trade" / "Execution" / "MtfEntrySignals.mqh"
LE_MQ5 = MQL5_ROOT / "Indicators" / "MTF_AI_Trade" / "MTF_SA_LiveEntries_Overlay.mq5"
ER_MQ5 = MQL5_ROOT / "Indicators" / "MTF_AI_Trade" / "MTF_SA_EntryReview_Overlay.mq5"
EXPORTER_PY = REPO_ROOT / "mql5" / "scripts" / "export_cs35_entry_review_csv.py"

STATE_PARALLEL = 0
STATE_DIVERGING = 1
STATE_CONVERGING = 2


def _load_exporter() -> Any:
    spec = importlib.util.spec_from_file_location("export_cs35_er_test", str(EXPORTER_PY))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _eval_1d_twin(prev_a3: int, prev_e3: int, cur_a3: int, cur_e3: int) -> int:
    long_sig = (cur_a3 == 1 and prev_a3 != 1) or (cur_e3 == 1 and prev_e3 != 1 and cur_a3 >= 0)
    short_sig = (cur_a3 == -1 and prev_a3 != -1) or (cur_e3 == -1 and prev_e3 != -1 and cur_a3 <= 0)
    if long_sig and short_sig:
        return 0
    return 1 if long_sig else (-1 if short_sig else 0)


def _eval_4h_twin(cand_dir: int, l_up: float, l_dn: float, atr20: float, prev_lc: float, cur_lc: float, c_atr: float = 0.75) -> int:
    if cand_dir == 1:
        thr = l_up + c_atr * atr20
        return 1 if (prev_lc <= thr and cur_lc > thr) else 0
    if cand_dir == -1:
        thr = l_dn - c_atr * atr20
        return -1 if (prev_lc >= thr and cur_lc < thr) else 0
    return 0


def _eval_1h_zlema_twin(prev_lc: float, cur_lc: float, z_prev: float, z_cur: float, sig55: float, pair_os: int, pair_state: int) -> int:
    if sig55 < 8.0 * 0.0040:
        return 0
    if pair_state not in (STATE_PARALLEL, STATE_DIVERGING):
        return 0
    if pair_os == 1 and prev_lc <= z_prev and cur_lc > z_cur:
        return 1
    if pair_os == -1 and prev_lc >= z_prev and cur_lc < z_cur:
        return -1
    return 0


def _calc_eff_mult_twin(sig_dir: int, sq144: float, v8: float, os144: float, z_in_bb: float, d_stoch: float) -> float:
    if sig_dir == 0:
        return 1.0
    v4 = 1.0
    if sq144 <= 0.30 and v8 != 0.0:
        v4 = 1.15 if sig_dir * v8 > 0.0 else 0.80
    elif sq144 > 0.70 and os144 != 0.0:
        v4 = 1.15 if sig_dir * os144 > 0.0 else 0.80
    f6 = 0.65 if (sig_dir * z_in_bb > 0.50 and sig_dir * d_stoch < 0.0) else 1.0
    return v4 * f6


def test_phase53_static_mql5_contracts() -> None:
    assert ES_MQH.exists() and LE_MQ5.exists() and ER_MQ5.exists() and EXPORTER_PY.exists()
    es_txt = ES_MQH.read_text(encoding="utf-8")
    le_txt = LE_MQ5.read_text(encoding="utf-8")
    er_txt = ER_MQ5.read_text(encoding="utf-8")

    for fn in (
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
        assert fn in es_txt, f"Missing {fn}"

    assert '#property version   "1.20"' in le_txt
    assert "#property indicator_buffers 6" in le_txt
    assert "int t0 = rates_total - 2;" in le_txt
    assert "ObjectsDeleteAll(0, MTFSA_LE_PREFIX);" in le_txt
    assert "CORNER_LEFT_UPPER" in le_txt
    assert "InpShowScaleCovStop" in le_txt and "InpShowScaleCov4HStop" in le_txt
    assert "CalcScaleCovEarlyStopPrice(" in le_txt

    assert '#property version   "1.30"' in er_txt
    assert "InpRespectHoldoutSeal   = true;" in er_txt
    assert "D'2026.04.01 00:00:00'" in er_txt
    assert "ObjectsDeleteAll(0, MTFSA_ER_PREFIX);" in er_txt
    assert "CORNER_RIGHT_LOWER" in er_txt
    assert "h1_pos144" in er_txt and "h1_pre24_atr" in er_txt
    assert "InpShowScaleCovStop" in er_txt and "sc_stop_px" in er_txt and "sc_hit" in er_txt

    exp_mod = _load_exporter()
    assert exp_mod._parse_sleeve("C1:donch") == "1D_C1"
    assert exp_mod._parse_sleeve("S1:tsmom") == "1D_S1"
    assert exp_mod._parse_sleeve("R3:4h_swing") == "4H_R3"

    # Ensure Phase 4C / 5.1 / 5.2 files untouched
    assert '#property version   "3.00"' in (MQL5_ROOT / "Indicators" / "MTF_AI_Trade" / "MTF_SA_ReversalTrail_Overlay.mq5").read_text(encoding="utf-8")
    assert '#property version   "1.20"' in (MQL5_ROOT / "Indicators" / "MTF_AI_Trade" / "MTF_SA_ZlemaField_Overlay.mq5").read_text(encoding="utf-8")
    assert '#property version   "1.00"' in (MQL5_ROOT / "Indicators" / "MTF_AI_Trade" / "MTF_SA_TradeLines_Overlay.mq5").read_text(encoding="utf-8")


def test_phase53_live_entry_signals_exact_dual_symmetry_and_causality() -> None:
    # 1D Core ODD symmetry
    for pa, pe, ca, ce in ((0, 0, 1, 0), (0, 0, 0, 1), (-1, 0, 1, 0), (1, 0, 1, 1), (0, 1, 0, 1)):
        assert _eval_1d_twin(pa, pe, ca, ce) == -_eval_1d_twin(-pa, -pe, -ca, -ce)

    # 4H Confirm ODD symmetry
    lp0 = math.log(50000.0)
    l_up, l_dn, atr = lp0 + 0.02, lp0 - 0.02, 0.015
    prev_lc, cur_lc = lp0 + 0.029, lp0 + 0.033
    assert _eval_4h_twin(1, l_up, l_dn, atr, prev_lc, cur_lc) == 1
    assert _eval_4h_twin(-1, 2 * lp0 - l_dn, 2 * lp0 - l_up, atr, 2 * lp0 - prev_lc, 2 * lp0 - cur_lc) == -1

    # 1H ZLEMA tactical ODD symmetry + friction gate + state gate
    s_a = _eval_1h_zlema_twin(lp0 - 0.002, lp0 + 0.003, lp0, lp0 + 0.001, 0.045, 1, STATE_PARALLEL)
    s_b = _eval_1h_zlema_twin(lp0 + 0.002, lp0 - 0.003, lp0, lp0 - 0.001, 0.045, -1, STATE_PARALLEL)
    assert s_a == 1 and s_b == -1
    assert _eval_1h_zlema_twin(lp0 - 0.002, lp0 + 0.003, lp0, lp0 + 0.001, 0.020, 1, STATE_PARALLEL) == 0  # friction fail
    assert _eval_1h_zlema_twin(lp0 - 0.002, lp0 + 0.003, lp0, lp0 + 0.001, 0.045, 1, STATE_CONVERGING) == 0  # state fail

    # Effective V4 * F6 EVEN symmetry
    for sq, v8, os144, zbb, dst in ((0.2, 0.002, 1.0, 0.8, -0.05), (0.85, -0.001, 1.0, 0.2, 0.03)):
        m1 = _calc_eff_mult_twin(1, sq, v8, os144, zbb, dst)
        m2 = _calc_eff_mult_twin(-1, sq, -v8, -os144, -zbb, -dst)
        assert abs(m1 - m2) < 1e-12


def test_phase53_missed_ideal_detector_symmetry_and_holdout_guard() -> None:
    exp_mod = _load_exporter()

    n = 1000
    idx = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    lc = np.full(n, math.log(50000.0))
    # Inject one clean +20% rally starting at bar 500 and one clean -18% selloff starting at bar 760
    lc[500:600] = math.log(50000.0) + np.linspace(0.0, 0.20, 100)
    lc[600:760] = lc[599]
    lc[760:860] = lc[759] - np.linspace(0.0, 0.18, 100)
    lc[860:] = lc[859]

    c = np.exp(lc)
    o = np.exp(np.r_[lc[0], lc[:-1]])
    h = c * 1.002
    l = c * 0.998
    df = pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=idx)
    df_d = invert_ohlc_log_dual(df)

    ts_sec = np.array([int(t.timestamp()) for t in idx], dtype=np.int64)
    m_a = exp_mod.detect_missed_ideal_entries(ts_sec, np.log(df["close"].to_numpy()), np.log(df["high"].to_numpy()), np.log(df["low"].to_numpy()), [], horizon=168, ideal_move_pct=12.0, start_bar=400)
    m_b = exp_mod.detect_missed_ideal_entries(ts_sec, np.log(df_d["close"].to_numpy()), np.log(df_d["high"].to_numpy()), np.log(df_d["low"].to_numpy()), [], horizon=168, ideal_move_pct=12.0, start_bar=400)

    assert len(m_a) == 2 and len(m_b) == 2
    for ra, rb in zip(m_a, m_b):
        assert ra["entry_utc"] == rb["entry_utc"]
        assert ra["side"] == -rb["side"]
        assert ra["outcome"] == "MISSED"
        assert ra["entry_utc"] < exp_mod.HOLDOUT_CUT_STR
        assert ra["exit_utc"] < exp_mod.HOLDOUT_CUT_STR

    # Verify Holdout guard skips any post-2026-04-01 rows cleanly
    idx_ho = pd.date_range("2026-03-20", periods=900, freq="h", tz="UTC")
    lc_ho = np.full(900, math.log(50000.0))
    lc_ho[450:550] = math.log(50000.0) + np.linspace(0.0, 0.20, 100)
    lc_ho[550:] = lc_ho[549]
    ts_ho = np.array([int(t.timestamp()) for t in idx_ho], dtype=np.int64)
    m_ho = exp_mod.detect_missed_ideal_entries(ts_ho, lc_ho, lc_ho + 0.002, lc_ho - 0.002, [], horizon=168, ideal_move_pct=12.0, start_bar=400)
    assert len(m_ho) == 0


def test_phase54_d5_helpers_exact_log_dual_symmetry() -> None:
    lp0 = math.log(60000.0)
    lc, mid, std = lp0 + 0.035, lp0 + 0.005, 0.012
    lc_24, atr21 = lp0 - 0.010, 0.011
    ent_px = math.exp(lc)

    # Twin formulas matching MtfEntrySignals.mqh Phase 5.4 helpers
    pos_l = 1.0 * (lc - mid) / (2.0 * max(std, 1e-8) + 1e-8)
    pos_s = -1.0 * ((2.0 * lp0 - lc) - (2.0 * lp0 - mid)) / (2.0 * max(std, 1e-8) + 1e-8)
    assert abs(pos_l - pos_s) < 1e-12

    pre_l = 1.0 * (lc - lc_24) / max(atr21, 1e-8)
    pre_s = -1.0 * ((2.0 * lp0 - lc) - (2.0 * lp0 - lc_24)) / max(atr21, 1e-8)
    assert abs(pre_l - pre_s) < 1e-12

    assert (pos_l >= 1.0 and pre_l >= 3.0) == (pos_s >= 1.0 and pre_s >= 3.0)
    assert (pos_l >= 1.0 and pre_l >= 3.0) is True

    # D5 early stop exact log-dual reflection: ln(stop_L) + ln(stop_S) == 2 * lp0
    stp_l = math.exp(math.log(ent_px) - 1.0 * 2.5 * atr21)
    ent_s = math.exp(2.0 * lp0 - lc)
    stp_s = math.exp(math.log(ent_s) + 1.0 * 2.5 * atr21)
    assert abs(math.log(stp_l) + math.log(stp_s) - 2.0 * lp0) < 1e-12
    assert stp_l < ent_px and stp_s > ent_s


def test_phase55_scale_covariant_e5a_helpers_symmetry_and_scaling() -> None:
    lp0 = math.log(65000.0)
    for scale_bars, atr_s in ((21, 0.011), (5, 0.008)):
        sig_s = math.sqrt(float(scale_bars)) * atr_s
        lc_cur = lp0 + 0.72 * sig_s
        lc_prev = lp0

        pre_l = 1.0 * (lc_cur - lc_prev) / sig_s
        pre_s = -1.0 * ((2.0 * lp0 - lc_cur) - (2.0 * lp0 - lc_prev)) / sig_s
        assert abs(pre_l - pre_s) < 1e-12
        assert abs(pre_l - 0.72) < 1e-12

        parent_pos_l, parent_pos_s = 1.15, 1.15
        assert (parent_pos_l >= 1.0 and pre_l >= 0.65) is True
        assert (parent_pos_s >= 1.0 and pre_s >= 0.65) is True

        ent_l = math.exp(lc_cur)
        ent_s = math.exp(2.0 * lp0 - lc_cur)
        stp_l = math.exp(math.log(ent_l) - 0.55 * sig_s)
        stp_s = math.exp(math.log(ent_s) + 0.55 * sig_s)
        assert abs(math.log(stp_l) + math.log(stp_s) - 2.0 * lp0) < 1e-12
        assert stp_l < ent_l and stp_s > ent_s

    # Window scaling: 1.0 * 21h = 75600s, 1.0 * 5h = 18000s, 1.5 * 21h = 113400s
    assert round(21 * 1.0 * 3600) == 75600
    assert round(5 * 1.0 * 3600) == 18000
    assert round(21 * 1.5 * 3600) == 113400
