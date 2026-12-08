"""Unit & archived-invariant regression tests for CS-11 (Issue #194)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "194-cs11-failure-taxonomy-and-synergy"


def _load_exp194():
    spec = importlib.util.spec_from_file_location("exp194_run", str(EXP_DIR / "run.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_1h(n_bars: int = 2400, seed: int = 194) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01 00:00:00+00:00", periods=n_bars, freq="1h")
    t_arr = np.linspace(0.0, 10.0 * np.pi, n_bars)
    rets = 0.004 * np.sin(t_arr) + rng.normal(0.0, 0.008, size=n_bars)
    close = 30000.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[30000.0], close[:-1]])
    spread = np.abs(rng.normal(0.004, 0.002, size=n_bars)) + 0.0005
    high = np.maximum(open_, close) * np.exp(spread)
    low = np.minimum(open_, close) * np.exp(-spread)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


def test_archived_cs11_metrics_invariants_forensics_and_plots() -> None:
    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["issue"] == 194
    assert metrics["holdout_sealed_after"] == "2026-04-01"
    assert metrics["max_1m_mtm_align_err"] < 1e-4

    inv = metrics["invariants"]
    assert inv["opp_wall_causality_max_diff"] == 0.0
    assert inv["strategy_causality_max_diff"] == 0.0
    assert inv["opp_wall_dual_sym_err"] < 1e-10
    assert len(inv["strategy_dual_symmetry"]) == 11
    for nm, info in inv["strategy_dual_symmetry"].items():
        assert info["exact_flip"] is True, f"Dual-symmetry flip failed on {nm}"
        assert info["max_weight_diff"] < 1e-10, f"Dual-symmetry weight diff on {nm}"

    strats = metrics["strategies"]
    p2 = strats["CS11_P2_Synergy_C1I4I5_S1_R3TrCl50"]
    assert p2["mtm_calmar"] >= 4.80
    assert p2["mtm_mdd"] > -45.0
    assert p2["b26_oos"]["pos_blocks"] == 4

    assert strats["CS11_R3_Cliff50_TrailTight"]["b26_oos"]["tot40"] > 0.0
    assert strats["CS11_R3_OppWallVeto"]["full_60bps"]["tot"] > 5.0
    assert len(metrics["plateau_4x4"]) == 16

    # Exhaustive loser classification partition check across all 5 audited sleeves
    sleeves = metrics["forensics"]["sleeves"]
    assert len(sleeves) == 5
    for sl_name, sl in sleeves.items():
        arch_cnt = sum(a["count"] for a in sl["archetypes"].values())
        assert arch_cnt == sl["n_losers"], f"Taxonomy partition mismatch on {sl_name}"

    for fname in (
        "obs_cs11_failure_taxonomy_anatomy.png",
        "obs_cs11_worst_loss_case_studies.png",
        "obs_cs11_synergy_and_defense_frontier.png",
    ):
        assert (EXP_DIR / "plots" / fname).is_file(), f"Missing plot {fname}"


def test_scalefree_opposing_wall_causality_and_dual_symmetry() -> None:
    mod = _load_exp194()
    df = _make_synthetic_1h(n_bars=2400, seed=194)
    p0 = float(df["close"].iloc[0])
    df_inv = mod.invert_ohlc_log_dual(df, p0=p0)

    pyr_a = mod.exp186.compute_mtf_bb_pyramid(df, scales=mod.exp186.EXT_1H_SCALES)
    wall_a = mod.compute_scalefree_opposing_wall(pyr_a["lc"], pyr_a["atr20"])

    # Strict future-shock causality
    cut = 1600
    df_p = df.copy()
    df_p.iloc[cut:] = df_p.iloc[cut:] * 1.45
    pyr_p = mod.exp186.compute_mtf_bb_pyramid(df_p, scales=mod.exp186.EXT_1H_SCALES)
    wall_p = mod.compute_scalefree_opposing_wall(pyr_p["lc"], pyr_p["atr20"])
    assert float(np.nanmax(np.abs(wall_a["opp_wall_long"][:cut] - wall_p["opp_wall_long"][:cut]))) == 0.0
    assert float(np.nanmax(np.abs(wall_a["opp_wall_short"][:cut] - wall_p["opp_wall_short"][:cut]))) == 0.0

    # Exact dual log-symmetry: opp_wall_long(df) == opp_wall_short(df_inv)
    pyr_i = mod.exp186.compute_mtf_bb_pyramid(df_inv, scales=mod.exp186.EXT_1H_SCALES)
    wall_i = mod.compute_scalefree_opposing_wall(pyr_i["lc"], pyr_i["atr20"])
    assert float(np.nanmax(np.abs(wall_a["opp_wall_long"] - wall_i["opp_wall_short"]))) < 1e-10
    assert float(np.nanmax(np.abs(wall_a["opp_wall_short"] - wall_i["opp_wall_long"]))) < 1e-10
