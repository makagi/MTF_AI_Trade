"""Integrity and regression checks for CS-35 (#250) Vol-Regime Role Switching & Round-Trip Guard."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE/experiments/250-cs35-vol-regime-role-switch-and-roundtrip-guard"
LINEAGE_PATH = REPO_ROOT / "03_KNOWLEDGE/knowledge-lineage.md"


def test_cs35_invariants_and_holdout_seal() -> None:
    data = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert data["issue"] == 250
    assert data["experiment"] == "250-cs35-vol-regime-role-switch-and-roundtrip-guard"
    assert data["holdout_sealed"] is True
    assert "2026-03-31" in data["dev_universe"]

    inv = data["invariants"]
    assert inv["all_passed"] is True
    assert inv["causality_max_diff"] == 0.0
    assert inv["dual_sq_err"] == 0.0
    assert inv["dual_entry_mult_err"] == 0.0
    assert inv["dual_replay_log_err"] == 0.0
    assert inv["dual_replay_discrete_mismatches"] == 0


def test_cs35_breakthroughs_plateaus_plots_and_lineage() -> None:
    data = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    p = data["H2_controls_and_v5"]["portfolios"]
    g6 = p["CS33_G6_Baseline"]
    v4 = p["CS35_V4_VolRegime_EntryRole"]
    v6 = p["CS35_V6_Combo_V1_V3b_V4"]

    # Exact parity & all-axis Pareto breakthrough on CS35_V4
    assert abs(g6["pf40"] - 3.91) <= 0.02 and abs(g6["tot40"] - 152.47) <= 0.15
    assert v4["pf40"] > g6["pf40"] and v4["tot40"] > g6["tot40"] + 10.0
    assert v4["mdd_1m"] > g6["mdd_1m"] and v4["calmar"] > g6["calmar"] + 0.8
    assert v4["b26_calmar"] > g6["b26_calmar"] and v4["pos_blocks_of_6"] == 6

    # Balanced low-DD champion CS35_V6
    assert v6["pos_blocks_of_6"] == 6 and v6["mdd_1m"] > -16.0
    assert v6["calmar"] > 9.0 and v6["b26_calmar"] > 7.8

    # Honest V5 standalone refutation
    v5 = data["H2_controls_and_v5"]["v5_lowvol_ignition_standalone"]
    assert v5["all"]["net40_ev_pct"] < 0.0 and v5["conf_b56"]["net40_ev_pct"] < 0.0

    # Grid A 16/16 all-green victory & Pure0 all-6-block lift on V4
    h3 = data["H3_plateaus_and_pure0"]
    assert h3["grid_a_lowvol_rw_lock_beats_both_6of6"] == "16/16"
    p0_base = h3["pure0_transfer"]["CS32_Pure0_F6_Baseline"]
    p0_v4 = h3["pure0_transfer"]["P0_CS35_V4_VolRegime_EntryRole"]
    assert p0_v4["pos_blocks_of_6"] == 6 and p0_v4["tot40"] > p0_base["tot40"] + 8.0
    assert all(p0_v4["blocks_tot40"][f"B{b}"] > p0_base["blocks_tot40"][f"B{b}"] for b in range(1, 7))
    assert h3["pure0_transfer"]["P0_CS35_V6_Combo_V1_V3b_V4"]["pos_blocks_of_6"] == 6

    for png in (
        "obs_cs35_h1_vol_regime_short_vs_long_physics.png",
        "obs_cs35_h2_20240804_roundtrip_and_runner_anatomy.png",
        "obs_cs35_h3_portfolio_scorecard_and_blocks.png",
        "obs_cs35_h4_4x4_plateau_heatmaps.png",
    ):
        fp = EXP_DIR / "plots" / png
        assert fp.exists() and fp.stat().st_size > 10_000

    rec_txt = (EXP_DIR / "record.md").read_text(encoding="utf-8")
    for tok in ("K-215", "K-216", "K-217", "2026-04-01"):
        assert tok in rec_txt

    lin_txt = LINEAGE_PATH.read_text(encoding="utf-8")
    for tok in ("8.3.0", "CS-35 (#250)", "K-215", "K-216", "K-217"):
        assert tok in lin_txt
