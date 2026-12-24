"""Integrity and regression checks for CS-34 (#248) In-Trade Dynamic Exit & Profit-Lock Control."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE/experiments/248-cs34-in-trade-dynamic-exit-s2d-i2-cone"
LINEAGE_PATH = REPO_ROOT / "03_KNOWLEDGE/knowledge-lineage.md"


def test_cs34_invariants_and_holdout_seal() -> None:
    data = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert data["issue"] == 248
    assert data["experiment"] == "248-cs34-in-trade-dynamic-exit-s2d-i2-cone"
    assert data["holdout_sealed"] is True
    assert "2026-03-31" in data["dev_universe"]

    inv = data["invariants"]
    assert inv["all_passed"] is True
    assert inv["causality_max_diff"] == 0.0
    assert inv["dual_aligned_feat_max_err"] < 1e-10
    assert inv["dual_aligned_prob_max_err"] < 1e-10
    assert inv["dual_replay_log_err"] < 1e-10
    assert inv["dual_replay_discrete_mismatches"] == 0


def test_cs34_results_plots_and_lineage_sync() -> None:
    data = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))

    # Two-sided S2-D 2.0:1 zero-era-decay OOS AUROC
    s2d = data["two_sided_s2d_2to1"]
    assert s2d["n_oos"] > 3000
    assert s2d["auroc_b26"] > 0.65
    assert s2d["auroc_disc"] > 0.65
    assert s2d["auroc_conf"] > 0.65

    # Exact CS33_G6 parity & H2 dynamic exit checks
    h2 = data["H2_dynamic_exit_portfolios"]
    g6 = h2["CS33_G6_Baseline"]
    assert abs(g6["pf40"] - 3.91) <= 0.02
    assert abs(g6["tot40"] - 152.47) <= 0.15
    assert g6["pos_blocks_of_6"] == 6

    # Defense profiles preserve 6/6 & improve B26 Calmar and Full Calmar
    x5 = h2["CS34_X5_RWWall_BrokenLock"]
    x5b = h2["CS34_X5b_RWWall_BrokenTrail"]
    assert x5["pos_blocks_of_6"] == 6 and x5["calmar"] > g6["calmar"] and x5["b26_calmar"] > g6["b26_calmar"]
    assert x5b["pos_blocks_of_6"] == 6 and x5b["mdd_1m"] > -12.0 and x5b["calmar"] > 9.0
    # Negative control fails 6/6 blocks (whipsaw law)
    assert h2["CS34_X0_UnderwaterCut_Ctrl"]["pos_blocks_of_6"] < 6

    # Plateau honest reporting
    h3 = data["H3_plateaus_and_pure0"]
    assert h3["fp20_lock_4x4_summary"]["beats_b26_calmar"] == "16/16"
    assert h3["fp20_lock_4x4_summary"]["all_6of6"] == "16/16"
    assert h3["pure0_transfer"]["P0_CS34_X4_I2Cone_BlowoffLock"]["pos_blocks_of_6"] == 6

    for png in (
        "obs_cs34_h1_in_trade_sensor_giveback_audit.png",
        "obs_cs34_h2_real_trade_exit_anatomy.png",
        "obs_cs34_h3_portfolio_frontier_and_blocks.png",
        "obs_cs34_h4_4x4_plateau_heatmaps.png",
    ):
        fp = EXP_DIR / "plots" / png
        assert fp.exists() and fp.stat().st_size > 10_000

    rec_txt = (EXP_DIR / "record.md").read_text(encoding="utf-8")
    for tok in ("K-212", "K-213", "K-214", "2026-04-01"):
        assert tok in rec_txt

    lin_txt = LINEAGE_PATH.read_text(encoding="utf-8")
    for tok in ("8.2.0", "CS-34 (#248)", "K-212", "K-213", "K-214"):
        assert tok in lin_txt
