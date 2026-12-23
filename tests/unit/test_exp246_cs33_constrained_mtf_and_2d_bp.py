"""Integrity and regression checks for CS-33 (#246) True-Null RW_Price_Filter, MinT, I2* Cone & 2D BP Barrier Audit."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE/experiments/246-cs33-rw-price-filter-constrained-i2-cone-and-2d-bp-barrier"
LINEAGE_PATH = REPO_ROOT / "03_KNOWLEDGE/knowledge-lineage.md"


def test_cs33_invariants_and_holdout_seal() -> None:
    data = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert data["issue"] == 246
    assert data["experiment"] == "246-cs33-rw-price-filter-constrained-i2-cone-and-2d-bp-barrier"
    assert data["holdout_sealed"] is True
    assert "2026-03-31" in data["dev_universe"]

    inv = data["invariants"]
    assert inv["all_passed"] is True
    assert inv["exact_latent_price_identity_err"] < 1e-12
    assert inv["causality_max_diff"] == 0.0
    assert inv["dual_rwp_max_err"] < 1e-10
    assert inv["dual_room_max_err"] < 1e-10
    assert inv["dual_mint_max_err"] < 1e-10
    assert inv["dual_discrete_mismatches"] == 0


def test_cs33_four_pillars_plots_and_lineage_sync() -> None:
    data = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))

    # H1: True-null RW_Price_Filter inertia verified across 4 TFs & MinT algebraic consistency < 1e-12
    h1 = data["H1_true_null_and_mint"]
    assert h1["h1_1h_by_horizon"]["0.2*S_k"]["pooled"]["inertia_gain_pct"] > 40.0
    assert len(h1["cross_tf_inertia"]) == 4
    assert all(r["inertia_02_pct"] > 35.0 for r in h1["cross_tf_inertia"])
    assert h1["algebraic_consistency"]["s2b_mint_exact_identity_err"] < 1e-12

    # H2: Causal I2* heteroskedastic ensemble beats RW_Price_Filter on 6/6 scales (CRPS, 80% Cone, 6D ES)
    h2 = data["H2_i2_distributional_and_cone"]
    assert h2["pooled_crps_b26"]["scales_beating_rwp"] == "6/6"
    assert h2["pooled_crps_b26"]["crps_skill_b26_pct"] > 0.5
    assert h2["cone_80pct_b26"]["scales_beating_rwp"] == "6/6"
    assert h2["cone_80pct_b26"]["winkler_gain_b26_pct"] > 1.0
    assert h2["cone_80pct_b26"]["winkler_gain_vs_cs32_pct"] > 8.0
    assert h2["joint_6scale_energy_score_48h"]["es_skill_b26_pct"] > 1.0
    assert h2["joint_6scale_energy_score_48h"]["es_skill_conf_pct"] > 1.0

    # H3: 2D BP First-Passage monotonic lift across 1:1 -> 1.5:1 -> 2.0:1 & cross-TF 1H/4H/1D
    h3 = data["H3_2d_bp_first_passage_and_wall"]
    fp10 = h3["h1_1h_first_passage_1to1"]["G3_Full_S2D_Plus_MacroP4"]
    fp15 = h3["h1_1h_asymmetric_barriers"]["FP_1.5_to_1_S2D"]
    fp20 = h3["h1_1h_asymmetric_barriers"]["FP_2.0_to_1_S2D"]
    assert 0.59 < fp10["auroc_b26"] < fp15["auroc_b26"] < fp20["auroc_b26"]
    assert fp10["auroc_conf"] > 0.63
    assert h3["cross_tf_4h"]["fp_1sigma"]["S2D_2D_BP"]["auroc_b26"] > 0.59
    assert h3["cross_tf_1d"]["fp_1sigma"]["S2D_2D_BP"]["auroc_b26"] > 0.70
    assert h3["h1_1h_parent_wall_survival"]["B1_RW_Price_Deterministic_Room"]["auroc_b26"] > 0.84

    # H4: Exact CS28_C3 & CS32_F6 parity + CS33_G6_F6_Plus_I2ConeSize new frontier & honest FP-LowDamp refutation
    h4 = data["H4_orthogonal_portfolio_fusion"]
    p = h4["portfolios_1m_mtm"]
    f6, g6 = p["CS32_F6_StochExhaustDamp"], p["CS33_G6_F6_Plus_I2ConeSize"]
    assert abs(p["CS28_C3_Baseline"]["pf40"] - 3.57) < 0.02
    assert abs(f6["pf40"] - 3.82) < 0.02
    assert g6["pf40"] > f6["pf40"] and g6["tot40"] > f6["tot40"] and g6["b26_calmar"] > f6["b26_calmar"]
    assert g6["pos_blocks_of_6"] == 6
    assert p["CS33_G4_F6_Plus_FP_LowDamp"]["b26_calmar"] < f6["b26_calmar"]

    for png in (
        "obs_cs33_h1_true_null_and_mint_consistency.png",
        "obs_cs33_h2_i2_distributional_crps_es_cone.png",
        "obs_cs33_h3_2d_bp_first_passage_and_cross_tf.png",
        "obs_cs33_h4_portfolio_fusion_and_plateau.png",
    ):
        fp = EXP_DIR / "plots" / png
        assert fp.exists() and fp.stat().st_size > 10_000

    rec_txt = (EXP_DIR / "record.md").read_text(encoding="utf-8")
    for tok in ("K-208", "K-209", "K-210", "K-211", "2026-04-01"):
        assert tok in rec_txt

    lin_txt = LINEAGE_PATH.read_text(encoding="utf-8")
    for tok in ("8.1.0", "CS-33 (#246)", "K-208", "K-209", "K-210", "K-211"):
        assert tok in lin_txt
