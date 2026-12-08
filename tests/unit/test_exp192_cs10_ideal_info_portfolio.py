"""Unit & archived-invariant regression tests for CS-10 (Issue #192)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "192-cs10-ideal-info-portfolio-integration"


def _load_exp192():
    spec = importlib.util.spec_from_file_location("exp192_run", str(EXP_DIR / "run.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_archived_cs10_metrics_invariants_mor_and_plots() -> None:
    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["issue"] == 192
    assert metrics["holdout_sealed_after"] == "2026-04-01"
    assert metrics["max_1m_mtm_align_err"] < 1e-4

    inv = metrics["invariants"]
    assert inv["signal_causality_max_diff"] == 0.0
    assert inv["strategy_causality_max_diff"] == 0.0
    for sig_name, err in inv["signal_dual_sym_errs"].items():
        assert err < 1e-10, f"Signal dual-symmetry error exceeded on {sig_name}: {err}"

    assert len(inv["strategy_dual_symmetry"]) == 16
    for strat_name, info in inv["strategy_dual_symmetry"].items():
        assert info["exact_flip"] is True, f"Dual-symmetry flip failed on {strat_name}"
        assert info["max_weight_diff"] < 1e-10, f"Dual-symmetry weight diff failed on {strat_name}"

    strats = metrics["strategies"]
    p3 = strats["CS10_P3_Unified_C1I4_S1_R3Cliff50"]
    assert p3["mtm_calmar"] == 4.37
    assert p3["mtm_mdd"] == -50.41
    assert p3["b26_oos"]["calmar"] == 1.87

    r3_tr = strats["CS10_R3_I4_TrailTight"]
    assert r3_tr["full_60bps"]["tot"] > 0.0
    assert r3_tr["mtm_calmar"] == 1.41

    assert len(metrics["plateau_4x4"]) == 16

    for fname in (
        "obs_cs10_i3_i4_i5_sleeve_ablation.png",
        "obs_cs10_portfolio_frontier_and_plateau.png",
        "obs_cs10_hazard_sizing_and_exit_cases.png",
    ):
        assert (EXP_DIR / "plots" / fname).is_file(), f"Missing plot {fname}"

    obs = yaml.safe_load((EXP_DIR / "review" / "observations.yaml").read_text(encoding="utf-8"))
    assert len(obs["cases"]) == 10
    for c in obs["cases"]:
        assert c["stage_a_call"] in {"long", "skip"}
        assert str(c["stage_a_rationale"]).strip()
        assert str(c["stage_b_comment"]).strip()
        assert str(c["revealed_label"]).strip()
    assert obs["summary"]["stage_a_accuracy_score"] is not None
    assert len(obs["summary"]["candidate_hypotheses"]) >= 3


def test_causal_expanding_z_and_quarterly_scores_strict_causality() -> None:
    mod = _load_exp192()
    rng = np.random.default_rng(192)
    n = 1600
    x = rng.normal(0.0, 1.0, size=(n, 5))
    score = 0.7 * x[:, 0] - 0.4 * x[:, 1] + rng.normal(0.0, 0.5, size=n)
    y_bin = np.where(score > 0.0, 1.0, 0.0)

    cut = 1200
    x_fut = x.copy()
    y_fut = y_bin.copy()
    x_fut[cut:] = x_fut[cut:] * -3.5 + 4.0
    y_fut[cut:] = 1.0 - y_fut[cut:]

    p_a = mod._causal_quarterly_even_scores(
        x, y_bin, kind="clf_even", hor=42, conf_arr=None,
        min_bar=300, refit_step=250, purge=42, min_train_n=100, l2=15.0,
    )
    p_b = mod._causal_quarterly_even_scores(
        x_fut, y_fut, kind="clf_even", hor=42, conf_arr=None,
        min_bar=300, refit_step=250, purge=42, min_train_n=100, l2=15.0,
    )
    assert np.nanmax(np.abs(p_a[:cut] - p_b[:cut])) == 0.0

    z_a = mod._expanding_causal_z(p_a, min_samples=120, clip_abs=3.0)
    z_b = mod._expanding_causal_z(p_b, min_samples=120, clip_abs=3.0)
    assert np.max(np.abs(z_a[:cut] - z_b[:cut])) == 0.0
    assert np.max(np.abs(z_a)) <= 3.0 + 1e-12
