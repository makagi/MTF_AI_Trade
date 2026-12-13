"""Unit tests verifying MT5 (MQL5) workspace scaffold, gitignore hygiene, link script, and agent spec."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MQL5_ROOT = REPO_ROOT / "mql5" / "MQL5"
LINK_SCRIPT = REPO_ROOT / "mql5" / "scripts" / "link_mt5.ps1"
EXPORTER_SCRIPT = REPO_ROOT / "mql5" / "scripts" / "export_cs06_weights.py"
EXPORTER_CS14_SCRIPT = REPO_ROOT / "mql5" / "scripts" / "export_cs14_weights.py"
SPEC_PATH = REPO_ROOT / "04_IMPLEMENTATION" / "prompts" / "mt5-agent-handoff-spec.md"
GITIGNORE_PATH = REPO_ROOT / ".gitignore"


def test_mql5_symlink_root_folders_and_docs_exist():
    for sub in ("Include", "Indicators", "Experts", "Scripts", "Files"):
        target = MQL5_ROOT / sub / "MTF_AI_Trade"
        assert target.is_dir(), f"Missing MQL5 root directory: {target}"
    assert (REPO_ROOT / "mql5" / "README.md").is_file()
    assert (MQL5_ROOT / "Files" / "MTF_AI_Trade" / "README.md").is_file()


def test_gitignore_excludes_mt5_binaries_and_csv():
    gi = GITIGNORE_PATH.read_text(encoding="utf-8")
    for pattern in ("*.ex5", "*.ex4", "mql5/MQL5/Files/MTF_AI_Trade/*.csv", "mql5/MQL5/Logs/"):
        assert pattern in gi, f"Missing .gitignore pattern: {pattern}"


def test_link_mt5_powershell_ast_parses_cleanly():
    assert LINK_SCRIPT.is_file()
    ps_cmd = (
        "$errors = $null; $tokens = $null; "
        f"[void][System.Management.Automation.Language.Parser]::ParseFile('{LINK_SCRIPT}', [ref]$tokens, [ref]$errors); "
        "if ($errors -and $errors.Count -gt 0) { $errors | ForEach-Object { Write-Error $_.Message }; exit 1 }"
    )
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_cmd],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"PowerShell parse error: {res.stderr or res.stdout}"


def test_mt5_agent_handoff_spec_contains_required_contracts():
    assert SPEC_PATH.is_file()
    txt = SPEC_PATH.read_text(encoding="utf-8")
    for required in (
        "PROMPT-MT5-001",
        "BTCUSD",
        "BTCUSDs",
        "PERIOD_M1",
        "PERIOD_H1",
        "PERIOD_H4",
        "N55 L_swing",
        "h1_vol_z",
        "link_mt5.ps1",
        "2026-04-01",
        "Export_Parity_CSV.mq5",
        "MTF_SA_VisualValidator_EA.mq5",
        "MTF_SA_ReversalTrail_Overlay.mq5",
    ):
        assert required in txt, f"Missing required specification keyword: {required}"


def test_phase4_include_files_and_exporter_exist():
    assert EXPORTER_SCRIPT.is_file(), f"Missing weight exporter script: {EXPORTER_SCRIPT}"
    for rel in (
        "Include/MTF_AI_Trade/Models/LinearScoreLoader.mqh",
        "Include/MTF_AI_Trade/Models/FourLayerScorer.mqh",
        "Include/MTF_AI_Trade/Execution/DailyCoreSignals.mqh",
        "Indicators/MTF_AI_Trade/MTF_SA_ReversalTrail_Overlay.mq5",
        "Indicators/MTF_AI_Trade/MTF_SA_RegimeSubwindow.mq5",
        "Experts/MTF_AI_Trade/MTF_SA_VisualValidator_EA.mq5",
        "Scripts/MTF_AI_Trade/Export_Parity_CSV.mq5",
    ):
        fp = MQL5_ROOT / rel
        assert fp.is_file(), f"Missing MQL5 Phase 4 module: {fp}"


def test_phase4_weight_json_schemas_and_holdout_seal():
    files_dir = MQL5_ROOT / "Files" / "MTF_AI_Trade"
    specs = (
        ("weights_4h_fs5.json", "MODEL_LINEAR_ODD", 5),
        ("weights_1h_volinter.json", "MODEL_LINEAR_ODD", 10),
        ("weights_1m_19f.json", "MODEL_LOGREG", 19),
    )
    for fname, expected_type, expected_dim in specs:
        fp = files_dir / fname
        assert fp.is_file(), f"Missing exported weight JSON: {fp}"
        payload = json.loads(fp.read_text(encoding="utf-8"))
        assert payload["model_type"] == expected_type
        assert payload["holdout_sealed_after"] == "2026-04-01"
        assert payload["train_end_utc"] < "2026-04-01"
        assert isinstance(payload["intercept"], (int, float)) and math.isfinite(payload["intercept"])
        for arr_key in ("features", "mu", "scale", "w"):
            assert len(payload[arr_key]) == expected_dim, f"{fname}:{arr_key} length mismatch"
        for arr_key in ("mu", "scale", "w"):
            assert all(math.isfinite(float(v)) for v in payload[arr_key]), f"{fname}:{arr_key} non-finite"
        assert all(abs(float(s)) > 1e-12 for s in payload["scale"]), f"{fname}: zero scale entry"


def test_phase4b_include_files_and_exporter_exist():
    assert EXPORTER_CS14_SCRIPT.is_file(), f"Missing CS-14 exporter script: {EXPORTER_CS14_SCRIPT}"
    for rel in (
        "Include/MTF_AI_Trade/Features/ScaleFreeContext.mqh",
        "Include/MTF_AI_Trade/Models/IdealInfoScorer.mqh",
        "Include/MTF_AI_Trade/Execution/ParentTideExitEngine.mqh",
    ):
        fp = MQL5_ROOT / rel
        assert fp.is_file(), f"Missing MQL5 Phase 4B module: {fp}"


def test_phase4b_weight_json_schemas_and_feature_parity():
    import importlib.util

    spec = importlib.util.spec_from_file_location("exp_cs14_w", str(EXPORTER_CS14_SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    expected_features = mod.EXPECTED_32F_NAMES
    assert len(expected_features) == 32

    files_dir = MQL5_ROOT / "Files" / "MTF_AI_Trade"
    specs = (
        ("weights_i3_hold.json", "MODEL_LOGREG"),
        ("weights_i4_rev.json", "MODEL_LOGREG"),
        ("weights_i4_exhaust.json", "MODEL_LOGREG"),
        ("weights_i5_eff.json", "MODEL_LINEAR_EVEN"),
    )
    for fname, expected_type in specs:
        fp = files_dir / fname
        assert fp.is_file(), f"Missing Phase 4B exported weight JSON: {fp}"
        payload = json.loads(fp.read_text(encoding="utf-8"))
        assert payload["model_type"] == expected_type
        assert payload["source_experiment"] == "CS-14 (#200)"
        assert payload["holdout_sealed_after"] == "2026-04-01"
        assert payload["train_end_utc"] < "2026-04-01"
        assert payload["features"] == expected_features
        assert isinstance(payload["intercept"], (int, float)) and math.isfinite(payload["intercept"])
        assert isinstance(payload["z_mu"], (int, float)) and math.isfinite(payload["z_mu"])
        assert isinstance(payload["z_sd"], (int, float)) and math.isfinite(payload["z_sd"]) and payload["z_sd"] > 1e-12
        for arr_key in ("mu", "scale", "w"):
            assert len(payload[arr_key]) == 32, f"{fname}:{arr_key} length mismatch"
            assert all(math.isfinite(float(v)) for v in payload[arr_key]), f"{fname}:{arr_key} non-finite"
        assert all(abs(float(s)) > 1e-12 for s in payload["scale"]), f"{fname}: zero scale entry"


def test_phase4b_ea_safety_lock_and_tester_files():
    ea_txt = (MQL5_ROOT / "Experts" / "MTF_AI_Trade" / "MTF_SA_VisualValidator_EA.mq5").read_text(encoding="utf-8")
    assert "input bool              InpDryRunVisualOnly          = true;" in ea_txt
    assert "<MTF_AI_Trade/Models/IdealInfoScorer.mqh>" in ea_txt
    assert "<MTF_AI_Trade/Execution/ParentTideExitEngine.mqh>" in ea_txt
    for w_json in (
        "weights_4h_fs5.json",
        "weights_1h_volinter.json",
        "weights_1m_19f.json",
        "weights_i3_hold.json",
        "weights_i4_rev.json",
        "weights_i4_exhaust.json",
        "weights_i5_eff.json",
    ):
        assert w_json in ea_txt, f"Missing #property tester_file or input for {w_json} in EA"

