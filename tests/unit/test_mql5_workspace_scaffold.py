"""Unit tests verifying MT5 (MQL5) workspace scaffold, gitignore hygiene, link script, and agent spec."""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MQL5_ROOT = REPO_ROOT / "mql5" / "MQL5"
LINK_SCRIPT = REPO_ROOT / "mql5" / "scripts" / "link_mt5.ps1"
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
