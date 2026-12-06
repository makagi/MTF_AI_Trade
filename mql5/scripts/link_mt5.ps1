<#
.SYNOPSIS
    Manage NTFS Junction or Directory Symbolic Links between an MT5 Terminal Data
    Folder (MQL5/*) and this repository's mql5/MQL5/*/MTF_AI_Trade directories.

.DESCRIPTION
    Keeps all MQL5 source files tracked under <RepoRoot>\mql5\MQL5\ so edits are always
    made in the repository while MetaEditor / MetaTrader 5 sees them natively under:
      - MQL5\Include\MTF_AI_Trade
      - MQL5\Indicators\MTF_AI_Trade
      - MQL5\Experts\MTF_AI_Trade
      - MQL5\Scripts\MTF_AI_Trade
      - MQL5\Files\MTF_AI_Trade

.EXAMPLE
    .\mql5\scripts\link_mt5.ps1 -Action Status
    .\mql5\scripts\link_mt5.ps1 -Action Link
    .\mql5\scripts\link_mt5.ps1 -Action Unlink
#>

[CmdletBinding()]
param(
    [ValidateSet("Link", "Unlink", "Status")]
    [string]$Action = "Status",

    [string]$TerminalDataDir = "",

    [ValidateSet("Junction", "SymLink")]
    [string]$LinkType = "Junction",

    [switch]$Force
)

$ErrorActionPreference = "Stop"

$RepoMql5Root = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\MQL5"))
if (-not (Test-Path -LiteralPath $RepoMql5Root)) {
    throw "Repository MQL5 root not found: $RepoMql5Root"
}

function Resolve-Mt5TerminalDir {
    param([string]$ExplicitDir)

    if (-not [string]::IsNullOrWhiteSpace($ExplicitDir)) {
        $resolved = [System.IO.Path]::GetFullPath($ExplicitDir)
        if (-not (Test-Path -LiteralPath (Join-Path $resolved "MQL5"))) {
            throw "Specified -TerminalDataDir does not contain MQL5\: $resolved"
        }
        return $resolved
    }

    $terminalsBase = Join-Path $env:APPDATA "MetaQuotes\Terminal"
    if (-not (Test-Path -LiteralPath $terminalsBase)) {
        throw "MetaQuotes Terminal directory not found: $terminalsBase. Pass -TerminalDataDir explicitly."
    }

    $candidates = Get-ChildItem -LiteralPath $terminalsBase -Directory | Where-Object {
        Test-Path -LiteralPath (Join-Path $_.FullName "MQL5")
    }

    if ($candidates.Count -eq 1) {
        return $candidates[0].FullName
    }
    if ($candidates.Count -eq 0) {
        throw "No MT5 terminal data folder containing MQL5\ found under $terminalsBase. Pass -TerminalDataDir explicitly."
    }

    $listing = ($candidates | ForEach-Object {
        $oriPath = Join-Path $_.FullName "origin.txt"
        $ori = if (Test-Path -LiteralPath $oriPath) { (Get-Content -LiteralPath $oriPath -Raw).Trim() } else { "unknown" }
        "  - $($_.FullName) (origin: $ori)"
    }) -join [Environment]::NewLine
    throw "Multiple MT5 terminal data folders found. Pass -TerminalDataDir explicitly:`n$listing"
}

function Get-ReparseTarget {
    param([System.IO.DirectoryInfo]$DirInfo)
    if ($null -eq $DirInfo) { return "" }
    try {
        if ($DirInfo.PSObject.Properties.Match("LinkTarget").Count -gt 0 -and -not [string]::IsNullOrWhiteSpace($DirInfo.LinkTarget)) {
            return $DirInfo.LinkTarget
        }
        if ($DirInfo.PSObject.Properties.Match("Target").Count -gt 0 -and $DirInfo.Target) {
            return ($DirInfo.Target -join "; ")
        }
    } catch {
        return ""
    }
    return ""
}

$resolvedTerminal = Resolve-Mt5TerminalDir -ExplicitDir $TerminalDataDir
$mt5Mql5Dir = Join-Path $resolvedTerminal "MQL5"
$folders = @("Include", "Indicators", "Experts", "Scripts", "Files")

Write-Host "MT5 Terminal : $resolvedTerminal"
Write-Host "Repo MQL5    : $RepoMql5Root"
Write-Host "Action       : $Action (LinkType=$LinkType)"
Write-Host ""

$rows = @()

foreach ($sub in $folders) {
    $targetDir = Join-Path $RepoMql5Root "$sub\MTF_AI_Trade"
    $parentDir = Join-Path $mt5Mql5Dir $sub
    $linkPath = Join-Path $parentDir "MTF_AI_Trade"

    if (-not (Test-Path -LiteralPath $targetDir)) {
        throw "Missing repository target directory: $targetDir"
    }

    $exists = Test-Path -LiteralPath $linkPath
    $isReparse = $false
    $existingTarget = ""
    if ($exists) {
        $item = Get-Item -LiteralPath $linkPath -Force
        $isReparse = [bool]($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint)
        if ($isReparse) {
            $existingTarget = Get-ReparseTarget -DirInfo $item
        }
    }

    if ($Action -eq "Status") {
        $state = if (-not $exists) {
            "Missing"
        } elseif ($isReparse) {
            if (Test-Path -LiteralPath $linkPath) { "Linked" } else { "Broken" }
        } else {
            "RealDir"
        }
        $rows += [PSCustomObject]@{
            Folder = $sub
            State  = $state
            Link   = $linkPath
            Target = $existingTarget
        }
        continue
    }

    if ($Action -eq "Unlink") {
        if (-not $exists) {
            $rows += [PSCustomObject]@{ Folder = $sub; State = "AlreadyAbsent"; Link = $linkPath; Target = "" }
            continue
        }
        if (-not $isReparse) {
            throw "Refusing to delete non-link directory during Unlink: $linkPath"
        }
        # Delete ONLY the reparse point directory entry; never recurse into target.
        [System.IO.Directory]::Delete($linkPath)
        $rows += [PSCustomObject]@{ Folder = $sub; State = "Unlinked"; Link = $linkPath; Target = "" }
        continue
    }

    # Action == Link
    if (-not (Test-Path -LiteralPath $parentDir)) {
        New-Item -ItemType Directory -Force -Path $parentDir | Out-Null
    }

    if ($exists) {
        if ($isReparse) {
            $normExisting = if ($existingTarget) { [System.IO.Path]::GetFullPath($existingTarget) } else { "" }
            $normDesired = [System.IO.Path]::GetFullPath($targetDir)
            if ($normExisting -ieq $normDesired) {
                $rows += [PSCustomObject]@{ Folder = $sub; State = "AlreadyLinked"; Link = $linkPath; Target = $targetDir }
                continue
            }
            if (-not $Force) {
                throw "Link already points elsewhere ($existingTarget -> expected $targetDir). Pass -Force to replace."
            }
            [System.IO.Directory]::Delete($linkPath)
        } else {
            if (-not $Force) {
                throw "Non-link directory exists at $linkPath. Back up or pass -Force to replace."
            }
            Remove-Item -LiteralPath $linkPath -Recurse -Force
        }
    }

    $flag = if ($LinkType -eq "SymLink") { "/D" } else { "/J" }
    $cmdOut = cmd /c mklink $flag "`"$linkPath`"" "`"$targetDir`"" 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "mklink $flag failed for $linkPath -> $targetDir : $cmdOut"
    }
    $rows += [PSCustomObject]@{ Folder = $sub; State = "Linked"; Link = $linkPath; Target = $targetDir }
}

$rows | Format-Table -AutoSize
