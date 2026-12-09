# Install the pre-push hook that runs the prose check.
#
#   .\scripts\install_hooks.ps1
#
# The hook warns, it does not block: heuristics misfire on Vietnamese docs.

$ErrorActionPreference = "Stop"

$repo = Split-Path -Parent $PSScriptRoot
$hooks = Join-Path $repo ".git\hooks"
$hook = Join-Path $hooks "pre-push"

if (-not (Test-Path $hooks)) {
    Write-Host "No .git\hooks in $repo; is this a git repo?" -ForegroundColor Yellow
    exit 1
}

$content = @'
#!/bin/sh
# Warn about prose that reads like generated filler. Does not block the push.
cd "$(dirname "$0")/../.." || exit 0
PY=".venv/Scripts/python.exe"
[ -x "$PY" ] || exit 0
"$PY" scripts/human_check.py || true
'@

Set-Content -Path $hook -Value $content -Encoding utf8 -NoNewline
# Rewrite without BOM: a UTF-8 BOM breaks the shebang and the hook never runs.
[System.IO.File]::WriteAllText($hook, $content, (New-Object System.Text.UTF8Encoding($false)))
Write-Host "installed $hook" -ForegroundColor Green
Write-Host "It runs scripts/human_check.py before every push."
