param(
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
& $Python "$ProjectRoot\scripts\run_baseline_radar_figures.py"
exit $LASTEXITCODE
