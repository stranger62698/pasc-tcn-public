param(
    [string]$Python = "python",
    [int]$ChunkSize = 20000,
    [int]$BatchSize = 2048,
    [double]$LowConfidence = 0.60
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
& $Python scripts\run_full_area_prediction.py `
  --chunk-size $ChunkSize `
  --batch-size $BatchSize `
  --low-confidence $LowConfidence
