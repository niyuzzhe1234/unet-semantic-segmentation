# Evaluate all trained checkpoints on the VOC val split and save JSON results.
# Optional environment overrides: UNET_PY (python path), UNET_DATA_DIR (VOC data dir).
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$vpy = $env:UNET_PY
if (-not $vpy) {
    if (Test-Path '.venv\Scripts\python.exe') { $vpy = '.venv\Scripts\python.exe' } else { $vpy = 'python' }
}
$data = $env:UNET_DATA_DIR
if (-not $data) { $data = 'data/voc' }
New-Item -ItemType Directory -Force -Path 'results\eval' | Out-Null
foreach ($n in @('baseline', 'cbam', 'aspp', 'full_ce', 'full_cedice')) {
    $ckpt = "runs\$n\best.pth"
    if (Test-Path -LiteralPath $ckpt) {
        "=== evaluate $n ==="
        & $vpy -m src.evaluate --data-dir $data --checkpoint $ckpt `
            --out-json "results\eval\$n.json" 2>&1 | Select-Object -Last 4
    } else {
        "missing checkpoint: $ckpt"
    }
}
'EVAL-DONE'
