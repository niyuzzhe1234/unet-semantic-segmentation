# Evaluate all trained checkpoints on the VOC val split and save JSON results.
$ErrorActionPreference = 'Continue'
$vpy = 'D:\AI\venvs\seg\Scripts\python.exe'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
New-Item -ItemType Directory -Force -Path 'results\eval' | Out-Null
foreach ($n in @('baseline', 'cbam', 'aspp', 'full_ce', 'full_cedice')) {
    $ckpt = "runs\$n\best.pth"
    if (Test-Path -LiteralPath $ckpt) {
        "=== evaluate $n ==="
        & $vpy -m src.evaluate --data-dir 'D:\AI\data\voc' --checkpoint $ckpt `
            --out-json "results\eval\$n.json" 2>&1 | Select-Object -Last 4
    } else {
        "missing checkpoint: $ckpt"
    }
}
'EVAL-DONE'
