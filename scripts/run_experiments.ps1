# Run the full ablation study sequentially and log each run.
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
$epochs = 20
$size = 256
$batch = 16

$configs = @(
    @{ Name = 'baseline';      Args = @() },
    @{ Name = 'cbam';          Args = @('--use-cbam') },
    @{ Name = 'aspp';          Args = @('--use-aspp') },
    @{ Name = 'full_ce';       Args = @('--use-cbam', '--use-aspp') },
    @{ Name = 'full_cedice';   Args = @('--use-cbam', '--use-aspp', '--loss', 'ce_dice') }
)

foreach ($c in $configs) {
    $out = "runs\$($c.Name)"
    $hist = Join-Path $out 'history.csv'
    if ((Test-Path -LiteralPath $hist) -and ((Get-Content -LiteralPath $hist).Count - 1 -ge $epochs)) {
        "=== SKIP $($c.Name) (already $epochs epochs) ==="
        continue
    }
    if (Test-Path -LiteralPath $out) { Remove-Item -LiteralPath $out -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $out | Out-Null
    $log = Join-Path $out 'train.log'
    "=== START $($c.Name) $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" | Set-Content -LiteralPath $log -Encoding utf8
    $pargs = @('-m', 'src.train', '--data-dir', $data, '--out-dir', $out,
               '--arch', 'unet_resnet34', '--epochs', "$epochs",
               '--batch-size', "$batch", '--size', "$size",
               '--num-workers', '4', '--lr', '1e-4') + $c.Args
    & $vpy @pargs *>> $log
    "=== END $($c.Name) exit=$LASTEXITCODE $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" | Add-Content -LiteralPath $log -Encoding utf8
}
'ALL-EXPERIMENTS-DONE' | Set-Content -LiteralPath 'runs\experiments_done.txt' -Encoding utf8
'EXPERIMENTS-FINISHED'
