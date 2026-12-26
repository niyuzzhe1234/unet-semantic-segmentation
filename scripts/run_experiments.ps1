# Run the full ablation study sequentially and log each run.
$ErrorActionPreference = 'Continue'
$vpy = 'D:\AI\venvs\seg\Scripts\python.exe'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$data = 'D:\AI\data\voc'
$epochs = 20
$size = 256
$batch = 16
$env:TORCH_HOME = 'D:\AI\torch_cache'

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
