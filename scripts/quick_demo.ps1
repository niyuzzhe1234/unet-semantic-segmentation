# Windows 一键体验演示：创建虚拟环境 -> 安装依赖 -> 下载权重 -> 启动 Gradio。
# 用法（在项目根目录打开 PowerShell）：
#   powershell -ExecutionPolicy Bypass -File scripts\quick_demo.ps1
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$python = 'python'
try { & $python --version | Out-Null } catch { throw '未找到 Python，请先安装 Python 3.10 或以上版本' }

if (-not (Test-Path '.venv\Scripts\python.exe')) {
    Write-Host '[1/4] 创建虚拟环境 .venv ...'
    & $python -m venv .venv
}
$vpy = '.\.venv\Scripts\python.exe'

Write-Host '[2/4] 安装依赖（首次需要几分钟）...'
& $vpy -m pip install --upgrade pip
& $vpy -m pip install -r requirements.txt

$ckpt = 'runs\full_cedice\best.pth'
if (-not (Test-Path $ckpt)) {
    Write-Host '[3/4] 下载预训练权重 full_cedice_best.pth（约 107MB）...'
    New-Item -ItemType Directory -Force -Path 'runs\full_cedice' | Out-Null
    Invoke-WebRequest -Uri 'https://github.com/niyuzzhe1234/unet-semantic-segmentation/releases/download/v1.0/full_cedice_best.pth' -OutFile $ckpt
} else {
    Write-Host '[3/4] 权重已存在，跳过下载'
}

Write-Host '[4/4] 启动 Gradio 演示 ...'
& $vpy app.py --checkpoint $ckpt
