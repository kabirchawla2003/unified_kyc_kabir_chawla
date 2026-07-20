param(
    [Parameter(Position=0)]
    [string]$InputPath = "unified.coco\test",
    [string]$OutputPath = "artifacts\inference",
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$env:CUDA_VISIBLE_DEVICES = "-1"

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    $versions = @("3.12", "3.11", "3.10", "3.9")
    foreach ($version in $versions) {
        & py "-$version" -c "import sys" 2>$null
        if ($LASTEXITCODE -eq 0) { & py "-$version" -m venv .venv; break }
    }
}
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    throw "Install Python 3.9-3.12 (64-bit), then rerun this script."
}
$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not $SkipInstall) {
    & $Python -m pip install --upgrade pip
    & $Python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    & $Python -m pip install -r requirements-final.txt
}
& $Python inference.py $InputPath --checkpoint final_fasterrcnn_convnext_tiny_epoch8.pt --output $OutputPath
