param(
    [string]$Python = ".venv\Scripts\python.exe",
    [string]$Index = "https://repo.amd.com/rocm/whl/gfx120X-all/",
    [string]$Torch = "2.11.0+rocm7.13.0",
    [string]$Vision = "0.26.0+rocm7.13.0"
)
$ErrorActionPreference = "Stop"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Error "uv is not installed: https://docs.astral.sh/uv/"
}
if (-not (Test-Path $Python)) {
    Write-Error "no Python at $Python"
}

# AMD's index also serves older numpy and pillow builds, so every package already installed is pinned. setuptools
# stays free because these torch builds require setuptools<82.
$constraints = New-TemporaryFile
try {
    $installed = uv pip freeze --python $Python
    if ($LASTEXITCODE -ne 0) {
        Write-Error "uv pip freeze failed"
    }
    $pinned = $installed | Where-Object { $_ -notmatch '^(-e |entify[ =@]|setuptools==|torch==|torchvision==|rocm)' }
    if (-not $pinned) {
        Write-Error "no installed packages to pin, install entify first: uv pip install -e ."
    }
    $pinned | Set-Content -Encoding ascii $constraints
    uv pip install --python $Python --extra-index-url $Index --index-strategy unsafe-best-match -c $constraints `
        "torch==$Torch" "torchvision==$Vision" onnx onnxruntime onnxscript
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
    & $Python -c "import torch; print('torch', torch.__version__, 'GPU available:', torch.cuda.is_available())"
}
finally {
    Remove-Item $constraints
}
