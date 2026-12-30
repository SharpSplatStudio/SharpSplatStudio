param(
  [Parameter(Mandatory = $true)][string]$Base,
  [string]$LibraryDir = '',
  [switch]$SkipModels
)

$ErrorActionPreference = 'Stop'
$Base = (Resolve-Path $Base).Path
Set-Location -LiteralPath $Base
$Host.UI.RawUI.WindowTitle = 'SharpSplatStudio Setup'

function Fail([string]$Message) {
  Write-Host ''
  Write-Host "ERROR: $Message" -ForegroundColor Red
  Write-Host 'Press Enter to close...'
  Read-Host | Out-Null
  exit 1
}

Write-Host '============================================================'
Write-Host '  SharpSplatStudio Setup'
Write-Host '  Setting up Python runtime, GPU acceleration, and models.'
Write-Host '============================================================'
Write-Host ''

# 1. Ensure uv is installed
$env:PATH = "$env:USERPROFILE\.local\bin;$env:LOCALAPPDATA\Programs\uv;$env:PATH"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  Write-Host '[1/4] Installing uv (Python package manager)...'
  try {
    Invoke-RestMethod 'https://astral.sh/uv/install.ps1' | Invoke-Expression
  } catch {
    Fail "Could not install uv: $_"
  }
  $env:PATH = "$env:USERPROFILE\.local\bin;$env:LOCALAPPDATA\Programs\uv;$env:PATH"
  if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Fail 'uv was installed but not found on PATH. Re-run the installer.'
  }
} else {
  Write-Host '[1/4] uv is already installed.'
}

# 2. Create Python 3.13 virtual environment & install core dependencies
Write-Host '[2/4] Preparing Python 3.13 runtime and app dependencies...'
$py = Join-Path $Base '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) {
  & uv venv .venv --python 3.13
  if ($LASTEXITCODE -ne 0) { Fail 'Failed to create Python 3.13 virtual environment.' }
}
if (Test-Path -LiteralPath (Join-Path $Base '.venv\Lib\site-packages\torch')) {
  & uv pip uninstall --python $py torch torchvision sharp 2>$null
}
if (Get-ChildItem -Path (Join-Path $Base '.venv\Lib\site-packages') -Filter 'onnxruntime-*.dist-info' -ErrorAction SilentlyContinue) {
  & uv pip uninstall --python $py onnxruntime 2>$null
}
& uv pip install --python $py -r 'app\requirements.txt'
if ($LASTEXITCODE -ne 0) { Fail 'Failed to install app dependencies.' }

# 3. Auto-detect NVIDIA GPU and install TensorRT RTX (fallback cleanly to DirectML/CPU)
Write-Host '[3/4] Detecting GPU backend...'
$gpus = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Name)
foreach ($g in $gpus) { Write-Host "      - $g" }
$hasNvidia = $gpus | Where-Object { $_ -like '*NVIDIA*' }
if ($hasNvidia) {
  Write-Host '      NVIDIA GPU detected. Installing TensorRT RTX acceleration...'
  $trtCheck = 'import onnxruntime as o, onnxruntime_ep_nv_tensorrt_rtx as t; o.register_execution_provider_library(t.get_ep_name(), t.get_library_path()); assert any(d.ep_name == t.get_ep_name() for d in o.get_ep_devices())'
  & uv pip install --python $py onnxruntime-ep-nv-tensorrt-rtx==0.5.1 onnxruntime-ep-nv-tensorrt-rtx-cu13==0.5.1
  if ($LASTEXITCODE -eq 0) {
    & $py -c $trtCheck 2>$null
  }
  if ($LASTEXITCODE -ne 0) {
    Write-Host '      CUDA 13 driver not available; trying CUDA 12...'
    & uv pip uninstall --python $py onnxruntime-ep-nv-tensorrt-rtx onnxruntime-ep-nv-tensorrt-rtx-cu13 2>$null
    & uv pip install --python $py onnxruntime-ep-nv-tensorrt-rtx-cu12
    if ($LASTEXITCODE -eq 0) {
      & $py -c $trtCheck 2>$null
    }
    if ($LASTEXITCODE -ne 0) {
      Write-Host '      TensorRT not supported on this GPU/driver; DirectML will be used automatically.'
    }
  }
} else {
  Write-Host '      No NVIDIA GPU detected; DirectML / CPU will be used automatically.'
}

# 4. Download pre-converted ONNX FP16 models from Hugging Face
if ($SkipModels) {
  Write-Host '[4/4] Skipping model download (you can download them anytime inside SharpSplatStudio).'
} else {
  Write-Host '[4/4] Downloading ONNX FP16 models from Hugging Face (~1.5 GB)...'
  & $py 'app\engine.py' --download-models
  if ($LASTEXITCODE -ne 0) {
    Fail 'Model download failed. You can retry inside SharpSplatStudio (Motor de calculo -> Descargar modelos).'
  }
}

Write-Host ''
if ($LibraryDir) {
  $defaultLib = Join-Path $Base 'library'
  if (-not (Test-Path -LiteralPath $LibraryDir)) {
    New-Item -ItemType Directory -Path $LibraryDir -Force | Out-Null
  }
  if ($LibraryDir.TrimEnd('\') -ine $defaultLib.TrimEnd('\')) {
    & $py -c "import json, sys; from pathlib import Path; p=Path(sys.argv[1]); d=json.loads(p.read_text('utf-8-sig')) if p.exists() else {}; d['library_dir']=sys.argv[2]; p.write_text(json.dumps(d, indent=1), encoding='utf-8')" (Join-Path $Base 'settings.json') $LibraryDir
    Write-Host "Library folder configured: $LibraryDir"
  }
}
Write-Host 'SharpSplatStudio setup completed successfully!' -ForegroundColor Green
exit 0
