@echo off
setlocal
cd /d "%~dp0"
title Installing SharpSplatStudio

echo ============================================================
echo  Installing SharpSplatStudio
echo  This takes a few minutes. Do not close this window.
echo  You only need to run this once.
echo ============================================================
echo.

set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul
if errorlevel 1 (
  echo [1/5] Installing uv ^(Python package manager^)...
  powershell -ExecutionPolicy ByPass -NoProfile -Command "irm https://astral.sh/uv/install.ps1 | iex"
)
where uv >nul 2>nul
if errorlevel 1 (
  echo ERROR: failed to install uv. Close this window and run the script again.
  pause
  exit /b 1
)

echo [2/5] Setting up Python 3.13...
if not exist ".venv\Scripts\python.exe" (
  uv venv .venv --python 3.13
  if errorlevel 1 goto fail
)
set "PY=.venv\Scripts\python.exe"
rem Remove legacy PyTorch/ml-sharp packages if upgrading from v0.1.
if exist ".venv\Lib\site-packages\torch" uv pip uninstall --python %PY% torch torchvision sharp
rem onnxruntime and onnxruntime-directml cannot coexist: keep only directml (includes CPU).
if exist ".venv\Lib\site-packages\onnxruntime-*.dist-info" uv pip uninstall --python %PY% onnxruntime

echo [3/5] Installing app dependencies ^(CPU and DirectML GPU^)...
uv pip install --python %PY% -r app\requirements.txt
if errorlevel 1 goto fail

echo [4/5] GPUs detected on this PC:
powershell -NoProfile -Command "Get-CimInstance Win32_VideoController | ForEach-Object { '      - ' + $_.Name }"
set "NVIDIA="
powershell -NoProfile -Command "if (Get-CimInstance Win32_VideoController | Where-Object Name -like '*NVIDIA*') { exit 0 } else { exit 1 }"
if not errorlevel 1 set "NVIDIA=1"
if not defined NVIDIA (
  echo       No NVIDIA GPU detected: TensorRT is not needed.
  goto shortcuts
)
echo.
echo       NVIDIA GPU detected. TensorRT is the fastest backend on RTX GPUs
echo       ^(20-series or newer^), requiring ~250 MB extra disk space.
choice /m "      Download TensorRT"
if errorlevel 2 goto shortcuts
set "TRT_CHECK=import onnxruntime as o, onnxruntime_ep_nv_tensorrt_rtx as t; o.register_execution_provider_library(t.get_ep_name(), t.get_library_path()); assert any(d.ep_name == t.get_ep_name() for d in o.get_ep_devices())"
uv pip install --python %PY% onnxruntime-ep-nv-tensorrt-rtx==0.5.1 onnxruntime-ep-nv-tensorrt-rtx-cu13==0.5.1
if errorlevel 1 goto fail
%PY% -c "%TRT_CHECK%" >nul 2>nul
if errorlevel 1 (
  echo       TensorRT for CUDA 13 is not supported by this driver; trying CUDA 12...
  uv pip uninstall --python %PY% onnxruntime-ep-nv-tensorrt-rtx onnxruntime-ep-nv-tensorrt-rtx-cu13
  uv pip install --python %PY% onnxruntime-ep-nv-tensorrt-rtx-cu12
  if errorlevel 1 goto fail
  %PY% -c "%TRT_CHECK%" >nul 2>nul
  if errorlevel 1 echo       TensorRT is not supported on this GPU ^(requires RTX and up-to-date driver^). DirectML will be used.
)

:shortcuts
echo [5/5] Creating shortcuts...
powershell -ExecutionPolicy ByPass -NoProfile -File "app\create_shortcuts.ps1" -Base "%~dp0."

echo.
echo Compute backends available on this PC ^(switch or benchmark inside the app^):
%PY% -c "import sys; sys.path.insert(0, 'app'); import engine; [print('      -', o['name'].replace(chr(183), '-')) for o in engine.compute_options()]" 2>nul

set "MODEL_FAIL="
set "NEED_MODELS="
if not exist "models\sharp_fp16.onnx" set "NEED_MODELS=1"
if not exist "models\da360_fp16.onnx" set "NEED_MODELS=1"
if not exist "models\geocalib_fp16.onnx" set "NEED_MODELS=1"
if defined NEED_MODELS (
  echo.
  echo Some pre-converted ONNX FP16 models are missing in models\.
  echo   - Recommended: download from Hugging Face ^(~1.5 GB, takes ~1 min, no PyTorch^).
  echo   - Alternative: convert locally later with "Convert Models.bat".
  choice /m "Download the pre-converted models now"
  if not errorlevel 2 (
    %PY% app\engine.py --download-models
    if errorlevel 1 set "MODEL_FAIL=1"
  )
)

echo.
echo ============================================================
if defined MODEL_FAIL (
  echo  App installed, but downloading the models failed.
  echo  Re-run this installer, use "Descargar modelos" inside the app,
  echo  or run "Convert Models.bat" before opening SharpSplatStudio.
) else if not exist "models\sharp_fp16.onnx" (
  echo  App installed, but models\sharp_fp16.onnx is missing.
  echo  You can download it from inside the app ^(Motor de calculo^)
  echo  or run "Install SharpSplatStudio.bat" / "Convert Models.bat".
) else (
  echo  Done. Open "SharpSplatStudio" from your Desktop or Start Menu.
)
echo ============================================================
pause
exit /b 0

:fail
echo.
echo ERROR during installation. Check the output above.
pause
exit /b 1
