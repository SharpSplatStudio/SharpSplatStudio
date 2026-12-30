@echo off
setlocal
cd /d "%~dp0"
title Converting models for SharpSplatStudio

echo ============================================================
echo  Converting Apple SHARP model for SharpSplatStudio
echo  One-time step. Takes ~15 minutes, downloads ~1 GB and
echo  needs ~6 GB free disk space while running.
echo  Do not close this window.
echo ============================================================
echo.

set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul
if errorlevel 1 (
  echo Installing uv ^(Python package manager^)...
  powershell -ExecutionPolicy ByPass -NoProfile -Command "irm https://astral.sh/uv/install.ps1 | iex"
)
where uv >nul 2>nul
if errorlevel 1 (
  echo ERROR: failed to install uv. Close this window and run the script again.
  pause
  exit /b 1
)

set "TMPDIR=%~dp0.convert_tmp"
if not exist "%TMPDIR%" mkdir "%TMPDIR%"
rem Isolated uv cache: removed with the temp folder without touching other projects.
set "UV_CACHE_DIR=%TMPDIR%\uv-cache"

echo [1/4] Setting up temporary Python environment with CPU-only PyTorch...
if not exist ".venv_convert\Scripts\python.exe" (
  uv venv .venv_convert --python 3.13
  if errorlevel 1 goto fail
)
uv pip install --python .venv_convert\Scripts\python.exe torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto fail

echo [2/4] Downloading Apple ml-sharp source...
if not exist "%TMPDIR%\ml-sharp\pyproject.toml" (
  powershell -NoProfile -Command "$ErrorActionPreference='Stop'; Invoke-WebRequest https://github.com/apple/ml-sharp/archive/aed6527499ef1cba3b54c18d49a870f25947190.zip -OutFile '%TMPDIR%\ml-sharp.zip'; Expand-Archive '%TMPDIR%\ml-sharp.zip' -DestinationPath '%TMPDIR%' -Force; Rename-Item '%TMPDIR%\ml-sharp-aed6527499ef1cba3b54c18d49a870f25947190' ml-sharp; Remove-Item '%TMPDIR%\ml-sharp.zip'"
  if errorlevel 1 goto fail
)

echo [3/4] Installing ml-sharp and ONNX conversion tools...
rem --no-deps skips gsplat (not needed for export). Relative path avoids '#' in uv path parsing.
uv pip install --python .venv_convert\Scripts\python.exe --no-deps .\.convert_tmp\ml-sharp
if errorlevel 1 goto fail
uv pip install --python .venv_convert\Scripts\python.exe -r tools\requirements_convert.txt
if errorlevel 1 goto fail

echo [4/4] Converting and validating the model...
.venv_convert\Scripts\python.exe -X utf8 tools\convert_sharp.py %*
if errorlevel 1 goto fail

echo.
echo Cleaning up temporary Python environment...
rmdir /s /q .venv_convert
rmdir /s /q "%TMPDIR%"
echo.
echo ============================================================
echo  Done. You can now launch SharpSplatStudio.
echo ============================================================
pause
exit /b 0

:fail
echo.
echo ERROR during conversion. Temporary files were preserved for inspection.
pause
exit /b 1
