@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Python environment missing. See docs\SIDEVISION-KO.md
  pause
  exit /b 1
)
set PYTHONUTF8=1
set YOLO_CONFIG_DIR=%CD%\sidevision-data\config
set YOLO_AUTOINSTALL=False
".venv\Scripts\python.exe" -m tools.sidevision ui
if errorlevel 1 pause
