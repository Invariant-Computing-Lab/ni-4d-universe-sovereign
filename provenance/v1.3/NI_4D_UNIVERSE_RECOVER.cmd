@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
set "PY=%USERPROFILE%\Downloads\NI_V5_MODAL_TEK_PAKET\.venv\Scripts\python.exe"
if not exist "%PY%" (
 echo Existing Python not found.
 pause
 exit /b 1
)
"%PY%" -B "%~dp0launch_pure_core.py" --recover
if errorlevel 1 (
 echo Recovery unavailable. No GPU call started.
 pause
 exit /b 1
)
pause
exit /b 0
