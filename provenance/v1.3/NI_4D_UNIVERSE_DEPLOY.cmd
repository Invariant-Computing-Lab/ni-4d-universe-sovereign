@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
set "PY=%USERPROFILE%\Downloads\NI_V5_MODAL_TEK_PAKET\.venv\Scripts\python.exe"
if not exist "%PY%" goto fail
"%PY%" -B "%~dp0launch_pure_core.py" %*
if errorlevel 1 goto fail
if /i "%~1"=="--check" (
    echo Offline package check passed. Nothing deployed.
) else (
    echo Detached request submitted. You may close this window. Use NI_4D_UNIVERSE_RECOVER.cmd.
)
pause
exit /b 0
:fail
echo Submission not confirmed. Check NI_ACTIVE_CALL.json and Modal dashboard; no automatic retry.
pause
exit /b 1
