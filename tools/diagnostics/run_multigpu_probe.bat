@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PROBE_EXE="
if exist "%~dp0AilaMultiGpuProbe.exe" set "PROBE_EXE=%~dp0AilaMultiGpuProbe.exe"
if not defined PROBE_EXE if exist "%~dp0..\..\build-refactor\AilaMultiGpuProbe.exe" set "PROBE_EXE=%~dp0..\..\build-refactor\AilaMultiGpuProbe.exe"

if not defined PROBE_EXE (
    echo [ERROR] AilaMultiGpuProbe.exe not found next to this script.
    echo Please place AilaMultiGpuProbe.exe in the same folder and re-run.
    pause
    exit /b 1
)

echo Running AilaMultiGpuProbe (read-only Level Zero hardware probe)...
echo Output will be saved to:
echo   - multigpu_probe_report.txt
echo   - multigpu_probe_report.json
echo.

"%PROBE_EXE%" --report multigpu_probe_report.txt --json multigpu_probe_report.json %*
set "RC=%ERRORLEVEL%"

echo.
if "%RC%"=="0" (
    echo [DONE] Reports saved in "%~dp0":
    echo   multigpu_probe_report.txt
    echo   multigpu_probe_report.json
    echo Please attach or paste them into the Aila GitHub Multi-GPU Call-for-Testing issue!
) else (
    echo [ERROR] Probe exited with code %RC%.
)
echo.
pause
exit /b %RC%
