@echo off
setlocal

cd /d "%~dp0"

where py >nul 2>nul
if %errorlevel%==0 (
    set "PY_CMD=py -3"
) else (
    set "PY_CMD=python"
)

echo Starting Local Mind with %PY_CMD%
%PY_CMD% -m streamlit run local_mind.py

endlocal
