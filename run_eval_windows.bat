@echo off
setlocal

cd /d "%~dp0"

where py >nul 2>nul
if %errorlevel%==0 (
    set "PY_CMD=py -3"
) else (
    set "PY_CMD=python"
)

set "DATASET=%~1"
if "%DATASET%"=="" set "DATASET=test/eval_dataset.json"

echo Running retrieval pipeline evaluation with %PY_CMD%
%PY_CMD% test/retrieval_eval.py --dataset "%DATASET%" --output retrieval_eval_result.json

endlocal
