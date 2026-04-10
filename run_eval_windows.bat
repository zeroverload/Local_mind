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
if "%DATASET%"=="" set "DATASET=eval_dataset.json"

echo Running offline retrieval evaluation with %PY_CMD%
%PY_CMD% test_retrieval.py --dataset "%DATASET%" --output retrieval_eval_result.json

echo.
echo Running full pipeline evaluation with %PY_CMD%
%PY_CMD% test.py --dataset "%DATASET%" --mode both --output full_eval_result.json

endlocal
