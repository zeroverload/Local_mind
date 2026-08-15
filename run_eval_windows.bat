@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"

REM ---- detect python: py launcher -> python -> python3 -> known windows path ----
set "PY_CMD="
where py >nul 2>nul && set "PY_CMD=py"
if not defined PY_CMD (
  where python >nul 2>nul && set "PY_CMD=python"
)
if not defined PY_CMD (
  where python3 >nul 2>nul && set "PY_CMD=python3"
)
if not defined PY_CMD (
  if exist "C:/Users/晨熙/AppData/Local/Programs/Python/Python313/python.exe" (
    set "PY_CMD=C:/Users/晨熙/AppData/Local/Programs/Python/Python313/python.exe"
  )
)
if not defined PY_CMD (
  echo [ERROR] Python not found. Install Python or add it to PATH, then retry.
  exit /b 1
)

set "DATASET=%~1"
if "%DATASET%"=="" set "DATASET=test/eval_dataset.json"

echo ==^> Project dir: %CD%
echo ==^> Python: %PY_CMD%
echo.

REM ---- step 1: mock offline self-check ----
echo ==^> [1/3] Mock offline self-check (validates full pipeline logic)
%PY_CMD% test/answer_quality_eval.py --provider mock --dataset "%DATASET%" > tmp/mock_eval.log 2>&1
if %errorlevel%==0 (
    echo     [OK] mock self-check passed
) else (
    echo     [WARN] mock self-check failed, see tmp/mock_eval.log
    echo            Ensure deps installed: streamlit / agno / lancedb / rank_bm25 / jieba
)
echo.

REM ---- step 2: real ollama eval (only if ollama reachable) ----
echo ==^> [2/3] Real Ollama evaluation
curl -s -o nul -m 3 http://localhost:11434/api/tags >nul 2>&1
if %errorlevel%==0 (
    %PY_CMD% test/retrieval_eval.py --dataset "%DATASET%" --top-k 4 --output tmp/retrieval_eval_result.json
    if %errorlevel%==0 ( echo     [OK] retrieval_eval -^> tmp/retrieval_eval_result.json ) else ( echo     [WARN] retrieval_eval failed )
    %PY_CMD% test/answer_quality_eval.py --provider ollama --dataset "%DATASET%" --top-k 4 --output tmp/answer_quality_result.json
    if %errorlevel%==0 ( echo     [OK] answer_quality_eval -^> tmp/answer_quality_result.json ) else ( echo     [WARN] answer_quality_eval failed )
) else (
    echo     [SKIP] Ollama not reachable at http://localhost:11434, skip real eval.
    echo            Start it with: ollama serve  (then rerun this script)
)
echo.

REM ---- step 3: write results back into README ----
echo ==^> [3/3] Write results back into README 'latest eval' section
%PY_CMD% test/write_eval_results.py

echo.
echo ==^> Done. Open README.md to see the 'latest eval results' section.
endlocal
