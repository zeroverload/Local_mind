#!/usr/bin/env bash
# Local Mind 量化评测一键脚本
# 流程：1) mock 离线自检 -> 2) ollama 真实评测 -> 3) 把数字写回 README『最新评测结果』
# 用法：bash tmp/run_eval.sh   （在项目根目录执行）
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR" || exit 1

# ---------- 0) 探测 Python 解释器（兼容 WSL -> Windows 原生 python.exe） ----------
detect_python() {
  # a) 显式指定
  if [ -n "${PYTHON_BIN:-}" ]; then echo "$PYTHON_BIN"; return 0; fi
  # b) PATH 上的常见命令
  for c in python3 python; do
    if command -v "$c" >/dev/null 2>&1; then echo "$c"; return 0; fi
  done
  # c) 已知 Windows python 路径（从 WSL 直接调用 .exe）
  for p in \
    "/mnt/c/Users/晨熙/AppData/Local/Programs/Python/Python313/python.exe" \
    "/mnt/c/Users/晨熙/.workbuddy/binaries/python/versions/3.13.12/python.exe"; do
    if [ -x "$p" ]; then echo "$p"; return 0; fi
  done
  # d) 通过 Windows cmd 找到用户实际使用的 python（最可靠）
  if command -v cmd.exe >/dev/null 2>&1; then
    local raw
    raw="$(cmd.exe /c "where python" 2>/dev/null | head -1 | tr -d '\r')"
    if [ -n "$raw" ]; then
      # C:\X\python.exe -> /mnt/c/X/python.exe
      local drive lower rest
      drive="${raw:0:1}"
      lower="$(echo "$drive" | tr '[:upper:]' '[:lower:]')"
      rest="${raw:2}"            # 去掉 ":\"
      rest="${rest//\\//}"       # 反斜杠转正斜杠
      echo "/mnt/${lower}${rest}"
      return 0
    fi
  fi
  return 1
}

PYTHON="$(detect_python)" || {
  echo "[ERROR] 未找到 python。请设置环境变量 PYTHON_BIN 指向你的解释器，例如："
  echo "        export PYTHON_BIN=\"/mnt/c/Users/你的用户名/AppData/Local/Programs/Python/Python313/python.exe\""
  exit 1
}
echo "==> 项目目录: $PROJECT_DIR"
echo "==> Python: $PYTHON"

# ---------- 0) 探测 Ollama（从 Windows 侧探测，WSL localhost 可能连不到 Windows 服务） ----------
ollama_reachable() {
  if command -v cmd.exe >/dev/null 2>&1; then
    cmd.exe /c "curl -s -o nul -m 3 http://localhost:11434/api/tags" >/dev/null 2>&1 && return 0
  fi
  curl -s -o /dev/null -m 3 http://localhost:11434/api/tags >/dev/null 2>&1 && return 0
  return 1
}

# ---------- 步骤 1：mock 离线自检（无需任何模型） ----------
echo ""
echo "==> [1/3] Mock 离线自检（验证全链路脚本逻辑）"
if "$PYTHON" test/answer_quality_eval.py --provider mock --dataset test/eval_dataset.json \
  > tmp/mock_eval.log 2>&1; then
  echo "    [OK] mock 自检通过"
else
  echo "    [WARN] mock 自检失败，详见 tmp/mock_eval.log"
  echo "           请确认依赖已安装：streamlit / agno / lancedb / rank_bm25 / jieba"
fi

# ---------- 步骤 2：ollama 真实评测（需本地 Ollama 已启动） ----------
echo ""
echo "==> [2/3] Ollama 真实评测"
if ollama_reachable; then
  "$PYTHON" test/retrieval_eval.py --dataset test/eval_dataset.json --top-k 4 --output tmp/retrieval_eval_result.json \
    && echo "    [OK] retrieval_eval -> tmp/retrieval_eval_result.json" \
    || echo "    [WARN] retrieval_eval 失败（可能是模型冷启动超时，见 README 注意事项）"

  "$PYTHON" test/answer_quality_eval.py --provider ollama --dataset test/eval_dataset.json --top-k 4 --output tmp/answer_quality_result.json \
    && echo "    [OK] answer_quality_eval -> tmp/answer_quality_result.json" \
    || echo "    [WARN] answer_quality_eval 失败"
else
  echo "    [SKIP] 未检测到 Ollama（http://localhost:11434 不可达），跳过真实评测。"
  echo "           启动后重跑：ollama serve （或确保 Ollama 应用已在运行） && bash tmp/run_eval.sh"
fi

# ---------- 步骤 3：把评测数字写回 README ----------
echo ""
echo "==> [3/3] 写回 README『最新评测结果』区块"
"$PYTHON" test/write_eval_results.py

echo ""
echo "==> 完成。打开 README.md 查看『最新评测结果』章节。"
