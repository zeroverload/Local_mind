"""批量文档入库脚本（Local Mind）。

把 docs/（以及可选的 学习笔记/）下的 PDF / Word / PPT / Markdown / TXT
抽取文本、切片、写入 tmp/local_mind/notes.jsonl 与 LanceDB 向量库。
按内容哈希去重，可重复安全运行（已存在的文档不会重复插入）。

依赖（与 app 一致）：streamlit / agno / lancedb / pypdf / python-docx / python-pptx
向量化需要 Ollama 的 embeddinggemma（OLLAMA 需在运行）。

用法：
    python ingest_docs.py                 # 入库 docs/ 与 学习笔记/
    python ingest_docs.py --dir docs      # 只入库 docs/
    python ingest_docs.py --no-vector     # 仅写 notes.jsonl，不写向量库（无 embedding 时可用）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import local_mind as app  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest docs/ (and 学习笔记/) into the Local Mind knowledge base.")
    parser.add_argument("--dirs", nargs="*", default=["docs", "学习笔记"], help="要扫描的目录（相对项目根），默认 docs 与 学习笔记。")
    parser.add_argument("--no-vector", action="store_true", help="仅写入 notes.jsonl，不写向量库。")
    args = parser.parse_args()

    vdb = None if args.no_vector else app.load_vector_db()
    if not args.no_vector and vdb is None:
        print("[WARN] 向量库不可用（可能缺少 lancedb / embedding 模型），将只写入 notes.jsonl。")

    total = 0
    for d in args.dirs:
        dd = PROJECT_DIR / d
        if not dd.exists():
            print(f"[skip] 目录不存在: {dd}")
            continue
        print(f"Ingesting {dd} ...")
        n = app.ingest_directory(str(dd), vdb)
        total += n
        print(f"  -> 新增 {n} 个文档")

    print(f"\nDone. 本次新增文档总数: {total}")
    print("运行 `python test/retrieval_eval.py` 或 `bash tmp/run_eval.sh` 可验证检索/回答质量。")


if __name__ == "__main__":
    main()
